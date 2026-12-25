#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

// Pure ASCENDC_TPL_AIV_ONLY (CANN 9.0.0 exact template_argument.h ParamStruct ABI, 18 TUs):
//   FP32 MODE 0..8 (general dynamic + specialized fixed-shape kernels):
//     0: General dynamic dispatcher (FP32 Compact In-UB up to N<=6656 + Streaming >6656)
//     1: Static FP32 N=64,   K=16  (0B tiling)
//     2: Static FP32 N=512,  K=16  (0B tiling)
//     3: Fast   FP32 N=512,  K=64  (0B tiling)
//     4: Static FP32 N=1024, K=16  (0B tiling)
//     5: Fast   FP32 N=1024, K=128 (0B tiling)
//     6: Static FP32 N=2048, K=16  (0B tiling)
//     7: Static FP32 N=64,   K=16, B=2 (0B tiling)
//     8: Fast   FP32 N=2048, K=128 (0B tiling, TK=2048)
//   FP16 MODE 0..8 (general dynamic + specialized fixed-shape FP16 kernels, 0B tiling):
//     0: General dynamic FP16 dispatcher (TK=1)
//     1: Static FP16 N=64,   K=16  (TK=257, 0-BAR, 0-spill)
//     2: Static FP16 N=512,  K=16  (TK=513, compact flat kernel)
//     3: Fast   FP16 N=512,  K=64  (TK=769)
//     4: Static FP16 N=1024, K=16  (TK=1025, compact flat kernel)
//     5: Fast   FP16 N=1024, K=128 (TK=1281)
//     6: Static FP16 N=2048, K=16  (TK=1537, compact flat kernel)
//     7: Fast   FP16 N=2048, K=128 (TK=1793)
//     8: Static FP16 N=64,   K=16, B=2 (TK=2049, compact sub-1KiB)
ASCENDC_TPL_ARGS_DECL(FurthestPointSample,
    ASCENDC_TPL_DATATYPE_DECL(DT_POINTS, C_DT_FLOAT, C_DT_FLOAT16),
    ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DT_POINTS, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DT_POINTS, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8),
    ),
);
