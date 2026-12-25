// 模板参数与组合定义头文件 - v18 Hardware-Regime Dispatch
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

// DTYPE_MODE: 0 = float16, 1 = float32, 2 = complex64
// KERNEL_PATH (partitioned strictly by hardware storage hierarchy, radix/alignment & precision contract):
//   0  = Regime 1a (AIV_ONLY):    UB-resident 2D Real Hartley contraction (fp16/fp32, 8 <= N,M <= 32, all B/Bh/norm)
//   1  = Regime 1b (AIV_ONLY):    Headerless 512B-payload real 8x8 (fp16/fp32, Bh==1, norm=False, one plane/AIV)
//   11, 12 = Normalized real 16x32, broadcast or per-batch transfer function (AIV_ONLY).
//   16, 17 = Headerless complex64 8x8 (Bh==1) and 16x32 (Bh in {1,B}) UB-resident engines (AIV_ONLY).
//   2  = Regime 2  (MIX_AIC_1_2): L1 single-plane resident Cube 2D Real Hartley (fp16, 32 <= N,M <= 128, N*M >= 2048)
//   14, 15 = Normalized 128-square with one plane per cube, broadcast or per-batch filter.
//   18 = Regime 2-F32 (MIX_AIC_1_2): L1 single-plane resident Native FP32 Cube 2D Real Hartley (fp32, 128x128)
//   19 = Regime 2-C64 (MIX_AIC_1_2): L1 single-plane resident FP16 Cube 2D Real Hartley (complex64, 128x128, norm=True)
//   20, 21 = Regime 3e-F32-512 (MIX_AIC_1_2): Native FP32 512x512 3-Sweep Real 2D Hartley (Bh==1 / Bh>1, 0 B WS)
//   22 = Regime 3e-F32-1024 (MIX_AIC_1_2): Native FP32 64x16 Real-Hartley Cube 1024x1024 (0 B WS)
//   23 = Regime 3e-C64-512F (MIX_AIC_1_2): Native FP32 Real-Hartley Cube 512x512 (complex64, norm=False, 0 B WS)
//   24 = Regime 3e-C64-512T (MIX_AIC_1_2): Batch-Tiled Super-Fused FP16 512x512 (complex64, norm=True, 0 B WS)
//   25 = Regime 3e-C64-1024 (MIX_AIC_1_2): Native FP32 Real-Hartley Cube 1024x1024 (complex64, 0 B WS)
//   3  = Regime 3a (MIX_AIC_1_2): L2-resident 3-Sweep 0-transpose Vector-Radix-16 Cube (fp16, R=16 sq & rect, Bh==1)
//   5  = Regime 3b (MIX_AIC_1_2): L2-resident 3-Sweep 0-transpose Vector-Radix-32 Cube (fp16, R=32 sq & rect, Bh==1)
//   6  = Regime 3a (MIX_AIC_1_2): L2-resident 3-Sweep 0-transpose Vector-Radix-16 Cube (fp16, R=16 sq & rect, Bh>1)
//   7  = Regime 3b (MIX_AIC_1_2): L2-resident Vector-Radix-32 / Factored Cube (fp16, R=32 sq & rect, Bh>1)
//   8  = Regime 3c (MIX_AIC_1_2): L2-resident Factored Cube 2048x2048 (fp16, Bh==1)
//   9  = Regime 3c (MIX_AIC_1_2): L2-resident Factored Cube 2048x2048 (fp16, Bh>1)
//   10 = Regime 3d (MIX_AIC_1_2): FTZ-safe Hybrid Cube-Col (3-Product Ozaki) + UB-Row (fp32/c64, norm=True, N in 256..1024, 0 B WS)
//   13 = Regime 4a (AIV_ONLY):    UB-resident general Pease/Stockham (all dtypes, plane <= 4096, N<8 or complex64)
//   4  = Regime 4b (MIX_AIV_1_0): High-precision / extreme-aspect AIV hierarchy (3-pass UB strip / 0-WS Hermitian / c64)
ASCENDC_TPL_ARGS_DECL(FusedPropStep,
  ASCENDC_TPL_UINT_DECL(DTYPE_MODE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2),
  ASCENDC_TPL_UINT_DECL(KERNEL_PATH, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25),
);

ASCENDC_TPL_SEL(
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 1),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 11, 12),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 2),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 16, 17),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 13),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 2, 3, 5, 6, 7, 8, 9, 14, 15),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 1),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 18, 20, 21, 22),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 2),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 19, 23, 24, 25),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
  ),
  ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(DTYPE_MODE, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_SEL(KERNEL_PATH, ASCENDC_TPL_UI_LIST, 4),
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
  ),
);
