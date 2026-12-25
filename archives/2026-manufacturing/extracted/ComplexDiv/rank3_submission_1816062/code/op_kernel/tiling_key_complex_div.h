#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

#define CD_PATH_MICRO_SCALARA_FP16  0
#define CD_PATH_MICRO_COL_FP16      1
#define CD_PATH_FAST_ROW512_FP16    2
#define CD_PATH_FAST_OUTER1K_FP16   3
#define CD_PATH_FAST_ROW2K_FP16     4
#define CD_PATH_FAST_INVROW4K_FP16  5
#define CD_PATH_MICRO_SCALARA_FP32  6
#define CD_PATH_MICRO_COL_FP32      7
#define CD_PATH_MICRO_FP16          8
#define CD_PATH_MICRO_FP32          9
#define CD_PATH_MICRO_C64           10
#define CD_PATH_GEN_FP16_LIN        11
#define CD_PATH_GEN_FP16_ROW        12
#define CD_PATH_GEN_FP16_COL        13
#define CD_PATH_GEN_FP32_LIN        14
#define CD_PATH_GEN_FP32_ROW        15
#define CD_PATH_GEN_FP32_COL        16
#define CD_PATH_GEN_C64_LIN         17
#define CD_PATH_GEN_C64_ROW         18
#define CD_PATH_GEN_C64_COL         19
#define CD_PATH_NARROW_FP16         20
#define CD_PATH_NARROW_FP32         21
#define CD_PATH_NARROW_C64          22
#define CD_PATH_GEN_FP16_COL_AIV    23
#define CD_PATH_GEN_FP32_COL_AIV    24
#define CD_PATH_GEN_C64_ROW_AIV     25
#define CD_PATH_GEN_C64_COL_AIV     26
#define CD_PATH_NARROW_FP16_AIV     27
#define CD_PATH_NARROW_FP32_AIV     28
#define CD_PATH_NARROW_C64_AIV      29
#define CD_PATH_GEN_C64_LIN_AIV     30
#define CD_PATH_MICRO_SCALARA_C64   31
#define CD_PATH_MICRO_COL_C64       32
#define CD_PATH_FAST_ROW512_FP32    33
#define CD_PATH_FAST_OUTER1K_FP32   34
#define CD_PATH_FAST_ROW2K_FP32     35
#define CD_PATH_FAST_INVROW4K_FP32  36
#define CD_PATH_FAST_ROW512_C64     37
#define CD_PATH_FAST_OUTER1K_C64    38
#define CD_PATH_FAST_ROW2K_C64      39

ASCENDC_TPL_ARGS_DECL(ComplexDiv,
    ASCENDC_TPL_UINT_DECL(CD_PATH, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                          0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                          11, 12, 13, 14, 15, 16, 17, 18, 19,
                          20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                          31, 32, 33, 34, 35, 36, 37, 38, 39),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(CD_PATH, ASCENDC_TPL_UI_LIST,
                             0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                             11, 12, 13, 14, 15, 16, 17, 18, 19,
                             20, 21, 22, 31, 32, 33, 34, 35, 36, 37, 38, 39),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(CD_PATH, ASCENDC_TPL_UI_LIST,
                             23, 24, 25, 26, 27, 28, 29, 30),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
    ),
);
