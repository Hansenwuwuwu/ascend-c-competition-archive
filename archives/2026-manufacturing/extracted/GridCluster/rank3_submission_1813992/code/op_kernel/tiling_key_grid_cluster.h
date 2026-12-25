#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

#define GRD_PATH_TINY_F32_D3_1C         0
#define GRD_PATH_SCALAR_F32_D2          1
#define GRD_PATH_CHUNK1280_F32_D2       2
#define GRD_PATH_CHUNK1K_F32_D3         3
#define GRD_PATH_CHUNK2K_F32_D3         4
#define GRD_PATH_CHUNK25K_F32_D3        5
#define GRD_PATH_CHUNK10K_F32_D2        6
#define GRD_PATH_MICRO_F32              7
#define GRD_PATH_MICRO_F16              8
#define GRD_PATH_GEN_F32_D2_MIX         9
#define GRD_PATH_GEN_F32_D3_MIX         10
#define GRD_PATH_GEN_F16_D2_MIX         11
#define GRD_PATH_GEN_F16_D3_MIX         12
#define GRD_PATH_GEN_F32_D2_AIV         13
#define GRD_PATH_GEN_F32_D3_AIV         14
#define GRD_PATH_GEN_F16_D2_AIV         15
#define GRD_PATH_GEN_F16_D3_AIV         16

ASCENDC_TPL_ARGS_DECL(GridCluster,
    ASCENDC_TPL_UINT_DECL(GRD_PATH, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                          0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(GRD_PATH, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(GRD_PATH, ASCENDC_TPL_UI_LIST, 13, 14, 15, 16),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
    ),
);
