#pragma once
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

constexpr uint32_t kSmallUbMinBytes = 96 * 1024;

ASCENDC_TPL_ARGS_DECL(BallQuery,
    ASCENDC_TPL_UINT_DECL(MODE, 4, ASCENDC_TPL_UI_LIST, 0,1,2,3,4,5,6,7,8,9,10,11,12),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0,11,12),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 1,2,3,4,5,6,7,8,9,10),
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
    ),
);
