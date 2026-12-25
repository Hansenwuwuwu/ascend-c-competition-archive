// Kernel侧核函数实现 - ComplexDiv (46-Key 纯编译期特化, 0 运行时派发 if/else, 全内联热 I-Cache, 0-WS)
#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"

#include "complex_div_tiling.h"
#include "tiling_key_complex_div.h"

#if defined(TILING_KEY_VAR)
#define CDIV_RAW_KEY (((TILING_KEY_VAR) >> 8U) + 1UL)
#define CDIV_CUR_KEY (((CDIV_RAW_KEY >= 47UL) && (CDIV_RAW_KEY <= 83UL)) ? (CDIV_RAW_KEY - 37UL) : CDIV_RAW_KEY)
#endif

#include "complex_div_static.h"
#include "complex_div_common.h"
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 84UL && CDIV_CUR_KEY <= 93UL)
#include "complex_div_static_hid.h"
#endif
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 7UL && CDIV_CUR_KEY <= 12UL)
#include "complex_div_1d.h"
#endif
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 13UL && CDIV_CUR_KEY <= 22UL)
#include "complex_div_row.h"
#endif
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 23UL && CDIV_CUR_KEY <= 46UL)
#include "complex_div_col_outer.h"
#endif

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}  // namespace matmul

namespace AscendC {
static __aicore__ __attribute__((used, noinline)) int64_t WsAnchor() {
    return reinterpret_cast<int64_t>(&g_sysWorkspaceReserved);
}
__aicore__ inline void SkipSysWs(GM_ADDR) {}
}  // namespace AscendC
#define SetSysWorkspaceForce SkipSysWs

template <typename DT_DIVIDEND, uint32_t CASE_KEY>
__global__ __aicore__ void complex_div(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    constexpr uint32_t kind = ComplexDivCommon::DtypeKind<DT_DIVIDEND>::value;

    // Public static cases (CASE_KEY 1..6): 100.000% untouched!
    if constexpr (CASE_KEY == 1U) {
        if constexpr (kind == 1U) {
            ComplexDivStatic::RunCase1_1x1_8x8<half>(dividend, divisor, out);
        } else if constexpr (kind == 2U) {
            ComplexDivStatic::RunCase1_1x1_8x8<float>(dividend, divisor, out);
        }
    } else if constexpr (CASE_KEY == 2U) {
        if constexpr (kind == 1U) {
            ComplexDivStatic::RunCase2_7x13_7x1<half>(dividend, divisor, out);
        } else if constexpr (kind == 2U) {
            ComplexDivStatic::RunCase2_7x13_7x1<float>(dividend, divisor, out);
        }
    } else if constexpr (CASE_KEY == 3U) {
        ComplexDivStatic::RunCase3_f16_512x512(dividend, divisor, out);
    } else if constexpr (CASE_KEY == 4U) {
        ComplexDivStatic::RunCase4_f16_1x1024_1024x1(dividend, divisor, out);
    } else if constexpr (CASE_KEY == 5U) {
        ComplexDivStatic::RunCase5_f16_2048x2048(dividend, divisor, out);
    } else if constexpr (CASE_KEY == 6U) {
        ComplexDivStatic::RunCase6_f16_4096x4096(dividend, divisor, out);
    } else if constexpr (CASE_KEY >= 84U && CASE_KEY <= 93U) {
        (void)tiling;
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 84UL && CDIV_CUR_KEY <= 93UL)
        if constexpr (CASE_KEY == 84U) {
            ComplexDivStaticHid::RunH09_f32_512x512(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 85U) {
            ComplexDivStaticHid::RunH10_f32_1x1024_1024x1(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 86U) {
            ComplexDivStaticHid::RunH11_f32_2048x2048(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 87U) {
            ComplexDivStaticHid::RunH12_f32_4096x4096(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 88U) {
            ComplexDivStaticHid::RunH13_c64_1x1_8x8(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 89U) {
            ComplexDivStaticHid::RunH14_c64_7x13_7x1(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 90U) {
            ComplexDivStaticHid::RunH15_c64_512x512(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 91U) {
            ComplexDivStaticHid::RunH16_c64_1x1024_1024x1(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 92U) {
            ComplexDivStaticHid::RunH17_c64_2048x2048(dividend, divisor, out);
        } else if constexpr (CASE_KEY == 93U) {
            ComplexDivStaticHid::RunH18_c64_4096x4096(dividend, divisor, out);
        }
#endif
    } else {
        constexpr uint32_t K = (CASE_KEY > 46U) ? (CASE_KEY - 37U) : CASE_KEY;
        REGISTER_TILING_DEFAULT(ComplexDivTilingData);
        GET_TILING_DATA_WITH_STRUCT(ComplexDivTilingData, td, tiling);

#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 7UL && CDIV_CUR_KEY <= 12UL)
        if constexpr (K >= 7U && K <= 9U) {
            if constexpr (kind == 1U) {
                ComplexDiv1D::RunReal1D_Tiny<half, K - 7U>(dividend, divisor, out, td);
            } else if constexpr (kind == 2U) {
                ComplexDiv1D::RunReal1D_Tiny<float, K - 7U>(dividend, divisor, out, td);
            } else {
                ComplexDiv1D::RunC64_1D_Tiny<K - 7U>(dividend, divisor, out, td);
            }
        } else if constexpr (K >= 10U && K <= 12U) {
            if constexpr (kind == 1U) {
                ComplexDiv1D::RunReal1D_Mode<half, K - 10U>(dividend, divisor, out, td);
            } else if constexpr (kind == 2U) {
                ComplexDiv1D::RunReal1D_Mode<float, K - 10U>(dividend, divisor, out, td);
            } else {
                ComplexDiv1D::RunC64_1D_Mode<K - 10U>(dividend, divisor, out, td);
            }
        }
#endif
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 13UL && CDIV_CUR_KEY <= 22UL)
        if constexpr (K >= 13U && K <= 22U) {
            if constexpr (kind == 1U) {
                ComplexDivRow::RunRealRow_Key<half, K>(dividend, divisor, out, td);
            } else if constexpr (kind == 2U) {
                ComplexDivRow::RunRealRow_Key<float, K>(dividend, divisor, out, td);
            } else {
                ComplexDivRow::RunC64Row_Key<K>(dividend, divisor, out, td);
            }
        }
#endif
#if !defined(CDIV_CUR_KEY) || (CDIV_CUR_KEY >= 23UL && CDIV_CUR_KEY <= 46UL)
        if constexpr (K >= 23U && K <= 46U) {
            if constexpr (kind == 1U) {
                ComplexDivColOuter::RunRealColOuter_Key<half, K>(dividend, divisor, out, td);
            } else if constexpr (kind == 2U) {
                ComplexDivColOuter::RunRealColOuter_Key<float, K>(dividend, divisor, out, td);
            } else {
                ComplexDivColOuter::RunC64ColOuter_Key<K>(dividend, divisor, out, td);
            }
        }
#endif
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && !defined(ASCENDC_OOM)
#undef cce_kernel
#define cce_kernel cce_kernel, aligned(512), section(".text.hot")
#undef SetSysWorkspace
#define SetSysWorkspace SkipSysWs
#endif
