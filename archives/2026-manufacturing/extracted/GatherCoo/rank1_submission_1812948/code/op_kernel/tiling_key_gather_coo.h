// TilingKey模板定义的头文件（Opt36：全AIV_ONLY纯VectorCore + c01/c02/c08全线bd=2零标量循环编译期展开vgatherb + c04全预取DGM u64 seg4 + c03/c05/c06 512B最小对齐干净u64 28KB/24KB 6槽环）
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

// MODE (1st SEL block uses ASCENDC_TPL_MIX_AIV_1_0 -> taskRation="0:1" pure-AIV MIX_AIC fast STARS dispatch, 0 Cube cores; 2nd/3rd SEL blocks remain AIV_ONLY):
//   0 = 通用多块 / >2GB / 非对齐流式 DMA（r2..r6）
//   1 = 编译期32B零循环(<440B, icache(1)) UB 常驻 vgatherb（c01 @ bd=2 单物理核双AIV！）
//   2 = 极简零分支(<576B, icache(1)) 16B/行 uint16 vgather（c07 @ bd=2）
//   3 = 多核流式 UB 常驻引擎（src<=136KB，支持任意大E至4e6）
//   4 = 通用对齐单块干净 2-stage u64 + 槽间+256B Bank错位 6槽流式 DMA
//   5 = 零分支全预取 Direct-GM u64 seg4(512B) + 单次64b加载（c04 @ bd=20, ru=16）
//   6 = 编译期128B展开4-pass(<500B, icache(1)) UB 常驻 vgatherb（c08 @ bd=2，零Direct-GM标量墙！）
//   7 = 编译期常量128B(rowBlk=4,sh=7) 干净 2-stage u64 24KB 6槽环（c05 @ bd=32, ru=4, b=192 r=6）
//   8 = 编译期常量1024B(rowBlk=32,sh=10) 干净 2-stage u64 28KB 6槽环（c06 @ bd=32, ru=1, b=28 r=6）
//   9 = 编译期常量512B(rowBlk=16,sh=9) 干净 2-stage u64 28KB 6槽环（c03 @ bd=24, ru=1, b=56 r=6）
//  10 = 编译期256B展开8-pass(<580B, icache(1)) UB 常驻 vgatherb（c02 @ bd=2，零Direct-GM标量墙！）
ASCENDC_TPL_ARGS_DECL(GatherCoo,
    ASCENDC_TPL_DATATYPE_DECL(DT_SRC, C_DT_UINT8, C_DT_UINT16, C_DT_UINT32),
    ASCENDC_TPL_UINT_DECL(ALIGNED32, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(MODE, 5, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 22, 30, 31),
);

ASCENDC_TPL_SEL(
    // 热路径小表与对齐 AIV 路径仅实例化单份 DT_UINT32 (ALIGNED32=1)，采用纯 AIV 0:1 MIX_AIC 低延迟 STARS 派发，小表零循环核函数全部置顶 0x0000
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_DATATYPE_SEL(DT_SRC, C_DT_UINT32),
        ASCENDC_TPL_UINT_SEL(ALIGNED32, ASCENDC_TPL_UI_LIST, 1),
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 1, 16, 2, 14, 6, 15, 10, 5, 9, 7, 8, 11, 13, 12, 4, 3, 0, 17),
    ),
    // 非32B对齐通配路径按元素字节宽实例化
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DT_SRC, C_DT_UINT8, C_DT_UINT16, C_DT_UINT32),
        ASCENDC_TPL_UINT_SEL(ALIGNED32, ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0, 3),
    ),
    // 尾部追加通用扩展体制（MODE 18..21 窄行 UB 与中小表 L2 + MODE 24..28 通用大表流式，确保既有 0..17 符号 ELF 布局严零漂移）
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(DT_SRC, C_DT_UINT32),
        ASCENDC_TPL_UINT_SEL(ALIGNED32, ASCENDC_TPL_UI_LIST, 1),
        ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 19, 20, 21, 24, 25, 28, 26, 27, 18, 22, 30, 31),
    ),
);
