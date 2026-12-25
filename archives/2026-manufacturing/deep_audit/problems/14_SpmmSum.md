# 14 SpmmSum · 源码证据

[设计对照](14_SpmmSum_REVIEW.md) · [原题](../../problems/14_SpmmSum.md) · [范围记录](../coverage/14_SpmmSum.json) · [审读口径](../README.md)

三份提交共 36 个文件，37,460 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**局部和与跨块部分分别作差**　星宿仙尊 · [1815121](../../extracted/SpmmSum/rank1_submission_1815121/code/) · [连续行段](../ledger/1815121.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L268–281](../../extracted/SpmmSum/rank1_submission_1815121/code/op_host/spmm_sum.cpp#L268-L281) | 把每核行数对齐后限定不超过 512，rowGroups 设为 2，特征块为 32，选择 PATH 31。 |
| [Kernel L126–138](../../extracted/SpmmSum/rank1_submission_1815121/code/op_kernel/spmm_sum.cpp#L126-L138) | 31 的半精度入口调 RunZeroSyncMidPath，同文件的 26 和 34 是其他路线。 |
| [spmm_mid_prefix.h L2035–2071](../../extracted/SpmmSum/rank1_submission_1815121/code/op_kernel/spmm_mid_prefix.h#L2035-L2071) | loc 与 tot 各做一次右端减左端，再相加写回。下方包装函数按 rowGroups 选择 ZeroSyncU5Turbo 等实现。 |

**移植检查**　分层求差能把局部项与跨块项分开。注意局部半精度相消，特别要测两个相邻大端点只差一个小贡献的行。

## Rank 2

**把空行判断独立于数值差**　软糯 的队伍 · [1816580](../../extracted/SpmmSum/rank2_submission_1816580/code/) · [连续行段](../ledger/1816580.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L119–126](../../extracted/SpmmSum/rank2_submission_1816580/code/op_host/spmm_sum.cpp#L119-L126) | 半精度 K=16，M 在 12000–20000、E≤50000 等条件下用 40 个核的模式 8。 |
| [Kernel L9496–9503](../../extracted/SpmmSum/rank2_submission_1816580/code/op_kernel/spmm_sum.cpp#L9496-L9503) | 同一模式按是否半精度区分大 M 和 K16F16 实现。后者定义在 tiling 头内。 |
| [spmm_sum_tiling.h L3579–3590](../../extracted/SpmmSum/rank2_submission_1816580/code/op_kernel/spmm_sum_tiling.h#L3579-L3590) | 分别对 p 和 c 两组端点做差，另用行指针差生成活动掩码。结果相加后按掩码置零并回转半精度。 |

**移植检查**　结构空行用长度判断，可避免依赖数值消去。非空但和为零也须正常计算，不能反过来用数值判断结构。

## Rank 3

**从检查点补齐端点再求差**　Polaris · [1816157](../../extracted/SpmmSum/rank3_submission_1816157/code/) · [连续行段](../ledger/1816157.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L279–289](../../extracted/SpmmSum/rank3_submission_1816157/code/op_host/spmm_sum.cpp#L279-L289) | 满足 nativeCheckpoints 条件时选 kernelPath 38，其他小半精度或有序路径先后有不同键。 |
| [Kernel L8351–8363](../../extracted/SpmmSum/rank3_submission_1816157/code/op_kernel/spmm_sum.cpp#L8351-L8363) | 38 且半精度时，mode 171 有独立提前返回。其余按特征数进入 NativeCheckpointBands 的 128 或 64 宽版本。 |
| [Kernel L8006–8018](../../extracted/SpmmSum/rank3_submission_1816157/code/op_kernel/spmm_sum.cpp#L8006-L8018) | 先给端点补余项，再加 carries。对相邻端点作向量差，最后检查 edges，把空行显式写零。 |

**移植检查**　适合稀疏边界共享较多的分块。检查点间距决定局部重算量和累加误差，carry 需要与对应边区间严格配对。
