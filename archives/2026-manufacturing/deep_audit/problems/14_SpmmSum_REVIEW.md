# 14 SpmmSum · 从边前缀恢复稀疏行和

[原题](../../problems/14_SpmmSum.md) · [打印版](../../problems/14_SpmmSum.pdf) · [逐提交证据](14_SpmmSum.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

按 CSR 行内列升序，把边权乘以稠密矩阵的对应行后求和。空行应全零。浮点前缀差可能改变原顺序中的舍入。

## 三份实现怎么选

三份均能找到端点差路线。实数域内 P[end]−P[begin] 等于区间和，但跨行减大数会损失低位。对升序和精度要求需单独复测，静态发现的风险不等同于评测失败。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · 星宿仙尊 | [局部和与跨块部分分别作差](14_SpmmSum.md#rank-1) | [spmm_mid_prefix.h L2035–2071](../../extracted/SpmmSum/rank1_submission_1815121/code/op_kernel/spmm_mid_prefix.h#L2035-L2071) |
| 第 2 名 · 软糯 的队伍 | [把空行判断独立于数值差](14_SpmmSum.md#rank-2) | [spmm_sum_tiling.h L3579–3590](../../extracted/SpmmSum/rank2_submission_1816580/code/op_kernel/spmm_sum_tiling.h#L3579-L3590) |
| 第 3 名 · Polaris | [从检查点补齐端点再求差](14_SpmmSum.md#rank-3) | [Kernel L8006–8018](../../extracted/SpmmSum/rank3_submission_1816157/code/op_kernel/spmm_sum.cpp#L8006-L8018) |

### 第 1 名 · 局部和与跨块部分分别作差

把每核行数对齐后限定不超过 512，rowGroups 设为 2，特征块为 32，选择 PATH 31。31 的半精度入口调 RunZeroSyncMidPath，同文件的 26 和 34 是其他路线。

loc 与 tot 各做一次右端减左端，再相加写回。下方包装函数按 rowGroups 选择 ZeroSyncU5Turbo 等实现。

**复用条件**　分层求差能把局部项与跨块项分开。注意局部半精度相消，特别要测两个相邻大端点只差一个小贡献的行。

[源码证据与行段表](14_SpmmSum.md#rank-1)

### 第 2 名 · 把空行判断独立于数值差

半精度 K=16，M 在 12000–20000、E≤50000 等条件下用 40 个核的模式 8。同一模式按是否半精度区分大 M 和 K16F16 实现。后者定义在 tiling 头内。

分别对 p 和 c 两组端点做差，另用行指针差生成活动掩码。结果相加后按掩码置零并回转半精度。

**复用条件**　结构空行用长度判断，可避免依赖数值消去。非空但和为零也须正常计算，不能反过来用数值判断结构。

[源码证据与行段表](14_SpmmSum.md#rank-2)

### 第 3 名 · 从检查点补齐端点再求差

满足 nativeCheckpoints 条件时选 kernelPath 38，其他小半精度或有序路径先后有不同键。38 且半精度时，mode 171 有独立提前返回。其余按特征数进入 NativeCheckpointBands 的 128 或 64 宽版本。

先给端点补余项，再加 carries。对相邻端点作向量差，最后检查 edges，把空行显式写零。

**复用条件**　适合稀疏边界共享较多的分块。检查点间距决定局部重算量和累加误差，carry 需要与对应边区间严格配对。

[源码证据与行段表](14_SpmmSum.md#rank-3)

## 最小复核样例

边贡献 [2,−2,3] 配 rowptr=[0,2,2,3] 应得 [0,0,3]。再用 FP32 的 [1,2⁻²⁵] 分成两行，比较逐行累加与全局前缀差。

## 如何做对照实验

固定边数，逐步集中到少数长行。按每行最大误差、空行非零数、跨核修正量和最长核时间比较。保留按行顺序累加的基线。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
