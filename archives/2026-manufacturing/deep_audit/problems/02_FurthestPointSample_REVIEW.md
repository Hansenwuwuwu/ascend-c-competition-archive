# 02 FurthestPointSample · 最远点采样的串行依赖

[原题](../../problems/02_FurthestPointSample.md) · [打印版](../../problems/02_FurthestPointSample.pdf) · [逐提交证据](02_FurthestPointSample.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

每批从 0 开始。点到已选集合的距离取最小，再取其中的最大值。相等选最小原索引，距离运算沿用输入精度。

## 三份实现怎么选

每点的最小距离随迭代单调不增。缩小候选集只能在未入选点的上界仍低于当前胜者时成立。并列时还需比较原索引。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · 尼古喵喵 | [小范围快速判定与精确重算](02_FurthestPointSample.md#rank-1) | [Kernel L6071–6086](../../extracted/FurthestPointSample/rank1_submission_1816271/code/op_kernel/furthest_point_sample.cpp#L6071-L6086) |
| 第 2 名 · m0_74028872 的队伍 | [流式更新与小候选集切换](02_FurthestPointSample.md#rank-2) | [Kernel L1500–1543](../../extracted/FurthestPointSample/rank2_submission_1816459/code/op_kernel/furthest_point_sample.cpp#L1500-L1543) |
| 第 3 名 · amu_dong 的队伍 | [缓存候选距离矩阵，轮换最小值缓冲](02_FurthestPointSample.md#rank-3) | [Kernel L524–545](../../extracted/FurthestPointSample/rank3_submission_1817642/code/op_kernel/furthest_point_sample.cpp#L524-L545) |

### 第 1 名 · 小范围快速判定与精确重算

优先按精度、批次、点数和采样数选择 fastMode，命中后走零 tiling 提交。设备端按 MODE 实例化分支，部分实现由独立头文件接入，快速路径与通用路径共用入口。

对坐标取绝对值并做最大值归约，按位比较 0x19800000。超过门限后调用 RunExactK16FromRawCold，再写回 16 个索引。

**复用条件**　只有可由输入范围证明归约结果一致时才使用快速判定。阈值涉及浮点下溢、舍入和硬件非正规数处理，换芯片或精度需重推。

[源码证据与行段表](02_FurthestPointSample.md#rank-1)

### 第 2 名 · 流式更新与小候选集切换

按点数、类型与采样规模划分 REGIME，设置分工。同一 N 下有 stream 和 prune 两类模板，半精度与单精度都保留各自版本。

用当前最大值乘系数得到初始切点，最多探测六次，按候选数调整上下界，目标把候选压到至多 64 个再收集。

**复用条件**　把筛选成本限制为固定轮数。需要核对候选不足或超限时如何恢复全局选择，特别是多个点同时落在阈值上。

[源码证据与行段表](02_FurthestPointSample.md#rank-2)

### 第 3 名 · 缓存候选距离矩阵，轮换最小值缓冲

Host 决定批次分工和模板选择，固定规模减少设备侧动态尺寸处理。512、1024、2048 等规模按采样轮数和精度调用专门入口，短序列另行处理。

按当前胜者选取矩阵行，vmin 在 A、B 两块之间轮换，vcmax 只取下标。等待向量结果期间写出上一索引，再由 indices 映射回原点。

**复用条件**　用片上空间换逐轮坐标差计算。候选矩阵按候选数平方增长，压缩后需保持原始并列顺序。

[源码证据与行段表](02_FurthestPointSample.md#rank-3)

## 最小复核样例

一维点 0、1、−1、1 取三轮应为 [0,1,2]。四点完全重合应反复取 0。半精度再测接近平方下溢的坐标差。

## 如何做对照实验

固定 N 改变采样轮数，分别记录候选重建、距离更新和归约耗时。短序列可能抵不过建立候选矩阵的固定成本。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
