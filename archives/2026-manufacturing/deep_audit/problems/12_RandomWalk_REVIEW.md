# 12 RandomWalk · 给定随机流的图游走

[原题](../../problems/12_RandomWalk.md) · [打印版](../../problems/12_RandomWalk.pdf) · [逐提交证据](12_RandomWalk.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

均匀采样按 rand 乘出度取整。偏置采样区分返回、邻接与其他节点。题面明确 rowptr 可下降，非正出度时停留，逻辑上仍占用当步随机数。

## 三份实现怎么选

第 1 名分层定位权重区间，第 2 名缓存上一跳的邻接信息，第 3 名对确定停留的尾段一次填完。不能沿用 SegmentMinCsr 或 SpmmSum 的单调行指针假设。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · chuaiyize 的队伍 | [先选边块，再定位块内位置](12_RandomWalk.md#rank-1) | [Kernel L2619–2645](../../extracted/RandomWalk/rank1_submission_1818789/code/op_kernel/random_walk.cpp#L2619-L2645) |
| 第 2 名 · meow | [按上一节点缓存邻接成员信息](12_RandomWalk.md#rank-2) | [Kernel L2353–2376](../../extracted/RandomWalk/rank2_submission_1798331/code/op_kernel/random_walk.cpp#L2353-L2376) |
| 第 3 名 · nikonikoni | [按权重和规模拆分，提前完成停留轨迹](12_RandomWalk.md#rank-3) | [random_walk_large_biased.h L2032–2055](../../extracted/RandomWalk/rank3_submission_1813632/code/op_kernel/random_walk_large_biased.h#L2032-L2055) |

### 第 1 名 · 先选边块，再定位块内位置

只有 p 或 q 非 1、步数超过一且有边时才需要偏置路径，由 pathId 传给设备。CachedBiasedEdge 按 4096 个元素切块，准备两片边缓冲、权重和块质量数组。

归约每块质量，最后一块加尾部贡献。ScaleTarget 产生目标，跳过前缀加当前质量仍不超过目标的块，再定位 128 边分组。

**复用条件**　适用于长离散分布采样。整数化权重、目标缩放与小于等于判断共同决定边界归属，避免改变 CDF 恰好命中时的选择。

[源码证据与行段表](12_RandomWalk.md#rank-1)

### 第 2 名 · 按上一节点缓存邻接成员信息

把精确整数和、直接权重等条件放进打包标志，另用 mode 和随机数类型选择模板。先判断区间重叠，满足等权条件可直接均匀采样。需要非重叠部分时按 prev 计算槽位，标签不符才重建。

M3BuildPrevSlot 清零目标区域，按上一跳区间长度拆块，轮换搬运缓冲并等待上次读取完成。

**复用条件**　相同 prev 有复用才值得建立索引。哈希冲突时必须核对完整标签，区间起止应按原值处理，不能推定全图有序。

[源码证据与行段表](12_RandomWalk.md#rank-2)

### 第 3 名 · 按权重和规模拆分，提前完成停留轨迹

模式 3 的条件包含二进制可表示的权重、最大权重≤64、步长 2–32 和批次≤512 等限制。均匀路径、偏置中大路径和按 UB 能否容纳整图或行指针的路径分开。模式 3 调用 RunBiasedLargeM3。

GetValidRangeM3 返回零度时用当前节点填完余下输出。其他情况按原轨迹号和步号读取 rand，再更新上一跳和当前点。

**复用条件**　静态图中停留后出度仍为零。独立索引随机流允许省掉后续物理读取；共享有状态随机数生成器需额外推进状态。

[源码证据与行段表](12_RandomWalk.md#rank-3)

## 最小复核样例

rowptr=[0,2,1,2]，col=[1,2]，从 0 出发，首个 rand=0.25，后续任意，应停在 1。另测上一跳集合重复、CDF 分界两侧与 p=q=1。

## 如何做对照实验

分别改变出度、重复访问率、步长和 p/q。固定同一随机流逐步比对，记录第一处分歧，不能只比较最终节点分布。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
