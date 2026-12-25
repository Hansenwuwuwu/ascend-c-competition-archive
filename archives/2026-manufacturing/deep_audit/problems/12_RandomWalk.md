# 12 RandomWalk · 源码证据

[设计对照](12_RandomWalk_REVIEW.md) · [原题](../../problems/12_RandomWalk.md) · [范围记录](../coverage/12_RandomWalk.json) · [审读口径](../README.md)

三份提交共 33 个文件，20,610 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**先选边块，再定位块内位置**　chuaiyize 的队伍 · [1818789](../../extracted/RandomWalk/rank1_submission_1818789/code/) · [连续行段](../ledger/1818789.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L263–286](../../extracted/RandomWalk/rank1_submission_1818789/code/op_host/random_walk.cpp#L263-L286) | 只有 p 或 q 非 1、步数超过一且有边时才需要偏置路径，由 pathId 传给设备。 |
| [Kernel L2532–2549](../../extracted/RandomWalk/rank1_submission_1818789/code/op_kernel/random_walk.cpp#L2532-L2549) | CachedBiasedEdge 按 4096 个元素切块，准备两片边缓冲、权重和块质量数组。 |
| [Kernel L2619–2645](../../extracted/RandomWalk/rank1_submission_1818789/code/op_kernel/random_walk.cpp#L2619-L2645) | 归约每块质量，最后一块加尾部贡献。ScaleTarget 产生目标，跳过前缀加当前质量仍不超过目标的块，再定位 128 边分组。 |

**移植检查**　适用于长离散分布采样。整数化权重、目标缩放与小于等于判断共同决定边界归属，避免改变 CDF 恰好命中时的选择。

## Rank 2

**按上一节点缓存邻接成员信息**　meow · [1798331](../../extracted/RandomWalk/rank2_submission_1798331/code/) · [连续行段](../ledger/1798331.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L346–356](../../extracted/RandomWalk/rank2_submission_1798331/code/op_host/random_walk.cpp#L346-L356) | 把精确整数和、直接权重等条件放进打包标志，另用 mode 和随机数类型选择模板。 |
| [Kernel L2725–2745](../../extracted/RandomWalk/rank2_submission_1798331/code/op_kernel/random_walk.cpp#L2725-L2745) | 先判断区间重叠，满足等权条件可直接均匀采样。需要非重叠部分时按 prev 计算槽位，标签不符才重建。 |
| [Kernel L2353–2376](../../extracted/RandomWalk/rank2_submission_1798331/code/op_kernel/random_walk.cpp#L2353-L2376) | M3BuildPrevSlot 清零目标区域，按上一跳区间长度拆块，轮换搬运缓冲并等待上次读取完成。 |

**移植检查**　相同 prev 有复用才值得建立索引。哈希冲突时必须核对完整标签，区间起止应按原值处理，不能推定全图有序。

## Rank 3

**按权重和规模拆分，提前完成停留轨迹**　nikonikoni · [1813632](../../extracted/RandomWalk/rank3_submission_1813632/code/) · [连续行段](../ledger/1813632.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L368–383](../../extracted/RandomWalk/rank3_submission_1813632/code/op_host/random_walk.cpp#L368-L383) | 模式 3 的条件包含二进制可表示的权重、最大权重≤64、步长 2–32 和批次≤512 等限制。 |
| [Kernel L2493–2507](../../extracted/RandomWalk/rank3_submission_1813632/code/op_kernel/random_walk.cpp#L2493-L2507) | 均匀路径、偏置中大路径和按 UB 能否容纳整图或行指针的路径分开。模式 3 调用 RunBiasedLargeM3。 |
| [random_walk_large_biased.h L2032–2055](../../extracted/RandomWalk/rank3_submission_1813632/code/op_kernel/random_walk_large_biased.h#L2032-L2055) | GetValidRangeM3 返回零度时用当前节点填完余下输出。其他情况按原轨迹号和步号读取 rand，再更新上一跳和当前点。 |

**移植检查**　静态图中停留后出度仍为零。独立索引随机流允许省掉后续物理读取；共享有状态随机数生成器需额外推进状态。
