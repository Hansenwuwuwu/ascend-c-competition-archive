# 15 Spspmm · 源码证据

[设计对照](15_Spspmm_REVIEW.md) · [原题](../../problems/15_Spspmm.md) · [范围记录](../coverage/15_Spspmm.json) · [审读口径](../README.md)

三份提交共 29 个文件，41,620 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**先证中间维不相交，再决定是否展开**　m0_73862320 的队伍 · [1819180](../../extracted/Spspmm/rank1_submission_1819180/code/) · [连续行段](../ledger/1819180.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L55–66](../../extracted/Spspmm/rank1_submission_1819180/code/op_host/spspmm.cpp#L55-L66) | 在小尺寸、输入条目数和片上容量约束下选部分集合等路径。 |
| [Kernel L7122–7136](../../extracted/Spspmm/rank1_submission_1819180/code/op_kernel/spspmm.cpp#L7122-L7136) | PartialSet 调用 SpspmmDisjointRows。证明成功才提前返回，失败保留 SpspmmRowUb。 |
| [spspmm_tiling.h L1456–1475](../../extracted/Spspmm/rank1_submission_1819180/code/op_kernel/spspmm_tiling.h#L1456-L1475) | 归约 A 列和 B 行各自的最小、最大值。范围分离能直接确认不交，端点相同则不能证明为空，范围重叠时还会构造成员表。 |

**移植检查**　值域相交只说明可能有匹配。把区间检查作为第一层，再用精确集合兜底。成员表必须覆盖键域，空输出也要按规格填满。

## Rank 2

**把结构掩码与稠密数值分别传递**　dididi 的队伍 · [1818496](../../extracted/Spspmm/rank2_submission_1818496/code/) · [连续行段](../ledger/1818496.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L89–96](../../extracted/Spspmm/rank2_submission_1818496/code/op_host/spspmm.cpp#L89-L96) | 三维均为 500 且核数、UB 达标时，有 16 个 Cube 的键 9。需先排除更早命中的分支。 |
| [Kernel L10230–10235](../../extracted/Spspmm/rank2_submission_1818496/code/op_kernel/spspmm.cpp#L10230-L10235) | WIDE 9 调 Cube500Spspmm，并使用混合任务类型。末尾另有紧凑、局部连接与排序乘积路径。 |
| [Kernel L6909–6939](../../extracted/Spspmm/rank2_submission_1818496/code/op_kernel/spspmm.cpp#L6909-L6939) | 分别为 A、B 调用按类型区分的 DensifySort，传入数值区和掩码区。返回失败时调用 FallbackDensifySlow。 |

**移植检查**　稠密化后不能仅由乘积是否非零推回结构。稠密准备、有效位置恢复与稀疏输出压缩都要纳入成本。

## Rank 3

**按行展开、排序去重与并行写回**　星宿仙尊 · [1819072](../../extracted/Spspmm/rank3_submission_1819072/code/) · [连续行段](../ledger/1819072.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L547–569](../../extracted/Spspmm/rank3_submission_1819072/code/op_host/spspmm.cpp#L547-L569) | 多个布尔模板位和 pack_mode 共同选择实现及发射规模。 |
| [Kernel L1530–1554](../../extracted/Spspmm/rank3_submission_1819072/code/op_kernel/spspmm.cpp#L1530-L1554) | IS_CUBE 置位的组合也可能调用向量 Gustavson 或非对称稀疏实现。要核对完整条件组合才能确认真正的 Cube 入口。 |
| [spspmm_sparse_aiv.h L1367–1379](../../extracted/Spspmm/rank3_submission_1819072/code/op_kernel/spspmm_sparse_aiv.h#L1367-L1379) | Gustavson 路径在安全区间内并行填尾，再把存储数、真实数和各核计数等交给 SortDedupAndEmitPhase3。 |

**移植检查**　按行组织可保持输出所有权。去重与压缩必须按坐标进行，检查临时容量耗尽时的处理及各核有效输出和填充区是否相交。
