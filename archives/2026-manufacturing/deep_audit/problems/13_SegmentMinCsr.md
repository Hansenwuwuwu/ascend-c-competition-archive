# 13 SegmentMinCsr · 源码证据

[设计对照](13_SegmentMinCsr_REVIEW.md) · [原题](../../problems/13_SegmentMinCsr.md) · [范围记录](../coverage/13_SegmentMinCsr.json) · [审读口径](../README.md)

三份提交共 52 个文件，17,427 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**粗粒度摘要失效后只细查未决行**　元莲仙尊 · [1819137](../../extracted/SegmentMinCsr/rank1_submission_1819137/code/) · [连续行段](../ledger/1819137.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L437–454](../../extracted/SegmentMinCsr/rank1_submission_1819137/code/op_host/segment_min_csr.cpp#L437-L454) | 窄 8 列半精度路径与 FP32 树形路径分开，依据 UB 和核数决定 PATH。 |
| [Kernel L36–55](../../extracted/SegmentMinCsr/rank1_submission_1819137/code/op_kernel/segment_min_csr.cpp#L36-L55) | 半精度按列宽进入组压缩、窄 8 列、单列等内核。窄 8 列对应 Fp16Narrow8L2StKernel。 |
| [smcsr_fp16_large.h L2672–2700](../../extracted/SegmentMinCsr/rank1_submission_1819137/code/op_kernel/smcsr_fp16_large.h#L2672-L2700) | ResolveCoarseMissesWithFine32 遍历 failedPtr，从段指针恢复左右边界，用 b 和 e−1 判断是否落在同一细块。3513 行可见调用。 |

**移植检查**　把二次查询集中在无法由粗摘要确认的段。使用 e−1 前要保证空段已处理，修正确认时同时比较值和最早行号。

## Rank 2

**用容量不等式约束分层区间表**　gcw_OTnEiQgj 的队伍 · [1819085](../../extracted/SegmentMinCsr/rank2_submission_1819085/code/) · [连续行段](../ledger/1819085.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L153–180](../../extracted/SegmentMinCsr/rank2_submission_1819085/code/op_host/segment_min_csr.cpp#L153-L180) | 根据列宽决定原子块与上层块的移位、索引宽度和表间距。检查表层数、空槽编码、UB 与输出暂存容量后才选模式 7。 |
| [Kernel L191–208](../../extracted/SegmentMinCsr/rank2_submission_1819085/code/op_kernel/segment_min_csr.cpp#L191-L208) | 模式 7 调 DispatchTopBlock。半精度还区分极少段与一般段路径，其他情况有回退。 |
| [segment_top_block.h L1648–1665](../../extracted/SegmentMinCsr/rank2_submission_1819085/code/op_kernel/segment_top_block.h#L1648-L1665) | 按宽度选宽列或 32、16、8 列的 SolveF32Spec，模板里的分组尺度对应 Host 的预算。 |

**移植检查**　在 Host 和设备两端同步改变分块，尤其检查 16 位局部索引的可表示范围。零工作区仍可能有输出暂存与同步成本。

## Rank 3

**将并列比较显式写成掩码**　sow 的队伍 · [1818015](../../extracted/SegmentMinCsr/rank3_submission_1818015/code/) · [连续行段](../ledger/1818015.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L12–13](../../extracted/SegmentMinCsr/rank3_submission_1818015/code/op_host/segment_min_csr.cpp#L12-L13) | 两行压缩代码包含多组 SPLIT 选择、输出字节核算以及回退规划。 |
| [Kernel L25–29](../../extracted/SegmentMinCsr/rank3_submission_1818015/code/op_kernel/segment_min_csr.cpp#L25-L29) | 展开短宏可见 OrderedFloat、各类片上区间查询以及 completed 失败后的半精度或标量回退。 |
| [ub_rmq_8_fp16.h L7–10](../../extracted/SegmentMinCsr/rank3_submission_1818015/code/op_kernel/ub_rmq_8_fp16.h#L7-L10) | 叶块阶段轮转缓冲，分别比较奇偶候选的值小于、值相等和下标小于。合并时需要让等值的较早下标胜出。 |

**移植检查**　验证有限值、正负零和跨块并列。入口末尾另有系统工作区宏替换，依赖生成包装代码，不作为可直接迁移的算法步骤。
