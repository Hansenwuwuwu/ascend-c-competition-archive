# 13 SegmentMinCsr · 分段最小值必须携带首个下标

[原题](../../problems/13_SegmentMinCsr.md) · [打印版](../../problems/13_SegmentMinCsr.pdf) · [逐提交证据](13_SegmentMinCsr.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

每列输出段内最小值和首个全局源行号。空段输出 0 和 E。连续空段、全空输入和密集并列都要保留。

## 三份实现怎么选

比较对象是 (值,全局行号) 的字典序。该运算具有幂等性，允许重叠区间的最小值查询。相同的重叠合并用于求和会重复计数。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · 元莲仙尊 | [粗粒度摘要失效后只细查未决行](13_SegmentMinCsr.md#rank-1) | [smcsr_fp16_large.h L2672–2700](../../extracted/SegmentMinCsr/rank1_submission_1819137/code/op_kernel/smcsr_fp16_large.h#L2672-L2700) |
| 第 2 名 · gcw_OTnEiQgj 的队伍 | [用容量不等式约束分层区间表](13_SegmentMinCsr.md#rank-2) | [segment_top_block.h L1648–1665](../../extracted/SegmentMinCsr/rank2_submission_1819085/code/op_kernel/segment_top_block.h#L1648-L1665) |
| 第 3 名 · sow 的队伍 | [将并列比较显式写成掩码](13_SegmentMinCsr.md#rank-3) | [ub_rmq_8_fp16.h L7–10](../../extracted/SegmentMinCsr/rank3_submission_1818015/code/op_kernel/ub_rmq_8_fp16.h#L7-L10) |

### 第 1 名 · 粗粒度摘要失效后只细查未决行

窄 8 列半精度路径与 FP32 树形路径分开，依据 UB 和核数决定 PATH。半精度按列宽进入组压缩、窄 8 列、单列等内核。窄 8 列对应 Fp16Narrow8L2StKernel。

ResolveCoarseMissesWithFine32 遍历 failedPtr，从段指针恢复左右边界，用 b 和 e−1 判断是否落在同一细块。3513 行可见调用。

**复用条件**　把二次查询集中在无法由粗摘要确认的段。使用 e−1 前要保证空段已处理，修正确认时同时比较值和最早行号。

[源码证据与行段表](13_SegmentMinCsr.md#rank-1)

### 第 2 名 · 用容量不等式约束分层区间表

根据列宽决定原子块与上层块的移位、索引宽度和表间距。检查表层数、空槽编码、UB 与输出暂存容量后才选模式 7。模式 7 调 DispatchTopBlock。半精度还区分极少段与一般段路径，其他情况有回退。

按宽度选宽列或 32、16、8 列的 SolveF32Spec，模板里的分组尺度对应 Host 的预算。

**复用条件**　在 Host 和设备两端同步改变分块，尤其检查 16 位局部索引的可表示范围。零工作区仍可能有输出暂存与同步成本。

[源码证据与行段表](13_SegmentMinCsr.md#rank-2)

### 第 3 名 · 将并列比较显式写成掩码

两行压缩代码包含多组 SPLIT 选择、输出字节核算以及回退规划。展开短宏可见 OrderedFloat、各类片上区间查询以及 completed 失败后的半精度或标量回退。

叶块阶段轮转缓冲，分别比较奇偶候选的值小于、值相等和下标小于。合并时需要让等值的较早下标胜出。

**复用条件**　验证有限值、正负零和跨块并列。入口末尾另有系统工作区宏替换，依赖生成包装代码，不作为可直接迁移的算法步骤。

[源码证据与行段表](13_SegmentMinCsr.md#rank-3)

## 最小复核样例

src=[3,1,1,2]，indptr=[0,0,3,3,4]，值应为 [0,1,0,2]，索引为 [4,1,4,3]。再把两个并列项放在第 31、32 行。

## 如何做对照实验

对短段为主、单一超长段和跨块密集并列三组分别记录建表、查询、失败修复成本及索引错误率。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
