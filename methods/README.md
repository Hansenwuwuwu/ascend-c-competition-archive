# 可复用方法检索

## 2026 制造行业算子专场

[十类跨题方法与 45 份实现索引](../archives/2026-manufacturing/deep_audit/DESIGN_CLASSIFICATION.md) · [题目对应的算例](../archives/2026-manufacturing/deep_audit/SPEC_CONTRACTS.md)

| 优化目标 | 推荐对照 | 需要保留的条件 |
|---|---|---|
| 少算不可能命中的点 | [BallQuery](../archives/2026-manufacturing/deep_audit/problems/01_BallQuery_REVIEW.md) 与 [CylinderQuery](../archives/2026-manufacturing/deep_audit/problems/10_CylinderQuery_REVIEW.md) | 判空必须为充分条件，未通过要有完整搜索 |
| 尽早复用 UB | [ComplexAbs](../archives/2026-manufacturing/deep_audit/problems/05_ComplexAbs_REVIEW.md) 与 [FourierTransform2D](../archives/2026-manufacturing/deep_audit/problems/08_FourierTransform2D_REVIEW.md) | 分开跟踪输入最后一次读和输出搬运结束 |
| 选择合适的区间摘要 | [SegmentMinCsr](../archives/2026-manufacturing/deep_audit/problems/13_SegmentMinCsr_REVIEW.md) 与 [SpmmSum](../archives/2026-manufacturing/deep_audit/problems/14_SpmmSum_REVIEW.md) | 带首索引的最小值允许重叠，求和前缀差另需控制舍入 |
| 降低图数据的重复访存 | [GatherCoo](../archives/2026-manufacturing/deep_audit/problems/11_GatherCoo_REVIEW.md) 与 [RandomWalk](../archives/2026-manufacturing/deep_audit/problems/12_RandomWalk_REVIEW.md) | 重排行号保留输出位置，邻接缓存校验标签和有效区间 |

## 2026 电力行业算子专场

完整的逐题条件与限制见[P/F/G分类总报告](../archives/2026-electric-power/deep_audit/DESIGN_CLASSIFICATION.md)。本页是检索入口，不是已实测提速的模板库。

|先遇到什么问题|优先阅读的机制与来源|迁移前必须确认|
|---|---|---|
|中间转置/Gather很多|SplineConv消费者布局、Fire规则转置与索引|消费者访问、dtype/字节单位、tail和SDK|
|多任务重复读同样数据|Fire prior、Tree segment、solve多RHS因子复用|真实不变维、UB容量与负载尾部|
|每个stage都在等整个stage|det关键十字优先、Spline面板ready、solve关键panel发布|data-ready、reader-done、slot回收和退出协议|
|全程高精太贵|pinv Newton、solve/lstsq精化、eigh证书、Tree歧义修复|误差证书是否充分、失败回退是否完整|
|Scalar地址/索引初始化过多|Fire与Tree seed、广播/倍增生成规则索引|索引上界、字节单位、所有消费lane|
|tiny通用逻辑开销大|静态专核、冷热分离、小输出独占|合法shape覆盖、真实常量传播、目标机对照|

新增方法卡建议固定记录：`来源提交与行段 / P-F-G范围 / 原计算与新计算 / 数学前提 / shape与资源 / SDK / 数值风险 / 正确性测试 / 同环境paired实测 / 迁移建议`。未验证时明确写R，不因出现在高名次源码里就写成E。
