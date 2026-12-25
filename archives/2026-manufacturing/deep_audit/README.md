# 制造专场源码审读

[原题与代码](../README.md) · [题目规则与最小算例](SPEC_CONTRACTS.md) · [跨题方法](DESIGN_CLASSIFICATION.md) · [覆盖汇总](COVERAGE_SUMMARY.json)

先看每题的三份设计对照，再按提交查看源码证据。公示名次沿用 2026 年 12 月的预赛拟晋级名单。

| 题目 | 三份实现对照 | 源码证据 | 文件 | 物理行 | 连续行段 |
|---|---|---|---:|---:|---:|
| 01 BallQuery | [按输入顺序找球内前 K 点](problems/01_BallQuery_REVIEW.md) | [账本](problems/01_BallQuery.md) | 24 | 11,288 | [370](coverage/01_BallQuery.json) |
| 02 FurthestPointSample | [最远点采样的串行依赖](problems/02_FurthestPointSample_REVIEW.md) | [账本](problems/02_FurthestPointSample.md) | 25 | 23,606 | [853](coverage/02_FurthestPointSample.json) |
| 03 GridCluster | [网格编号的整数边界](problems/03_GridCluster_REVIEW.md) | [账本](problems/03_GridCluster.md) | 24 | 9,035 | [277](coverage/03_GridCluster.json) |
| 04 Radius | [邻域查询要保留全局顺序](problems/04_Radius_REVIEW.md) | [账本](problems/04_Radius.md) | 48 | 45,151 | [1,104](coverage/04_Radius.json) |
| 05 ComplexAbs | [交错复数的模长与搬运流水](problems/05_ComplexAbs_REVIEW.md) | [账本](problems/05_ComplexAbs.md) | 24 | 1,936 | [117](coverage/05_ComplexAbs.json) |
| 06 ComplexDiv | [广播方向与复数除法](problems/06_ComplexDiv_REVIEW.md) | [账本](problems/06_ComplexDiv.md) | 30 | 22,250 | [618](coverage/06_ComplexDiv.json) |
| 07 ComplexExp | [复指数的幅角缩减](problems/07_ComplexExp_REVIEW.md) | [账本](problems/07_ComplexExp.md) | 25 | 7,226 | [343](coverage/07_ComplexExp.json) |
| 08 FourierTransform2D | [二维傅里叶变换的分解与重排](problems/08_FourierTransform2D_REVIEW.md) | [账本](problems/08_FourierTransform2D.md) | 31 | 28,755 | [939](coverage/08_FourierTransform2D.json) |
| 09 FusedPropStep | [频域传播把乘子放在哪一层](problems/09_FusedPropStep_REVIEW.md) | [账本](problems/09_FusedPropStep.md) | 36 | 28,851 | [1,128](coverage/09_FusedPropStep.json) |
| 10 CylinderQuery | [有限圆柱内的按序选点](problems/10_CylinderQuery_REVIEW.md) | [账本](problems/10_CylinderQuery.md) | 27 | 18,878 | [516](coverage/10_CylinderQuery.json) |
| 11 GatherCoo | [按索引搬运特征行](problems/11_GatherCoo_REVIEW.md) | [账本](problems/11_GatherCoo.md) | 36 | 14,752 | [419](coverage/11_GatherCoo.json) |
| 12 RandomWalk | [给定随机流的图游走](problems/12_RandomWalk_REVIEW.md) | [账本](problems/12_RandomWalk.md) | 33 | 20,610 | [788](coverage/12_RandomWalk.json) |
| 13 SegmentMinCsr | [分段最小值必须携带首个下标](problems/13_SegmentMinCsr_REVIEW.md) | [账本](problems/13_SegmentMinCsr.md) | 52 | 17,427 | [559](coverage/13_SegmentMinCsr.json) |
| 14 SpmmSum | [从边前缀恢复稀疏行和](problems/14_SpmmSum_REVIEW.md) | [账本](problems/14_SpmmSum.md) | 36 | 37,460 | [916](coverage/14_SpmmSum.json) |
| 15 Spspmm | [稀疏乘法分开处理结构与数值](problems/15_Spspmm_REVIEW.md) | [账本](problems/15_Spspmm.md) | 29 | 41,620 | [1,015](coverage/15_Spspmm.json) |

## 怎样理解覆盖范围

2026-12-25 按归档 SHA-256 固定版本。45 份工程共 480 个文件、328,845 个物理行，其中含头文件、宏、构建文件、说明和空行。使用 UTF-8-SIG 解码后按 splitlines 计数。

- **逐行静态检查**覆盖全部文件。先去除注释与字符串的干扰，再逐行记录角色和操作线索。每份提交的行段表按函数及连续行号组织。长函数再分段，保留首个命中位置及命中行数。覆盖记录含文件哈希、每行分类序列的摘要与连续区间。
- **语义复核**覆盖 45 份提交的重点分支。每份给出三处带原始行号的证据，解释条件、数据流或数值处理，并列出迁移限制。未对 328,845 行逐行手工释义，也未证明每个模板均被选中。行段索引不能替代算法证明。
- **算例**是小规模 CPU 数学对照，只验证文档中的部分规则。未运行第三方构建脚本或算子，没有设备时延、正确性回归或单项加速比结论。

## 三处对照

1. [BallQuery](problems/01_BallQuery_REVIEW.md) 与 [Radius](problems/04_Radius_REVIEW.md) 都可用位图按序截断。半径等号、无命中填充和索引对格式不同。
2. [ComplexExp](problems/07_ComplexExp.md) 的公示 Host 注册和现存题面有精度差异。[GatherCoo](problems/11_GatherCoo.md) 的题面表格与正文类型数量也不一致。两者都需要先确认目标接口。
3. [SegmentMinCsr](problems/13_SegmentMinCsr_REVIEW.md) 可用带首索引的最小值合并重叠区间。[SpmmSum](problems/14_SpmmSum_REVIEW.md) 的加法不具有这个性质，端点差还需验证舍入。

## 怎样读行段表

例如 [1788131](ledger/1788131.md) 中的操作链接指向原文件，括号是该类别在行段内的命中行数，同一行可出现多个类别。词法匹配可能命中声明或未启用的分支。函数名由 C++ 语法树辅助定位，遇到 CANN 宏或条件编译时可能缺失或近似。未识别的表达式仍保留原行号。没有把名称或注释中的性能描述当作实测结果。

从本目录运行以下四项命令，仅需 Python 3.11 以上和标准库。

~~~bash
python3 check_coverage.py
python3 test_contracts.py
python3 line_trace.py 1788131 op_kernel/ball_query.cpp 1871 1900
python3 line_trace.py 1817698 op_kernel/fused_prop_step.cpp 3241 3241 --expand
~~~

[逐行查看器](line_trace.py) 在查看命中重点行段时一并显示语义复核，并标记常见硬事件与原生搬运指令的方向。它不判断跨分支的事件配对。对三份密集宏代码提供短对象宏的有限文本替换。该功能不读取外部头文件，不展开完整的函数式宏，也不模拟编译器的条件选择。原文件与原始行号始终保留。

仅在需要重建行段表时运行 [rebuild_ledgers.py](rebuild_ledgers.py)，依赖 tree-sitter 0.25.2 与 tree-sitter-cpp 0.23.4。重建只更新静态表和范围数据，不生成语义结论。
