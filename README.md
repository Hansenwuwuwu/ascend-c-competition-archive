# Ascend C 算子竞赛档案

这里保存公开的昇腾算子竞赛材料，以及围绕这些材料完成的源码审读和方法整理。目标是让以后遇到相近题目时，能从题目契约出发找到可参考的实现，而不是只留下一个代码压缩包或一串技巧名称。

两个专场均可按题号检索题面、提交工程和设计复盘。要比较不同题目的优化方案，请从[可复用方法](methods/README.md)进入。

## 2026 制造行业算子专场

[15 题与 45 份提交](archives/2026-manufacturing/README.md) · [CANNJudge 题面](archives/2026-manufacturing/problems/README.md) · [逐文件目录](archives/2026-manufacturing/SOURCE_CATALOG.md)

[15 题优化对照与源码证据](archives/2026-manufacturing/deep_audit/README.md) · [跨题方法及迁移条件](archives/2026-manufacturing/deep_audit/DESIGN_CLASSIFICATION.md) · [题目规则与最小算例](archives/2026-manufacturing/deep_audit/SPEC_CONTRACTS.md)

下表按预赛复核后的拟晋级名单排列。点击题名查看题面，点击提交 ID 进入代码工程。名次仅指[公示](https://globalcomputing.feishu.cn/wiki/S8rgwAFRZixsgvkNrXUctG8HnGg)中的顺序。

| 题号 | 方向 | 题面 | 打印版 | 第 1 名 | 第 2 名 | 第 3 名 | 优化思路 |
|---|---|---|---|---|---|---|---|
| 01 | 点云计算 | [BallQuery](archives/2026-manufacturing/problems/01_BallQuery.md) | [PDF](archives/2026-manufacturing/problems/01_BallQuery.pdf) | [1788131](archives/2026-manufacturing/extracted/BallQuery/rank1_submission_1788131/code/) | [1809062](archives/2026-manufacturing/extracted/BallQuery/rank2_submission_1809062/code/) | [1814911](archives/2026-manufacturing/extracted/BallQuery/rank3_submission_1814911/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/01_BallQuery_REVIEW.md) |
| 02 | 点云计算 | [FurthestPointSample](archives/2026-manufacturing/problems/02_FurthestPointSample.md) | [PDF](archives/2026-manufacturing/problems/02_FurthestPointSample.pdf) | [1816271](archives/2026-manufacturing/extracted/FurthestPointSample/rank1_submission_1816271/code/) | [1816459](archives/2026-manufacturing/extracted/FurthestPointSample/rank2_submission_1816459/code/) | [1817642](archives/2026-manufacturing/extracted/FurthestPointSample/rank3_submission_1817642/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/02_FurthestPointSample_REVIEW.md) |
| 03 | 点云计算 | [GridCluster](archives/2026-manufacturing/problems/03_GridCluster.md) | [PDF](archives/2026-manufacturing/problems/03_GridCluster.pdf) | [1817360](archives/2026-manufacturing/extracted/GridCluster/rank1_submission_1817360/code/) | [1810223](archives/2026-manufacturing/extracted/GridCluster/rank2_submission_1810223/code/) | [1813992](archives/2026-manufacturing/extracted/GridCluster/rank3_submission_1813992/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/03_GridCluster_REVIEW.md) |
| 04 | 点云计算 | [Radius](archives/2026-manufacturing/problems/04_Radius.md) | [PDF](archives/2026-manufacturing/problems/04_Radius.pdf) | [1816765](archives/2026-manufacturing/extracted/Radius/rank1_submission_1816765/code/) | [1811106](archives/2026-manufacturing/extracted/Radius/rank2_submission_1811106/code/) | [1817896](archives/2026-manufacturing/extracted/Radius/rank3_submission_1817896/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/04_Radius_REVIEW.md) |
| 05 | 仿真计算 | [ComplexAbs](archives/2026-manufacturing/problems/05_ComplexAbs.md) | [PDF](archives/2026-manufacturing/problems/05_ComplexAbs.pdf) | [1793979](archives/2026-manufacturing/extracted/ComplexAbs/rank1_submission_1793979/code/) | [1783913](archives/2026-manufacturing/extracted/ComplexAbs/rank2_submission_1783913/code/) | [1757502](archives/2026-manufacturing/extracted/ComplexAbs/rank3_submission_1757502/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/05_ComplexAbs_REVIEW.md) |
| 06 | 仿真计算 | [ComplexDiv](archives/2026-manufacturing/problems/06_ComplexDiv.md) | [PDF](archives/2026-manufacturing/problems/06_ComplexDiv.pdf) | [1816137](archives/2026-manufacturing/extracted/ComplexDiv/rank1_submission_1816137/code/) | [1818919](archives/2026-manufacturing/extracted/ComplexDiv/rank2_submission_1818919/code/) | [1816062](archives/2026-manufacturing/extracted/ComplexDiv/rank3_submission_1816062/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/06_ComplexDiv_REVIEW.md) |
| 07 | 仿真计算 | [ComplexExp](archives/2026-manufacturing/problems/07_ComplexExp.md) | [PDF](archives/2026-manufacturing/problems/07_ComplexExp.pdf) | [1817214](archives/2026-manufacturing/extracted/ComplexExp/rank1_submission_1817214/code/) | [1817709](archives/2026-manufacturing/extracted/ComplexExp/rank2_submission_1817709/code/) | [1794590](archives/2026-manufacturing/extracted/ComplexExp/rank3_submission_1794590/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/07_ComplexExp_REVIEW.md) |
| 08 | 仿真计算 | [FourierTransform2D](archives/2026-manufacturing/problems/08_FourierTransform2D.md) | [PDF](archives/2026-manufacturing/problems/08_FourierTransform2D.pdf) | [1813812](archives/2026-manufacturing/extracted/FourierTransform2D/rank1_submission_1813812/code/) | [1805076](archives/2026-manufacturing/extracted/FourierTransform2D/rank2_submission_1805076/code/) | [1818871](archives/2026-manufacturing/extracted/FourierTransform2D/rank3_submission_1818871/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/08_FourierTransform2D_REVIEW.md) |
| 09 | 仿真计算 | [FusedPropStep](archives/2026-manufacturing/problems/09_FusedPropStep.md) | [PDF](archives/2026-manufacturing/problems/09_FusedPropStep.pdf) | [1816766](archives/2026-manufacturing/extracted/FusedPropStep/rank1_submission_1816766/code/) | [1814241](archives/2026-manufacturing/extracted/FusedPropStep/rank2_submission_1814241/code/) | [1817698](archives/2026-manufacturing/extracted/FusedPropStep/rank3_submission_1817698/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/09_FusedPropStep_REVIEW.md) |
| 10 | 机器人抓取 | [CylinderQuery](archives/2026-manufacturing/problems/10_CylinderQuery.md) | [PDF](archives/2026-manufacturing/problems/10_CylinderQuery.pdf) | [1818423](archives/2026-manufacturing/extracted/CylinderQuery/rank1_submission_1818423/code/) | [1803304](archives/2026-manufacturing/extracted/CylinderQuery/rank2_submission_1803304/code/) | [1796827](archives/2026-manufacturing/extracted/CylinderQuery/rank3_submission_1796827/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/10_CylinderQuery_REVIEW.md) |
| 11 | 图计算 | [GatherCoo](archives/2026-manufacturing/problems/11_GatherCoo.md) | [PDF](archives/2026-manufacturing/problems/11_GatherCoo.pdf) | [1812948](archives/2026-manufacturing/extracted/GatherCoo/rank1_submission_1812948/code/) | [1818395](archives/2026-manufacturing/extracted/GatherCoo/rank2_submission_1818395/code/) | [1802603](archives/2026-manufacturing/extracted/GatherCoo/rank3_submission_1802603/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/11_GatherCoo_REVIEW.md) |
| 12 | 图计算 | [RandomWalk](archives/2026-manufacturing/problems/12_RandomWalk.md) | [PDF](archives/2026-manufacturing/problems/12_RandomWalk.pdf) | [1818789](archives/2026-manufacturing/extracted/RandomWalk/rank1_submission_1818789/code/) | [1798331](archives/2026-manufacturing/extracted/RandomWalk/rank2_submission_1798331/code/) | [1813632](archives/2026-manufacturing/extracted/RandomWalk/rank3_submission_1813632/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/12_RandomWalk_REVIEW.md) |
| 13 | 图计算 | [SegmentMinCsr](archives/2026-manufacturing/problems/13_SegmentMinCsr.md) | [PDF](archives/2026-manufacturing/problems/13_SegmentMinCsr.pdf) | [1819137](archives/2026-manufacturing/extracted/SegmentMinCsr/rank1_submission_1819137/code/) | [1819085](archives/2026-manufacturing/extracted/SegmentMinCsr/rank2_submission_1819085/code/) | [1818015](archives/2026-manufacturing/extracted/SegmentMinCsr/rank3_submission_1818015/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/13_SegmentMinCsr_REVIEW.md) |
| 14 | 图计算 | [SpmmSum](archives/2026-manufacturing/problems/14_SpmmSum.md) | [PDF](archives/2026-manufacturing/problems/14_SpmmSum.pdf) | [1815121](archives/2026-manufacturing/extracted/SpmmSum/rank1_submission_1815121/code/) | [1816580](archives/2026-manufacturing/extracted/SpmmSum/rank2_submission_1816580/code/) | [1816157](archives/2026-manufacturing/extracted/SpmmSum/rank3_submission_1816157/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/14_SpmmSum_REVIEW.md) |
| 15 | 图计算 | [Spspmm](archives/2026-manufacturing/problems/15_Spspmm.md) | [PDF](archives/2026-manufacturing/problems/15_Spspmm.pdf) | [1819180](archives/2026-manufacturing/extracted/Spspmm/rank1_submission_1819180/code/) | [1818496](archives/2026-manufacturing/extracted/Spspmm/rank2_submission_1818496/code/) | [1819072](archives/2026-manufacturing/extracted/Spspmm/rank3_submission_1819072/code/) | [复盘](archives/2026-manufacturing/deep_audit/problems/15_Spspmm_REVIEW.md) |

## 电力专场阅读指南

如果只想快速了解某个题，按这个顺序阅读：

1. 打开[题目索引与审计进度](archives/2026-electric-power/deep_audit/README.md)，找到对应题号。
2. 先读该题的“设计复盘”，了解题目实质、各份提交的路线、值得研究的设计和迁移限制。
3. 需要核对源码依据时，再读对应的“逐行证据账本”和覆盖记录。
4. 移植之前回到原题PDF及[题面契约汇总](archives/2026-electric-power/deep_audit/SPEC_CONTRACTS.md)，确认 shape、dtype、精度和输出边界没有变化。

全库导航：

- [十题设计分类与跨题方法](archives/2026-electric-power/deep_audit/DESIGN_CLASSIFICATION.md)：按题目专属、同类问题可迁移、通用编排分类，并注明适用条件和反例。
- [可复用方法目录](methods/README.md)：按优化方法检索，不需要先知道原题编号。
- [2026电力专场材料目录](archives/2026-electric-power/README.md)：题目PDF、公开提交、原始压缩包和来源信息。
- [源码文件目录](archives/2026-electric-power/SOURCE_CATALOG.md)：按题目和提交查找代码文件。
- [第三方材料说明](THIRD_PARTY_NOTICES.md)：来源、许可证和再分发注意事项。

## 2026 电力行业算子专场

本部分根据[公开公示页面](https://globalcomputing.feishu.cn/wiki/OpFlwqe4Ji7jLvkRWRDcIrXRn3b)建立，网页快照采集于2026-11-08。页面记录的公示期为2026-11-08至2026-11-10，因此下表中的提交顺序沿用快照里的“决策顺序”，不把它表述为公示期结束后重新核定的最终名次。

本届 CANNJudge 评测机为 CANN 9.0.0.0、Ascend 910B4、20 AIC。题目契约和评测环境是本届固定条件；R 只在把思路迁移到其他题目或比赛时提示需要保留的前提。

| 题号 | 题目 | 原题PDF | 公开提交源码 | 设计复盘 | 逐行审读账本 |
|---|---|---|---|---|---|
| 01 | SafetyBeltViolationGeometry | [PDF](archives/2026-electric-power/problems/01_SafetyBeltViolationGeometry.pdf) | [3份](archives/2026-electric-power/extracted/SafetyBeltViolationGeometry/) | [复盘](archives/2026-electric-power/deep_audit/problems/01_SafetyBeltViolationGeometry_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/01_SafetyBeltViolationGeometry.md) |
| 02 | pinv | [PDF](archives/2026-electric-power/problems/02_pinv.pdf) | [3份](archives/2026-electric-power/extracted/pinv/) | [复盘](archives/2026-electric-power/deep_audit/problems/02_pinv_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/02_pinv.md) |
| 03 | SplineConv | [PDF](archives/2026-electric-power/problems/03_SplineConv.pdf) | [3份](archives/2026-electric-power/extracted/SplineConv/) | [复盘](archives/2026-electric-power/deep_audit/problems/03_SplineConv_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/03_SplineConv.md) |
| 04 | det | [PDF](archives/2026-electric-power/problems/04_det.pdf) | [3份](archives/2026-electric-power/extracted/det/) | [复盘](archives/2026-electric-power/deep_audit/problems/04_det_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/04_det.md) |
| 05 | SwiGLU | [PDF](archives/2026-electric-power/problems/05_SwiGLU.pdf) | [前三名源码 ZIP 与解压目录](archives/2026-electric-power/README.md) | [设计复盘](archives/2026-electric-power/deep_audit/problems/05_SwiGLU_REVIEW.md) | [完整源码审计](archives/2026-electric-power/deep_audit/problems/05_SwiGLU_TOP3_LOCAL_SUPPLEMENT_20261109.md) |
| 06 | lstsq | [PDF](archives/2026-electric-power/problems/06_lstsq.pdf) | [3份](archives/2026-electric-power/extracted/lstsq/) | [复盘](archives/2026-electric-power/deep_audit/problems/06_lstsq_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/06_lstsq.md) |
| 07 | FireCandidateDecodeFusion | [PDF](archives/2026-electric-power/problems/07_FireCandidateDecodeFusion.pdf) | [3份](archives/2026-electric-power/extracted/FireCandidateDecodeFusion/) | [复盘](archives/2026-electric-power/deep_audit/problems/07_FireCandidateDecodeFusion_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/07_FireCandidateDecodeFusion.md) |
| 08 | eigh | [PDF](archives/2026-electric-power/problems/08_eigh.pdf) | [3份](archives/2026-electric-power/extracted/eigh/) | [复盘](archives/2026-electric-power/deep_audit/problems/08_eigh_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/08_eigh.md) |
| 09 | solve | [PDF](archives/2026-electric-power/problems/09_solve.pdf) | [3份](archives/2026-electric-power/extracted/solve/) | [复盘](archives/2026-electric-power/deep_audit/problems/09_solve_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/09_solve.md) |
| 10 | TreeLineMinDistance | [PDF](archives/2026-electric-power/problems/10_TreeLineMinDistance.pdf) | [3份](archives/2026-electric-power/extracted/TreeLineMinDistance/) | [复盘](archives/2026-electric-power/deep_audit/problems/10_TreeLineMinDistance_REVIEW.md) | [账本](archives/2026-electric-power/deep_audit/problems/10_TreeLineMinDistance.md) |

原始PDF由仓库维护者提供；题面PDF的SHA-256与审计时使用的材料一致。题目正式名称为“电力巡检算子 SwiGLU”。2026-11-08 公示快照没有该题获奖源码；之后用户提供的前三名 ZIP 已作为独立的本地补充材料归档，来源、名次映射和权利边界见[赛事归档说明](archives/2026-electric-power/README.md)。

## 电力专场审计范围

九道有公开提交的题目共27份提交、271个源码文件、139,460行源码，完成了首轮连续源码审读。每题的逐文件范围和哈希记录在 `archives/2026-electric-power/deep_audit/coverage/`；全局统计见[覆盖清单](archives/2026-electric-power/deep_audit/COVERAGE_SUMMARY.json)。重复的相同源码按哈希核对后复用审读记录，不重复计作新的算法实现。

设计复盘是在已有审读账本基础上的二次整理，重点回答：每份实现的大致算法路线是什么、设计的亮点在哪里、哪些结构可能适用于同类问题、迁移时要保留什么前提。它不是又一轮逐行重读。获奖提交的通过情况、分数和公开耗时按官方结果记录；本地没有重跑原始提交。

报告用以下标记区分证据：

- `P`：只对该题公式或契约成立的设计。
- `F`：可能迁移到一类相似问题的算法或数据布局。
- `G`：跨算子的调度、缓冲、owner或异步编排原则。
- `S`：源码审读确认的实现事实；`M`：解释设计所依据的数学关系及条件。
- `R`：迁移到其他题目或比赛时需要满足的复用前提；`E`：本届官方评测结果，包括 Pass、分数和公开耗时。

官方结果记录的是整份获奖提交在本届 Judge 上的表现，不用于推断某个单项技巧的独立贡献。只有我们要判断后续某项改动带来多少收益时，才需要对照实验；不要求为获奖源码逐项消融或本地复测。

## 仓库怎么维护

- `archives/2026-manufacturing/` 保存 15 道预赛题的 Markdown 原文、排印 PDF、45 个公示 ZIP 和解压工程。已对全部文件做逐行静态检查，并复核每份提交的重点路径。覆盖范围和未验证事项见[审读说明](archives/2026-manufacturing/deep_audit/README.md)。
- `archives/2026-electric-power/raw/` 保存收到的原始压缩包；`extracted/` 保存解压源码；`problems/` 保存题面PDF。审计和本地实验不应改写这些原始材料。
- `deep_audit/` 保存题面契约、设计复盘、逐行审读账本和覆盖记录。新增审计结论应能回到具体源码文件/行段，并注明证据级别。
- `methods/` 汇总跨题可迁移的方法。进入方法索引不代表适用于所有题；每条方法都应保留必要前提和失效边界。
- 自己的移植与实验放在独立目录，记录来源提交、改动内容、CANN版本、芯片、shape、正确性结果和重复测量。不要直接在 `extracted/` 里修改第三方代码。

公开网页可访问不等于允许任意再分发或改编。使用代码或题面前先核对[第三方材料说明](THIRD_PARTY_NOTICES.md)、原始许可和下一场竞赛规则；本仓库没有为所有第三方材料统一添加MIT等许可证。

## 本地校验

需要 Python 3.11 或更新版本；仓库校验脚本不依赖第三方Python包：

```bash
python -m unittest discover -s tests -v
python archives/2026-electric-power/deep_audit/check_coverage.py
python archives/2026-electric-power/deep_audit/check_report_links.py
python tools/archive_checks.py
python archives/2026-manufacturing/deep_audit/check_coverage.py
python archives/2026-manufacturing/deep_audit/test_contracts.py
```

这些脚本检查文档链接、归档哈希、ZIP CRC、PDF、审读范围和部分敏感凭证模式；它们不会编译或运行归档中的算子代码。凭证扫描只能辅助发现，不保证覆盖所有秘密，新增材料仍需人工检查。

仓库提供了只读自动校验模板 `tools/archive-checks.workflow.yml`，当前尚未启用GitHub Actions；启用需要单独确认工作流权限及action版本。
