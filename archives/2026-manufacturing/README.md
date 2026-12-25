# 2026 制造行业算子专场 · 预赛公示代码

[飞书公示原文](https://globalcomputing.feishu.cn/wiki/S8rgwAFRZixsgvkNrXUctG8HnGg) · [CANNJudge 预赛](https://cannjudge.cn/public/gcc_2026_mfg) · 2026-12-25 采集

**15 道题，45 份提交，480 个解压文件。** 组委会于 12 月 10 日公布预赛复核后的拟晋级名单，公示截至 12 月 14 日 17:00（北京时间）。下列名次按原文记录，不代表线下决赛成绩或奖金分配。

点击提交 ID 打开完整工程，Host 和 Kernel 列直接定位分块函数与设备端入口。每题的短说明归纳题面中的计算规则和阅读重点。原始 ZIP 已比对附件大小、校验 CRC，解压文件与包内数据逐字节核对。逐行静态检查覆盖全部文件，语义复核聚焦每份提交的关键路径。未编译或在 NPU 上复测。

[15 题设计对照](deep_audit/README.md) · [复用方法](deep_audit/DESIGN_CLASSIFICATION.md) · [规则与算例](deep_audit/SPEC_CONTRACTS.md)

| 方向 | 题目 |
|---|---|
| 点云计算 | [BallQuery](#01-ballquery) · [FurthestPointSample](#02-furthestpointsample) · [GridCluster](#03-gridcluster) · [Radius](#04-radius) |
| 仿真计算 | [ComplexAbs](#05-complexabs) · [ComplexDiv](#06-complexdiv) · [ComplexExp](#07-complexexp) · [FourierTransform2D](#08-fouriertransform2d) · [FusedPropStep](#09-fusedpropstep) |
| 机器人抓取 | [CylinderQuery](#10-cylinderquery) |
| 图计算 | [GatherCoo](#11-gathercoo) · [RandomWalk](#12-randomwalk) · [SegmentMinCsr](#13-segmentmincsr) · [SpmmSum](#14-spmmsum) · [Spspmm](#15-spspmm) |

[题面与 PDF](problems/README.md) · [逐文件目录](SOURCE_CATALOG.md) · [公示摘录](source/announcement_extracted.md) · [附件元数据](source/attachments.json) · [提交清单](manifest.json) · [源码散列](source_index.json) · [ZIP 散列](SHA256SUMS.txt) · [第三方声明](../../THIRD_PARTY_NOTICES.md)

从仓库根目录运行 `python3 tools/archive_checks.py` 可离线复核。公示附件标识仅用于定位公开资源，未保存登录会话或整页 HTML。

## 01 BallQuery

[三份优化思路](deep_audit/problems/01_BallQuery_REVIEW.md) · [源码证据与行段表](deep_audit/problems/01_BallQuery.md)

[点云计算 · 原题](problems/01_BallQuery.md) · [打印版](problems/01_BallQuery.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/ballquery)

按输入索引取前 K 个球内点，严格小于半径。缺位补首个命中索引，无命中填 0。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | m0_74028872 的队伍 | [1788131](extracted/BallQuery/rank1_submission_1788131/code/) | [L39](extracted/BallQuery/rank1_submission_1788131/code/op_host/ball_query.cpp#L39) | [L2064](extracted/BallQuery/rank1_submission_1788131/code/op_kernel/ball_query.cpp#L2064) | [ZIP](raw/BallQuery/rank1_submission_1788131.zip) |
| 2 | 南工喵喵 | [1809062](extracted/BallQuery/rank2_submission_1809062/code/) | [L10](extracted/BallQuery/rank2_submission_1809062/code/op_host/ball_query.cpp#L10) | [L3400](extracted/BallQuery/rank2_submission_1809062/code/op_kernel/ball_query.cpp#L3400) | [ZIP](raw/BallQuery/rank2_submission_1809062.zip) |
| 3 | 太乙玄御 | [1814911](extracted/BallQuery/rank3_submission_1814911/code/) | [L13](extracted/BallQuery/rank3_submission_1814911/code/op_host/ball_query.cpp#L13) | [L4710](extracted/BallQuery/rank3_submission_1814911/code/op_kernel/ball_query.cpp#L4710) | [ZIP](raw/BallQuery/rank3_submission_1814911.zip) |

## 02 FurthestPointSample

[三份优化思路](deep_audit/problems/02_FurthestPointSample_REVIEW.md) · [源码证据与行段表](deep_audit/problems/02_FurthestPointSample.md)

[点云计算 · 原题](problems/02_FurthestPointSample.md) · [打印版](problems/02_FurthestPointSample.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/furthestpointsample)

从索引 0 开始采样。最小平方距离并列时选最小索引，全重合时可反复选 0。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 尼古喵喵 | [1816271](extracted/FurthestPointSample/rank1_submission_1816271/code/) | [L355](extracted/FurthestPointSample/rank1_submission_1816271/code/op_host/furthest_point_sample.cpp#L355) | [L6270](extracted/FurthestPointSample/rank1_submission_1816271/code/op_kernel/furthest_point_sample.cpp#L6270) | [ZIP](raw/FurthestPointSample/rank1_submission_1816271.zip) |
| 2 | m0_74028872 的队伍 | [1816459](extracted/FurthestPointSample/rank2_submission_1816459/code/) | [L26](extracted/FurthestPointSample/rank2_submission_1816459/code/op_host/furthest_point_sample.cpp#L26) | [L2824](extracted/FurthestPointSample/rank2_submission_1816459/code/op_kernel/furthest_point_sample.cpp#L2824) | [ZIP](raw/FurthestPointSample/rank2_submission_1816459.zip) |
| 3 | amu_dong 的队伍 | [1817642](extracted/FurthestPointSample/rank3_submission_1817642/code/) | [L8](extracted/FurthestPointSample/rank3_submission_1817642/code/op_host/furthest_point_sample.cpp#L8) | [L7731](extracted/FurthestPointSample/rank3_submission_1817642/code/op_kernel/furthest_point_sample.cpp#L7731) | [ZIP](raw/FurthestPointSample/rank3_submission_1817642.zip) |

## 03 GridCluster

[三份优化思路](deep_audit/problems/03_GridCluster_REVIEW.md) · [源码证据与行段表](deep_audit/problems/03_GridCluster.md)

[点云计算 · 原题](problems/03_GridCluster.md) · [打印版](problems/03_GridCluster.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/gridcluster)

坐标除以网格宽度后向零截断。线性编号从第 0 维开始累积步长。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 锄大地之圆头耗子再出征 | [1817360](extracted/GridCluster/rank1_submission_1817360/code/) | [L9](extracted/GridCluster/rank1_submission_1817360/code/op_host/grid_cluster.cpp#L9) | [L2134](extracted/GridCluster/rank1_submission_1817360/code/op_kernel/grid_cluster.cpp#L2134) | [ZIP](raw/GridCluster/rank1_submission_1817360.zip) |
| 2 | qunzhongjia 的队伍 | [1810223](extracted/GridCluster/rank2_submission_1810223/code/) | [L13](extracted/GridCluster/rank2_submission_1810223/code/op_host/grid_cluster.cpp#L13) | [L3008](extracted/GridCluster/rank2_submission_1810223/code/op_kernel/grid_cluster.cpp#L3008) | [ZIP](raw/GridCluster/rank2_submission_1810223.zip) |
| 3 | dududu121 的队伍 | [1813992](extracted/GridCluster/rank3_submission_1813992/code/) | [L114](extracted/GridCluster/rank3_submission_1813992/code/op_host/grid_cluster.cpp#L114) | [L2659](extracted/GridCluster/rank3_submission_1813992/code/op_kernel/grid_cluster.cpp#L2659) | [ZIP](raw/GridCluster/rank3_submission_1813992.zip) |

## 04 Radius

[三份优化思路](deep_audit/problems/04_Radius_REVIEW.md) · [源码证据与行段表](deep_audit/problems/04_Radius.md)

[点云计算 · 原题](problems/04_Radius.md) · [打印版](problems/04_Radius.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/radius)

半径边界算命中。按扫描顺序写入索引对，空槽填 (-1, -1)，排除自身时比较全局索引。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 无根 | [1816765](extracted/Radius/rank1_submission_1816765/code/) | [L64](extracted/Radius/rank1_submission_1816765/code/op_host/radius.cpp#L64) | [L22](extracted/Radius/rank1_submission_1816765/code/op_kernel/radius.cpp#L22) | [ZIP](raw/Radius/rank1_submission_1816765.zip) |
| 2 | nikonikoni | [1811106](extracted/Radius/rank2_submission_1811106/code/) | [L58](extracted/Radius/rank2_submission_1811106/code/op_host/radius.cpp#L58) | [L6640](extracted/Radius/rank2_submission_1811106/code/op_kernel/radius.cpp#L6640) | [ZIP](raw/Radius/rank2_submission_1811106.zip) |
| 3 | 魔法火焰 | [1817896](extracted/Radius/rank3_submission_1817896/code/) | [L25](extracted/Radius/rank3_submission_1817896/code/op_host/radius.cpp#L25) | [L7068](extracted/Radius/rank3_submission_1817896/code/op_kernel/radius.cpp#L7068) | [ZIP](raw/Radius/rank3_submission_1817896.zip) |

## 05 ComplexAbs

[三份优化思路](deep_audit/problems/05_ComplexAbs_REVIEW.md) · [源码证据与行段表](deep_audit/problems/05_ComplexAbs.md)

[仿真计算 · 原题](problems/05_ComplexAbs.md) · [打印版](problems/05_ComplexAbs.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/complexabs)

复数输入逐元素求模，输出 float32。用单位圆和零输入对照实部、虚部的读取。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | rubye | [1793979](extracted/ComplexAbs/rank1_submission_1793979/code/) | [L20](extracted/ComplexAbs/rank1_submission_1793979/code/op_host/complex_abs.cpp#L20) | [L334](extracted/ComplexAbs/rank1_submission_1793979/code/op_kernel/complex_abs.cpp#L334) | [ZIP](raw/ComplexAbs/rank1_submission_1793979.zip) |
| 2 | bububu 的队伍 | [1783913](extracted/ComplexAbs/rank2_submission_1783913/code/) | [L41](extracted/ComplexAbs/rank2_submission_1783913/code/op_host/complex_abs.cpp#L41) | [L526](extracted/ComplexAbs/rank2_submission_1783913/code/op_kernel/complex_abs.cpp#L526) | [ZIP](raw/ComplexAbs/rank2_submission_1783913.zip) |
| 3 | GavinNull 的队伍 | [1757502](extracted/ComplexAbs/rank3_submission_1757502/code/) | [L9](extracted/ComplexAbs/rank3_submission_1757502/code/op_host/complex_abs.cpp#L9) | [L281](extracted/ComplexAbs/rank3_submission_1757502/code/op_kernel/complex_abs.cpp#L281) | [ZIP](raw/ComplexAbs/rank3_submission_1757502.zip) |

## 06 ComplexDiv

[三份优化思路](deep_audit/problems/06_ComplexDiv_REVIEW.md) · [源码证据与行段表](deep_audit/problems/06_ComplexDiv.md)

[仿真计算 · 原题](problems/06_ComplexDiv.md) · [打印版](problems/06_ComplexDiv.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/complexdiv)

两个输入按末维对齐广播，类型必须相同，除数非零。分别检查实数和复数路径。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 赏金猎人 | [1816137](extracted/ComplexDiv/rank1_submission_1816137/code/) | [L150](extracted/ComplexDiv/rank1_submission_1816137/code/op_host/complex_div.cpp#L150) | [L5974](extracted/ComplexDiv/rank1_submission_1816137/code/op_kernel/complex_div.cpp#L5974) | [ZIP](raw/ComplexDiv/rank1_submission_1816137.zip) |
| 2 | qunzhongjia 的队伍 | [1818919](extracted/ComplexDiv/rank2_submission_1818919/code/) | [L55](extracted/ComplexDiv/rank2_submission_1818919/code/op_host/complex_div.cpp#L55) | [L41](extracted/ComplexDiv/rank2_submission_1818919/code/op_kernel/complex_div.cpp#L41) | [ZIP](raw/ComplexDiv/rank2_submission_1818919.zip) |
| 3 | bububu 的队伍 | [1816062](extracted/ComplexDiv/rank3_submission_1816062/code/) | [L20](extracted/ComplexDiv/rank3_submission_1816062/code/op_host/complex_div.cpp#L20) | [L7425](extracted/ComplexDiv/rank3_submission_1816062/code/op_kernel/complex_div.cpp#L7425) | [ZIP](raw/ComplexDiv/rank3_submission_1816062.zip) |

## 07 ComplexExp

[三份优化思路](deep_audit/problems/07_ComplexExp_REVIEW.md) · [源码证据与行段表](deep_audit/problems/07_ComplexExp.md)

[仿真计算 · 原题](problems/07_ComplexExp.md) · [打印版](problems/07_ComplexExp.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/complexexp)

实数输入求指数。复数输入以实部决定模长，以虚部计算正弦和余弦。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | Piggy343288 的队伍 | [1817214](extracted/ComplexExp/rank1_submission_1817214/code/) | [L13](extracted/ComplexExp/rank1_submission_1817214/code/op_host/complex_exp.cpp#L13) | [L2487](extracted/ComplexExp/rank1_submission_1817214/code/op_kernel/complex_exp.cpp#L2487) | [ZIP](raw/ComplexExp/rank1_submission_1817214.zip) |
| 2 | 大梦仙尊 | [1817709](extracted/ComplexExp/rank2_submission_1817709/code/) | [L67](extracted/ComplexExp/rank2_submission_1817709/code/op_host/complex_exp.cpp#L67) | [L2243](extracted/ComplexExp/rank2_submission_1817709/code/op_kernel/complex_exp.cpp#L2243) | [ZIP](raw/ComplexExp/rank2_submission_1817709.zip) |
| 3 | 锄大地之圆头耗子再出征 | [1794590](extracted/ComplexExp/rank3_submission_1794590/code/) | [L38](extracted/ComplexExp/rank3_submission_1794590/code/op_host/complex_exp.cpp#L38) | [L818](extracted/ComplexExp/rank3_submission_1794590/code/op_kernel/complex_exp.cpp#L818) | [ZIP](raw/ComplexExp/rank3_submission_1794590.zip) |

## 08 FourierTransform2D

[三份优化思路](deep_audit/problems/08_FourierTransform2D_REVIEW.md) · [源码证据与行段表](deep_audit/problems/08_FourierTransform2D.md)

[仿真计算 · 原题](problems/08_FourierTransform2D.md) · [打印版](problems/08_FourierTransform2D.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/fouriertransform2d)

N、M 均为 2 的幂。正逆变换的指数符号相反，逆变换还需除以 N×M。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | ZC325 | [1813812](extracted/FourierTransform2D/rank1_submission_1813812/code/) | [L8](extracted/FourierTransform2D/rank1_submission_1813812/code/op_host/fourier_transform2_d.cpp#L8) | [L6918](extracted/FourierTransform2D/rank1_submission_1813812/code/op_kernel/fourier_transform2_d.cpp#L6918) | [ZIP](raw/FourierTransform2D/rank1_submission_1813812.zip) |
| 2 | 大梦仙尊 | [1805076](extracted/FourierTransform2D/rank2_submission_1805076/code/) | [L1355](extracted/FourierTransform2D/rank2_submission_1805076/code/op_host/fourier_transform2_d.cpp#L1355) | [L6920](extracted/FourierTransform2D/rank2_submission_1805076/code/op_kernel/fourier_transform2_d.cpp#L6920) | [ZIP](raw/FourierTransform2D/rank2_submission_1805076.zip) |
| 3 | ┊ฅ(=◕ω◕=) | [1818871](extracted/FourierTransform2D/rank3_submission_1818871/code/) | [L17](extracted/FourierTransform2D/rank3_submission_1818871/code/op_host/fourier_transform2_d.cpp#L17) | [L5511](extracted/FourierTransform2D/rank3_submission_1818871/code/op_kernel/fourier_transform2_d.cpp#L5511) | [ZIP](raw/FourierTransform2D/rank3_submission_1818871.zip) |

## 09 FusedPropStep

[三份优化思路](deep_audit/problems/09_FusedPropStep_REVIEW.md) · [源码证据与行段表](deep_audit/problems/09_FusedPropStep.md)

[仿真计算 · 原题](problems/09_FusedPropStep.md) · [打印版](problems/09_FusedPropStep.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/fusedpropstep)

频域乘子 h 沿批次广播。核对 norm 开关，避免重复或遗漏逆变换的缩放。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 无根 | [1816766](extracted/FusedPropStep/rank1_submission_1816766/code/) | [L1766](extracted/FusedPropStep/rank1_submission_1816766/code/op_host/fused_prop_step.cpp#L1766) | [L2261](extracted/FusedPropStep/rank1_submission_1816766/code/op_kernel/fused_prop_step.cpp#L2261) | [ZIP](raw/FusedPropStep/rank1_submission_1816766.zip) |
| 2 | 软糯 的队伍 | [1814241](extracted/FusedPropStep/rank2_submission_1814241/code/) | [L7](extracted/FusedPropStep/rank2_submission_1814241/code/op_host/fused_prop_step.cpp#L7) | [L588](extracted/FusedPropStep/rank2_submission_1814241/code/op_kernel/fused_prop_step.cpp#L588) | [ZIP](raw/FusedPropStep/rank2_submission_1814241.zip) |
| 3 | 瘫坐眩晕看椅子爆炸 | [1817698](extracted/FusedPropStep/rank3_submission_1817698/code/) | [L117](extracted/FusedPropStep/rank3_submission_1817698/code/op_host/fused_prop_step.cpp#L117) | [L3241](extracted/FusedPropStep/rank3_submission_1817698/code/op_kernel/fused_prop_step.cpp#L3241) | [ZIP](raw/FusedPropStep/rank3_submission_1817698.zip) |

## 10 CylinderQuery

[三份优化思路](deep_audit/problems/10_CylinderQuery_REVIEW.md) · [源码证据与行段表](deep_audit/problems/10_CylinderQuery.md)

[机器人抓取 · 原题](problems/10_CylinderQuery.md) · [打印版](problems/10_CylinderQuery.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/cylinderquery)

用转置矩阵作用于坐标差，径向和高度判断均为严格比较。按输入顺序选点。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | gcw_OTnEiQgj 的队伍 | [1818423](extracted/CylinderQuery/rank1_submission_1818423/code/) | [L9](extracted/CylinderQuery/rank1_submission_1818423/code/op_host/cylinder_query.cpp#L9) | [L2004](extracted/CylinderQuery/rank1_submission_1818423/code/op_kernel/cylinder_query.cpp#L2004) | [ZIP](raw/CylinderQuery/rank1_submission_1818423.zip) |
| 2 | 尼古喵喵 | [1803304](extracted/CylinderQuery/rank2_submission_1803304/code/) | [L813](extracted/CylinderQuery/rank2_submission_1803304/code/op_host/cylinder_query.cpp#L813) | [L6476](extracted/CylinderQuery/rank2_submission_1803304/code/op_kernel/cylinder_query.cpp#L6476) | [ZIP](raw/CylinderQuery/rank2_submission_1803304.zip) |
| 3 | m0_64484797 的队伍 | [1796827](extracted/CylinderQuery/rank3_submission_1796827/code/) | [L8](extracted/CylinderQuery/rank3_submission_1796827/code/op_host/cylinder_query.cpp#L8) | [L2683](extracted/CylinderQuery/rank3_submission_1796827/code/op_kernel/cylinder_query.cpp#L2683) | [ZIP](raw/CylinderQuery/rank3_submission_1796827.zip) |

## 11 GatherCoo

[三份优化思路](deep_audit/problems/11_GatherCoo_REVIEW.md) · [源码证据与行段表](deep_audit/problems/11_GatherCoo.md)

[图计算 · 原题](problems/11_GatherCoo.md) · [打印版](problems/11_GatherCoo.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/gathercoo)

按 index 逐行读取特征，重复索引仍要在各自位置输出。比较不同特征宽度的搬运方式。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | Helton 的队伍 | [1812948](extracted/GatherCoo/rank1_submission_1812948/code/) | [L31](extracted/GatherCoo/rank1_submission_1812948/code/op_host/gather_coo.cpp#L31) | [L2891](extracted/GatherCoo/rank1_submission_1812948/code/op_kernel/gather_coo.cpp#L2891) | [ZIP](raw/GatherCoo/rank1_submission_1812948.zip) |
| 2 | GavinNull 的队伍 | [1818395](extracted/GatherCoo/rank2_submission_1818395/code/) | [L9](extracted/GatherCoo/rank2_submission_1818395/code/op_host/gather_coo.cpp#L9) | [L1602](extracted/GatherCoo/rank2_submission_1818395/code/op_kernel/gather_coo.cpp#L1602) | [ZIP](raw/GatherCoo/rank2_submission_1818395.zip) |
| 3 | dududu121 的队伍 | [1802603](extracted/GatherCoo/rank3_submission_1802603/code/) | [L20](extracted/GatherCoo/rank3_submission_1802603/code/op_host/gather_coo.cpp#L20) | [L3511](extracted/GatherCoo/rank3_submission_1802603/code/op_kernel/gather_coo.cpp#L3511) | [ZIP](raw/GatherCoo/rank3_submission_1802603.zip) |

## 12 RandomWalk

[三份优化思路](deep_audit/problems/12_RandomWalk_REVIEW.md) · [源码证据与行段表](deep_audit/problems/12_RandomWalk.md)

[图计算 · 原题](problems/12_RandomWalk.md) · [打印版](problems/12_RandomWalk.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/randomwalk)

逐步消费给定的 rand。出度非正时停留，仍消耗当步随机数，不能假定 rowptr 单调。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | chuaiyize 的队伍 | [1818789](extracted/RandomWalk/rank1_submission_1818789/code/) | [L179](extracted/RandomWalk/rank1_submission_1818789/code/op_host/random_walk.cpp#L179) | [L4016](extracted/RandomWalk/rank1_submission_1818789/code/op_kernel/random_walk.cpp#L4016) | [ZIP](raw/RandomWalk/rank1_submission_1818789.zip) |
| 2 | meow | [1798331](extracted/RandomWalk/rank2_submission_1798331/code/) | [L157](extracted/RandomWalk/rank2_submission_1798331/code/op_host/random_walk.cpp#L157) | [L2970](extracted/RandomWalk/rank2_submission_1798331/code/op_kernel/random_walk.cpp#L2970) | [ZIP](raw/RandomWalk/rank2_submission_1798331.zip) |
| 3 | nikonikoni | [1813632](extracted/RandomWalk/rank3_submission_1813632/code/) | [L49](extracted/RandomWalk/rank3_submission_1813632/code/op_host/random_walk.cpp#L49) | [L2463](extracted/RandomWalk/rank3_submission_1813632/code/op_kernel/random_walk.cpp#L2463) | [ZIP](raw/RandomWalk/rank3_submission_1813632.zip) |

## 13 SegmentMinCsr

[三份优化思路](deep_audit/problems/13_SegmentMinCsr_REVIEW.md) · [源码证据与行段表](deep_audit/problems/13_SegmentMinCsr.md)

[图计算 · 原题](problems/13_SegmentMinCsr.md) · [打印版](problems/13_SegmentMinCsr.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/segmentmincsr)

最小值并列保留首次出现的全局行号。空段输出 0，索引填 E。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 元莲仙尊 | [1819137](extracted/SegmentMinCsr/rank1_submission_1819137/code/) | [L338](extracted/SegmentMinCsr/rank1_submission_1819137/code/op_host/segment_min_csr.cpp#L338) | [L14](extracted/SegmentMinCsr/rank1_submission_1819137/code/op_kernel/segment_min_csr.cpp#L14) | [ZIP](raw/SegmentMinCsr/rank1_submission_1819137.zip) |
| 2 | gcw_OTnEiQgj 的队伍 | [1819085](extracted/SegmentMinCsr/rank2_submission_1819085/code/) | [L16](extracted/SegmentMinCsr/rank2_submission_1819085/code/op_host/segment_min_csr.cpp#L16) | [L167](extracted/SegmentMinCsr/rank2_submission_1819085/code/op_kernel/segment_min_csr.cpp#L167) | [ZIP](raw/SegmentMinCsr/rank2_submission_1819085.zip) |
| 3 | sow 的队伍 | [1818015](extracted/SegmentMinCsr/rank3_submission_1818015/code/) | [L11](extracted/SegmentMinCsr/rank3_submission_1818015/code/op_host/segment_min_csr.cpp#L11) | [L26](extracted/SegmentMinCsr/rank3_submission_1818015/code/op_kernel/segment_min_csr.cpp#L26) | [ZIP](raw/SegmentMinCsr/rank3_submission_1818015.zip) |

## 14 SpmmSum

[三份优化思路](deep_audit/problems/14_SpmmSum_REVIEW.md) · [源码证据与行段表](deep_audit/problems/14_SpmmSum.md)

[图计算 · 原题](problems/14_SpmmSum.md) · [打印版](problems/14_SpmmSum.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/spmmsum)

按列升序做加权累加，空行写零。比较长行与短行的工作划分。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | 星宿仙尊 | [1815121](extracted/SpmmSum/rank1_submission_1815121/code/) | [L9](extracted/SpmmSum/rank1_submission_1815121/code/op_host/spmm_sum.cpp#L9) | [L87](extracted/SpmmSum/rank1_submission_1815121/code/op_kernel/spmm_sum.cpp#L87) | [ZIP](raw/SpmmSum/rank1_submission_1815121.zip) |
| 2 | 软糯 的队伍 | [1816580](extracted/SpmmSum/rank2_submission_1816580/code/) | [L13](extracted/SpmmSum/rank2_submission_1816580/code/op_host/spmm_sum.cpp#L13) | [L9460](extracted/SpmmSum/rank2_submission_1816580/code/op_kernel/spmm_sum.cpp#L9460) | [ZIP](raw/SpmmSum/rank2_submission_1816580.zip) |
| 3 | Polaris | [1816157](extracted/SpmmSum/rank3_submission_1816157/code/) | [L9](extracted/SpmmSum/rank3_submission_1816157/code/op_host/spmm_sum.cpp#L9) | [L8325](extracted/SpmmSum/rank3_submission_1816157/code/op_kernel/spmm_sum.cpp#L8325) | [ZIP](raw/SpmmSum/rank3_submission_1816157.zip) |

## 15 Spspmm

[三份优化思路](deep_audit/problems/15_Spspmm_REVIEW.md) · [源码证据与行段表](deep_audit/problems/15_Spspmm.md)

[图计算 · 原题](problems/15_Spspmm.md) · [打印版](problems/15_Spspmm.pdf) · [CANNJudge](https://cannjudge.cn/public/gcc_2026_mfg/spspmm)

按行主序写 COO 结果，保留相消为零的结构项。未用槽位的索引填 (-1, -1)。

| 公示名次 | 队伍 | 提交 ID | Host | Kernel | 原包 |
|---|---|---|---|---|---|
| 1 | m0_73862320 的队伍 | [1819180](extracted/Spspmm/rank1_submission_1819180/code/) | [L37](extracted/Spspmm/rank1_submission_1819180/code/op_host/spspmm.cpp#L37) | [L6964](extracted/Spspmm/rank1_submission_1819180/code/op_kernel/spspmm.cpp#L6964) | [ZIP](raw/Spspmm/rank1_submission_1819180.zip) |
| 2 | dididi 的队伍 | [1818496](extracted/Spspmm/rank2_submission_1818496/code/) | [L7](extracted/Spspmm/rank2_submission_1818496/code/op_host/spspmm.cpp#L7) | [L10215](extracted/Spspmm/rank2_submission_1818496/code/op_kernel/spspmm.cpp#L10215) | [ZIP](raw/Spspmm/rank2_submission_1818496.zip) |
| 3 | 星宿仙尊 | [1819072](extracted/Spspmm/rank3_submission_1819072/code/) | [L22](extracted/Spspmm/rank3_submission_1819072/code/op_host/spspmm.cpp#L22) | [L4706](extracted/Spspmm/rank3_submission_1819072/code/op_kernel/spspmm.cpp#L4706) | [ZIP](raw/Spspmm/rank3_submission_1819072.zip) |
