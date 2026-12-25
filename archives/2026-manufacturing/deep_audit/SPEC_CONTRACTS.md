# 题目规则与最小算例

[审读导航](README.md) · [独立算例代码](test_contracts.py) · [原始题面](../problems/README.md)

以下提炼最容易改变计算结果的规则。每题配一项独立 Python 检查，覆盖下列示例的核心情形，其他变体作为移植测试建议。算例仅验证规则和数学关系。

## 01 BallQuery

[原题](../problems/01_BallQuery.md) · [设计对照](problems/01_BallQuery_REVIEW.md) · [证据](problems/01_BallQuery.md)

在严格小于半径的条件下按原序截断。空行补零，非空不足 K 时用首命中索引补齐。FP16 坐标要先升至 FP32。

把一维坐标嵌入三维，查询原点，参考点依次为 1、0.9、0.1、0.2，半径 1、K=2 应得 [1,2]。改 K=4 应得 [1,2,3,1]。

## 02 FurthestPointSample

[原题](../problems/02_FurthestPointSample.md) · [设计对照](problems/02_FurthestPointSample_REVIEW.md) · [证据](problems/02_FurthestPointSample.md)

每批从 0 开始。点到已选集合的距离取最小，再取其中的最大值。相等选最小原索引，距离运算沿用输入精度。

一维点 0、1、−1、1 取三轮应为 [0,1,2]。四点完全重合应反复取 0。半精度再测接近平方下溢的坐标差。

## 03 GridCluster

[原题](../problems/03_GridCluster.md) · [设计对照](problems/03_GridCluster_REVIEW.md) · [证据](problems/03_GridCluster.md)

每轴对 (pos−start)/size 向零截断。第 0 维变化最快，后续步长乘以前面各轴格数，格数含末端的 1。

二维 start=(0,0)、end=(2,2)、size=(1,1)，点 (2,1) 得 5。再用 0.1 和 0.125 作为格宽，分别取格线相邻的两个可表示浮点数。

## 04 Radius

[原题](../problems/04_Radius.md) · [设计对照](problems/04_Radius_REVIEW.md) · [证据](problems/04_Radius.md)

半径边界计入，按输入顺序输出查询与参考点的索引对，空槽为 (−1,−1)。排除自身时用全局索引比较。

查询原点，参考点按 1、0.8、0、2 排列，r=1、K=2。未排除时取 0、1，若查询全局编号为 0 且排除自身则取 1、2。再让相邻批的指针起点不同。

## 05 ComplexAbs

[原题](../problems/05_ComplexAbs.md) · [设计对照](problems/05_ComplexAbs_REVIEW.md) · [证据](problems/05_ComplexAbs.md)

complex64 相邻实、虚分量平方后相加并开方，输出 float32。题面限制分量绝对值不超过 10。

输入 [0, 0.6+0.8i, −3+4i] 得 [0,1,5]。把最后一项摆在 31、32、33 和各自 tile 边界，检查尾部哨兵。

## 06 ComplexDiv

[原题](../problems/06_ComplexDiv.md) · [设计对照](problems/06_ComplexDiv_REVIEW.md) · [证据](problems/06_ComplexDiv.md)

同类型输入按末维对齐广播，除数非零。复数实部为 (ac+bd)/D，虚部为 (bc−ad)/D，D=c²+d²。

用列向量 [2,4]ᵀ 除行向量 [1,2]，应得两行 [2,1]、[4,2]。交换分子分母重测。再测 (3+4i)/(2−i)=0.4+2.2i 及极小非零除数。

## 07 ComplexExp

[原题](../problems/07_ComplexExp.md) · [设计对照](problems/07_ComplexExp_REVIEW.md) · [证据](problems/07_ComplexExp.md)

实数取指数，复数输出 exp(a)·(cos b + i sin b)。题面写有双精度和大幅角要求，但三份 Host 都只注册了 float16、float32、complex64。

实部取 0，虚部取 0、±π/2、π 以及 1 两侧相邻浮点数。另用高精度参考核查大角度，先确认入口是否接收对应 dtype。

## 08 FourierTransform2D

[原题](../problems/08_FourierTransform2D.md) · [设计对照](problems/08_FourierTransform2D_REVIEW.md) · [证据](problems/08_FourierTransform2D.md)

按批做二维复数变换。正变换指数为负，逆变换指数为正且除以 N×M。两轴长度为二的幂。

对非方形 4×8 的原点单位脉冲，正变换应全为 1。把脉冲移到 (1,2)，检查相位方向与轴顺序。常量输入检查直流分量和归一化。

## 09 FusedPropStep

[原题](../problems/09_FusedPropStep.md) · [设计对照](problems/09_FusedPropStep_REVIEW.md) · [证据](problems/09_FusedPropStep.md)

先 FFT2，再乘按批广播的 h，最后 IFFT2。norm 为假时逆变换本身不除以 N×M。实数和复数的表示不同。

用复数输入和 h 全 1 验证 norm 为真时恒等、为假时放大 N×M。用 h 全 1/(N×M) 复核未归一化分支。取奇数批并分别测试共享与逐批 h。

## 10 CylinderQuery

[原题](../problems/10_CylinderQuery.md) · [设计对照](problems/10_CylinderQuery_REVIEW.md) · [证据](problems/10_CylinderQuery.md)

使用 rot 的转置作用于坐标差。局部 x 轴满足严格高度区间，y、z 平面的平方半径同样严格。矩阵不保证正交。

查询在原点，旋转矩阵行依次为 [1,2,0]、[0,1,0]、[0,0,1]，点为 (1,0,0)。高度区间 (0,2)、半径 1.5，正确变换为 (1,2,0)，应排除。另测高度恰在端点。

## 11 GatherCoo

[原题](../problems/11_GatherCoo.md) · [设计对照](problems/11_GatherCoo_REVIEW.md) · [证据](problems/11_GatherCoo.md)

输出第 i 行等于 src[index[i]]。索引允许重复，结果须保持顺序和原始数据位。题面表列四种类型，正文另称五种。

源表三行分别填 11、22、33，索引 [2,0,2,1] 应得 [33,11,33,22]。再让每行字节数跨 32 B 对齐界，并加入全零行。

## 12 RandomWalk

[原题](../problems/12_RandomWalk.md) · [设计对照](problems/12_RandomWalk_REVIEW.md) · [证据](problems/12_RandomWalk.md)

均匀采样按 rand 乘出度取整。偏置采样区分返回、邻接与其他节点。题面明确 rowptr 可下降，非正出度时停留，逻辑上仍占用当步随机数。

rowptr=[0,2,1,2]，col=[1,2]，从 0 出发，首个 rand=0.25，后续任意，应停在 1。另测上一跳集合重复、CDF 分界两侧与 p=q=1。

## 13 SegmentMinCsr

[原题](../problems/13_SegmentMinCsr.md) · [设计对照](problems/13_SegmentMinCsr_REVIEW.md) · [证据](problems/13_SegmentMinCsr.md)

每列输出段内最小值和首个全局源行号。空段输出 0 和 E。连续空段、全空输入和密集并列都要保留。

src=[3,1,1,2]，indptr=[0,0,3,3,4]，值应为 [0,1,0,2]，索引为 [4,1,4,3]。再把两个并列项放在第 31、32 行。

## 14 SpmmSum

[原题](../problems/14_SpmmSum.md) · [设计对照](problems/14_SpmmSum_REVIEW.md) · [证据](problems/14_SpmmSum.md)

按 CSR 行内列升序，把边权乘以稠密矩阵的对应行后求和。空行应全零。浮点前缀差可能改变原顺序中的舍入。

边贡献 [2,−2,3] 配 rowptr=[0,2,2,3] 应得 [0,0,3]。再用 FP32 的 [1,2⁻²⁵] 分成两行，比较逐行累加与全局前缀差。

## 15 Spspmm

[原题](../problems/15_Spspmm.md) · [设计对照](problems/15_Spspmm_REVIEW.md) · [证据](problems/15_Spspmm.md)

A 列和 B 行匹配后按输出坐标聚合，行主序输出。相消到零的结构位置仍保留，缺位索引填 (−1,−1)，数值填 0。

A 的第 0 行在 k=0、1 上均为 1，B 的这两行在第 0 列分别为 1、−1。输出必须保留 (0,0,0)。再让 A 列集合与 B 行集合完全不交，检查全槽填充。
