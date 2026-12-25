# 06 ComplexDiv · 广播方向与复数除法

[原题](../../problems/06_ComplexDiv.md) · [打印版](../../problems/06_ComplexDiv.pdf) · [逐提交证据](06_ComplexDiv.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

同类型输入按末维对齐广播，除数非零。复数实部为 (ac+bd)/D，虚部为 (bc−ad)/D，D=c²+d²。

## 三份实现怎么选

广播可以复用地址，除法却不能交换两端。把分母倒数共享给两个输出通道可省一次除法，但 D 的平方下溢与倒数上溢需要额外保护。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · 赏金猎人 | [按广播方向预载并保留运算顺序](06_ComplexDiv.md#rank-1) | [Kernel L277–289](../../extracted/ComplexDiv/rank1_submission_1816137/code/op_kernel/complex_div.cpp#L277-L289) |
| 第 2 名 · qunzhongjia 的队伍 | [按维度拆内核，共享分母倒数](06_ComplexDiv.md#rank-2) | [complex_div_common.h L458–476](../../extracted/ComplexDiv/rank2_submission_1818919/code/op_kernel/complex_div_common.h#L458-L476) |
| 第 3 名 · bububu 的队伍 | [窄行批量展开，分母异常时回退](06_ComplexDiv.md#rank-3) | [Kernel L7371–7384](../../extracted/ComplexDiv/rank3_submission_1816062/code/op_kernel/complex_div.cpp#L7371-L7384) |

### 第 1 名 · 按广播方向预载并保留运算顺序

键空间拆出 outer、行预载、一般广播和复数版本。连续复数走 RunContigC64，广播走其他入口。实数路径还区分预载行与普通行。

两条 vdiv 分支把零重复步长留给被广播的一侧，并交换操作数位置。

**复用条件**　当一行能长期驻留时复用小张量。要区分列广播与行广播，并检查标量在左侧时没有误算成除以标量。

[源码证据与行段表](06_ComplexDiv.md#rank-1)

### 第 2 名 · 按维度拆内核，共享分母倒数

外积广播区分 AB 与 BA，后面由 baseMode 派生具体键。一维、按行、按列或外积使用不同的头文件实现，按类型实例化。

并行形成 c²、ac、bc，用 vmla 补 d² 与 bd，另算 ad。先算 1/D，再乘实虚分子并合并交错输出。

**复用条件**　如果倒数能稳定表示，这一安排可缩短两路除法。对极小除数应同时比较直接相除、缩放复除和倒数乘法的误差。

[源码证据与行段表](06_ComplexDiv.md#rank-2)

### 第 3 名 · 窄行批量展开，分母异常时回退

按精度、线性或行列广播路线、核数选择 path。通用复数分为线性、行和列入口。窄行实现另见下段。

按完整、行、列除数选择安全检查，部分分支使用 1e−34。清理待写槽，若不安全就调用 RunC64TailRows。

**复用条件**　把廉价检查置于批量计算之前，保留精度路径。门槛针对这里的中间量，不能直接照搬到 FP16。

[源码证据与行段表](06_ComplexDiv.md#rank-3)

## 最小复核样例

用列向量 [2,4]ᵀ 除行向量 [1,2]，应得两行 [2,1]、[4,2]。交换分子分母重测。再测 (3+4i)/(2−i)=0.4+2.2i 及极小非零除数。

## 如何做对照实验

分别固定输出元素数，把除数切成标量、行、列和完整矩阵。比较读入字节、除法次数、片上展开量和精度回退频率。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
