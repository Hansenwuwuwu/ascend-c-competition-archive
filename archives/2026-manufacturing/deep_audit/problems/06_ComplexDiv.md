# 06 ComplexDiv · 源码证据

[设计对照](06_ComplexDiv_REVIEW.md) · [原题](../../problems/06_ComplexDiv.md) · [范围记录](../coverage/06_ComplexDiv.json) · [审读口径](../README.md)

三份提交共 30 个文件，22,250 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**按广播方向预载并保留运算顺序**　赏金猎人 · [1816137](../../extracted/ComplexDiv/rank1_submission_1816137/code/) · [连续行段](../ledger/1816137.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L16–36](../../extracted/ComplexDiv/rank1_submission_1816137/code/op_host/complex_div.cpp#L16-L36) | 键空间拆出 outer、行预载、一般广播和复数版本。 |
| [Kernel L6003–6052](../../extracted/ComplexDiv/rank1_submission_1816137/code/op_kernel/complex_div.cpp#L6003-L6052) | 连续复数走 RunContigC64，广播走其他入口。实数路径还区分预载行与普通行。 |
| [Kernel L277–289](../../extracted/ComplexDiv/rank1_submission_1816137/code/op_kernel/complex_div.cpp#L277-L289) | 两条 vdiv 分支把零重复步长留给被广播的一侧，并交换操作数位置。 |

**移植检查**　当一行能长期驻留时复用小张量。要区分列广播与行广播，并检查标量在左侧时没有误算成除以标量。

## Rank 2

**按维度拆内核，共享分母倒数**　qunzhongjia 的队伍 · [1818919](../../extracted/ComplexDiv/rank2_submission_1818919/code/) · [连续行段](../ledger/1818919.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L208–226](../../extracted/ComplexDiv/rank2_submission_1818919/code/op_host/complex_div.cpp#L208-L226) | 外积广播区分 AB 与 BA，后面由 baseMode 派生具体键。 |
| [Kernel L103–135](../../extracted/ComplexDiv/rank2_submission_1818919/code/op_kernel/complex_div.cpp#L103-L135) | 一维、按行、按列或外积使用不同的头文件实现，按类型实例化。 |
| [complex_div_common.h L458–476](../../extracted/ComplexDiv/rank2_submission_1818919/code/op_kernel/complex_div_common.h#L458-L476) | 并行形成 c²、ac、bc，用 vmla 补 d² 与 bd，另算 ad。先算 1/D，再乘实虚分子并合并交错输出。 |

**移植检查**　如果倒数能稳定表示，这一安排可缩短两路除法。对极小除数应同时比较直接相除、缩放复除和倒数乘法的误差。

## Rank 3

**窄行批量展开，分母异常时回退**　bububu 的队伍 · [1816062](../../extracted/ComplexDiv/rank3_submission_1816062/code/) · [连续行段](../ledger/1816062.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L477–500](../../extracted/ComplexDiv/rank3_submission_1816062/code/op_host/complex_div.cpp#L477-L500) | 按精度、线性或行列广播路线、核数选择 path。 |
| [Kernel L7504–7521](../../extracted/ComplexDiv/rank3_submission_1816062/code/op_kernel/complex_div.cpp#L7504-L7521) | 通用复数分为线性、行和列入口。窄行实现另见下段。 |
| [Kernel L7371–7384](../../extracted/ComplexDiv/rank3_submission_1816062/code/op_kernel/complex_div.cpp#L7371-L7384) | 按完整、行、列除数选择安全检查，部分分支使用 1e−34。清理待写槽，若不安全就调用 RunC64TailRows。 |

**移植检查**　把廉价检查置于批量计算之前，保留精度路径。门槛针对这里的中间量，不能直接照搬到 FP16。
