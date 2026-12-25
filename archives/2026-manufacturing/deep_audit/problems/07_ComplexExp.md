# 07 ComplexExp · 源码证据

[设计对照](07_ComplexExp_REVIEW.md) · [原题](../../problems/07_ComplexExp.md) · [范围记录](../coverage/07_ComplexExp.json) · [审读口径](../README.md)

三份提交共 25 个文件，7,226 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**分离幅值与相位的依赖链**　Piggy343288 的队伍 · [1817214](../../extracted/ComplexExp/rank1_submission_1817214/code/) · [连续行段](../ledger/1817214.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L229–237](../../extracted/ComplexExp/rank1_submission_1817214/code/op_host/complex_exp.cpp#L229-L237) | 注册表给出三种类型。另见 19–29 行，单元素配置有独立键。 |
| [Kernel L2495–2539](../../extracted/ComplexExp/rank1_submission_1817214/code/op_kernel/complex_exp.cpp#L2495-L2539) | 按单元素类型和较大张量的路径分发，保留 fallback。 |
| [Kernel L1932–1998](../../extracted/ComplexExp/rank1_submission_1817214/code/op_kernel/complex_exp.cpp#L1932-L1998) | 一边计算实部 vexp，一边形成象限参数。移位得到符号信息，在小余角上推进正弦、余弦计算。 |

**移植检查**　不相互依赖的向量可以交错排布。要确认两条链汇合前的屏障以及象限交换和符号修正。

## Rank 2

**先判相位范围，再选多项式**　大梦仙尊 · [1817709](../../extracted/ComplexExp/rank2_submission_1817709/code/) · [连续行段](../ledger/1817709.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L281–289](../../extracted/ComplexExp/rank2_submission_1817709/code/op_host/complex_exp.cpp#L281-L289) | 输入输出注册均列出半精度、单精度与复单精度。 |
| [Kernel L2215–2231](../../extracted/ComplexExp/rank2_submission_1817709/code/op_kernel/complex_exp.cpp#L2215-L2231) | 连续复数处理将 fastOk 作为状态传入数学内核。 |
| [Kernel L2051–2091](../../extracted/ComplexExp/rank2_submission_1817709/code/op_kernel/complex_exp.cpp#L2051-L2091) | 对 b² 做分组最大值归约，最大值≤1 时直接用小区间系数。失败则把 fastOk 置假，改走乘 2/π 后取整的路径。 |

**移植检查**　同一状态生命周期内，一次超界会改变后续块的路线。输入分布有序时要测顺序效应，检查尾部无效值是否参加最大值。

## Rank 3

**角度常数拆分与符号位重构**　锄大地之圆头耗子再出征 · [1794590](../../extracted/ComplexExp/rank3_submission_1794590/code/) · [连续行段](../ledger/1794590.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L235–243](../../extracted/ComplexExp/rank3_submission_1794590/code/op_host/complex_exp.cpp#L235-L243) | 注册类型与另两份相同。设备实数、复数分开处理。 |
| [Kernel L818–847](../../extracted/ComplexExp/rank3_submission_1794590/code/op_kernel/complex_exp.cpp#L818-L847) | 入口按编译参数与类型走不同分支，实数流式不需要相位处理。 |
| [Kernel L657–686](../../extracted/ComplexExp/rank3_submission_1794590/code/op_kernel/complex_exp.cpp#L657-L686) | 将象限整数转回浮点，左移取低位信息。先后减去 k 乘两段 π/2 常数，再用余角平方和带符号幅值继续计算。 |

**移植检查**　拆常数可减轻相消，不能补回 k 已丢失的低位。大角度还要确认整数转换范围与更高精度路径。

## 接口差异

实数取指数，复数输出 exp(a)·(cos b + i sin b)。题面写有双精度和大幅角要求，但三份 Host 都只注册了 float16、float32、complex64。 归档题面和提交注册类型不完全一致。这里只记录快照差异，赛时模板与实际参与评测的类型需要另行核对。

[Host L229–237](../../extracted/ComplexExp/rank1_submission_1817214/code/op_host/complex_exp.cpp#L229-L237) · [Host L281–289](../../extracted/ComplexExp/rank2_submission_1817709/code/op_host/complex_exp.cpp#L281-L289) · [Host L235–243](../../extracted/ComplexExp/rank3_submission_1794590/code/op_host/complex_exp.cpp#L235-L243)
