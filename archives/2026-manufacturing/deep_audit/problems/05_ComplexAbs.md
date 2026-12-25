# 05 ComplexAbs · 源码证据

[设计对照](05_ComplexAbs_REVIEW.md) · [原题](../../problems/05_ComplexAbs.md) · [范围记录](../coverage/05_ComplexAbs.json) · [审读口径](../README.md)

三份提交共 24 个文件，1,936 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**原地平方与四槽预取**　rubye · [1793979](../../extracted/ComplexAbs/rank1_submission_1793979/code/) · [连续行段](../ledger/1793979.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L68–103](../../extracted/ComplexAbs/rank1_submission_1793979/code/op_host/complex_abs.cpp#L68-L103) | 分段决定活跃核数和分块信息，观察每核块数如何传给设备端。 |
| [Kernel L230–249](../../extracted/ComplexAbs/rank1_submission_1793979/code/op_kernel/complex_abs.cpp#L230-L249) | 从 packed 解析基本块数和多分一个块的核数，以 128 元素为起点单位，输入地址按双分量偏移。 |
| [Kernel L260–301](../../extracted/ComplexAbs/rank1_submission_1793979/code/op_kernel/complex_abs.cpp#L260-L301) | 稳态循环按四槽轮转，预取槽由当前槽加 3 再与 3 相与得到。计算原语在 62–66 行依次为 vmul、vcpadd、vsqrt。 |

**移植检查**　平方后原值不再使用时可覆盖输入缓冲。首轮填充和最后排空需要单独检查，尤其是不足四块的核。

## Rank 2

**先释放输入，再等待输出可写**　bububu 的队伍 · [1783913](../../extracted/ComplexAbs/rank2_submission_1783913/code/) · [连续行段](../ledger/1783913.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L12–38](../../extracted/ComplexAbs/rank2_submission_1783913/code/op_host/complex_abs.cpp#L12-L38) | 枚举块数，比较估计启动时间与工作时间之和。固定长度还有单独入口。 |
| [Kernel L526–550](../../extracted/ComplexAbs/rank2_submission_1783913/code/op_kernel/complex_abs.cpp#L526-L550) | 入口按路径分别调用定长实现与通用实现，比较两者时需使用同一长度。 |
| [Kernel L495–519](../../extracted/ComplexAbs/rank2_submission_1783913/code/op_kernel/complex_abs.cpp#L495-L519) | 平方写到 tmpUb 后即可预取第 t+2 块。相邻加法写入 midUb，直到开方前才等待旧输出搬完。 |

**移植检查**　输入的最后读与输出的第一次写是两个不同同步点。把等待提到循环顶部会压缩重叠窗口，改为原地计算时又必须重画依赖。

## Rank 3

**用不同槽数适配每核工作量**　GavinNull 的队伍 · [1757502](../../extracted/ComplexAbs/rank3_submission_1757502/code/) · [连续行段](../ledger/1757502.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L67–91](../../extracted/ComplexAbs/rank3_submission_1757502/code/op_host/complex_abs.cpp#L67-L91) | 每核 8192、15680、65536 三处分段，最大模式写 64 位长度与分量。 |
| [Kernel L281–311](../../extracted/ComplexAbs/rank3_submission_1757502/code/op_kernel/complex_abs.cpp#L281-L311) | 按 kernelMode 选择单块、专用片上布局或环形处理。 |
| [Kernel L160–209](../../extracted/ComplexAbs/rank3_submission_1757502/code/op_kernel/complex_abs.cpp#L160-L209) | ComputeDynamicRing4x3840 按四槽推进。对照 248–278 行的双槽 7680 实现，两者可容纳的总元素数相同。 |

**移植检查**　四槽缩小单次搬运，双槽减少调度轮数。按每元素输入加输出 12 字节计算，两者主要数据均占 184320 B，还要另核对临时区。
