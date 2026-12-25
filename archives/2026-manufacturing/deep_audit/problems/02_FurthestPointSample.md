# 02 FurthestPointSample · 源码证据

[设计对照](02_FurthestPointSample_REVIEW.md) · [原题](../../problems/02_FurthestPointSample.md) · [范围记录](../coverage/02_FurthestPointSample.json) · [审读口径](../README.md)

三份提交共 25 个文件，23,606 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**小范围快速判定与精确重算**　尼古喵喵 · [1816271](../../extracted/FurthestPointSample/rank1_submission_1816271/code/) · [连续行段](../ledger/1816271.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L375–397](../../extracted/FurthestPointSample/rank1_submission_1816271/code/op_host/furthest_point_sample.cpp#L375-L397) | 优先按精度、批次、点数和采样数选择 fastMode，命中后走零 tiling 提交。 |
| [Kernel L5941–5968](../../extracted/FurthestPointSample/rank1_submission_1816271/code/op_kernel/furthest_point_sample.cpp#L5941-L5968) | 设备端按 MODE 实例化分支，部分实现由独立头文件接入，快速路径与通用路径共用入口。 |
| [Kernel L6071–6086](../../extracted/FurthestPointSample/rank1_submission_1816271/code/op_kernel/furthest_point_sample.cpp#L6071-L6086) | 对坐标取绝对值并做最大值归约，按位比较 0x19800000。超过门限后调用 RunExactK16FromRawCold，再写回 16 个索引。 |

**移植检查**　只有可由输入范围证明归约结果一致时才使用快速判定。阈值涉及浮点下溢、舍入和硬件非正规数处理，换芯片或精度需重推。

## Rank 2

**流式更新与小候选集切换**　m0_74028872 的队伍 · [1816459](../../extracted/FurthestPointSample/rank2_submission_1816459/code/) · [连续行段](../ledger/1816459.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L12–79](../../extracted/FurthestPointSample/rank2_submission_1816459/code/op_host/furthest_point_sample.cpp#L12-L79) | 按点数、类型与采样规模划分 REGIME，设置分工。 |
| [Kernel L2853–2875](../../extracted/FurthestPointSample/rank2_submission_1816459/code/op_kernel/furthest_point_sample.cpp#L2853-L2875) | 同一 N 下有 stream 和 prune 两类模板，半精度与单精度都保留各自版本。 |
| [Kernel L1500–1543](../../extracted/FurthestPointSample/rank2_submission_1816459/code/op_kernel/furthest_point_sample.cpp#L1500-L1543) | 用当前最大值乘系数得到初始切点，最多探测六次，按候选数调整上下界，目标把候选压到至多 64 个再收集。 |

**移植检查**　把筛选成本限制为固定轮数。需要核对候选不足或超限时如何恢复全局选择，特别是多个点同时落在阈值上。

## Rank 3

**缓存候选距离矩阵，轮换最小值缓冲**　amu_dong 的队伍 · [1817642](../../extracted/FurthestPointSample/rank3_submission_1817642/code/) · [连续行段](../ledger/1817642.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L15–70](../../extracted/FurthestPointSample/rank3_submission_1817642/code/op_host/furthest_point_sample.cpp#L15-L70) | Host 决定批次分工和模板选择，固定规模减少设备侧动态尺寸处理。 |
| [Kernel L7815–7855](../../extracted/FurthestPointSample/rank3_submission_1817642/code/op_kernel/furthest_point_sample.cpp#L7815-L7855) | 512、1024、2048 等规模按采样轮数和精度调用专门入口，短序列另行处理。 |
| [Kernel L524–545](../../extracted/FurthestPointSample/rank3_submission_1817642/code/op_kernel/furthest_point_sample.cpp#L524-L545) | 按当前胜者选取矩阵行，vmin 在 A、B 两块之间轮换，vcmax 只取下标。等待向量结果期间写出上一索引，再由 indices 映射回原点。 |

**移植检查**　用片上空间换逐轮坐标差计算。候选矩阵按候选数平方增长，压缩后需保持原始并列顺序。
