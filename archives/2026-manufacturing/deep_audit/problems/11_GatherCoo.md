# 11 GatherCoo · 源码证据

[设计对照](11_GatherCoo_REVIEW.md) · [原题](../../problems/11_GatherCoo.md) · [范围记录](../coverage/11_GatherCoo.json) · [审读口径](../README.md)

三份提交共 36 个文件，14,752 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**把索引排序成本摊到多次读取上**　Helton 的队伍 · [1812948](../../extracted/GatherCoo/rank1_submission_1812948/code/) · [连续行段](../ledger/1812948.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L358–373](../../extracted/GatherCoo/rank1_submission_1812948/code/op_host/gather_coo.cpp#L358-L373) | 128 B 行、源表不超过 512 KiB、输出至少 1 MiB 时再检查任务划分和字段容量，选 mode 31。 |
| [Kernel L2957–2965](../../extracted/GatherCoo/rank1_submission_1812948/code/op_kernel/gather_coo.cpp#L2957-L2965) | 31 进入 DirectSortRing，30 另走 Native128Ring。仅有相邻模板不能说明它们使用相同策略。 |
| [regime_med128_v4.h L295–321](../../extracted/GatherCoo/rank1_submission_1812948/code/op_kernel/regime_med128_v4.h#L295-L321) | SortProps512 对键和负载排序，抽出行号再分成偶奇对。376–387 行按排序结果搬运，用 vgatherb 组织输出。 |

**移植检查**　优先在索引有局部性、行较宽时比较收益。恢复原位置的映射必须保留重复项，不能把排序等同于去重。

## Rank 2

**按行宽选择局部表与多次扫描**　GavinNull 的队伍 · [1818395](../../extracted/GatherCoo/rank2_submission_1818395/code/) · [连续行段](../ledger/1818395.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L423–436](../../extracted/GatherCoo/rank2_submission_1818395/code/op_host/gather_coo.cpp#L423-L436) | 一种路径将行数、每核行数、行块宽和 tileRows 打包到 8 字节。其他路径组合本地表、整段索引、成对读取等标志。 |
| [Kernel L1662–1685](../../extracted/GatherCoo/rank2_submission_1818395/code/op_kernel/gather_coo.cpp#L1662-L1685) | 按标志分派到预计算字节偏移、打包行、本地表及不对齐路径。后者可进一步切到多遍窄行实现。 |
| [Kernel L1444–1464](../../extracted/GatherCoo/rank2_submission_1818395/code/op_kernel/gather_coo.cpp#L1444-L1464) | W 为 4、8、16 时以 32 位列数分摊表容量。2 字节与更窄读取使用不同缓冲偏移，索引按 32 字节补齐。 |

**移植检查**　局部表要和索引、掩码、输出同时装入 UB。遍数上升时重复扫描索引的成本可能超过随机搬运收益。

## Rank 3

**源表切片与零哨兵合并**　dududu121 的队伍 · [1802603](../../extracted/GatherCoo/rank3_submission_1802603/code/) · [连续行段](../ledger/1802603.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L217–225](../../extracted/GatherCoo/rank3_submission_1802603/code/op_host/gather_coo.cpp#L217-L225) | 源表不能常驻且行未对齐、行宽≤16 B、E≥65536 时，再按表大小与索引复用比决定是否切源表。 |
| [Kernel L3538–3548](../../extracted/GatherCoo/rank3_submission_1802603/code/op_kernel/gather_coo.cpp#L3538-L3548) | 源表分片进入 RunSrcTiledEntry，另有不同字节宽度的通用入口。 |
| [Kernel L1382–1405](../../extracted/GatherCoo/rank3_submission_1802603/code/op_kernel/gather_coo.cpp#L1382-L1405) | 把全局字节偏移平移到当前片并钳到哨兵。4 字节分支首片直接 gather，后续结果按位或到输出中。 |

**移植检查**　每个输出元素必须恰有一片提供有效数据，其他片读到全零位模式。检查最后不足一片时的前后哨兵和跨片偏移。

## 接口差异

输出第 i 行等于 src[index[i]]。索引允许重复，结果须保持顺序和原始数据位。题面表列四种类型，正文另称五种。 归档题面和提交注册类型不完全一致。这里只记录快照差异，赛时模板与实际参与评测的类型需要另行核对。

[Host L753–767](../../extracted/GatherCoo/rank1_submission_1812948/code/op_host/gather_coo.cpp#L753-L767) · [Host L521–533](../../extracted/GatherCoo/rank2_submission_1818395/code/op_host/gather_coo.cpp#L521-L533) · [Host L283–295](../../extracted/GatherCoo/rank3_submission_1802603/code/op_host/gather_coo.cpp#L283-L295)
