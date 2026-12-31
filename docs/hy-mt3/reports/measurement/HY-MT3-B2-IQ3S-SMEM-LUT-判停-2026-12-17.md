# HY-MT3 B2（IQ3_S compact_expert 的 SMEM LUT）实测与判停 2026-12-17

- 任务：复核报告 §5 Phase 2 B2 —— 把 IQ3_S 的 512 词（2 KB）grid 表放进 SMEM，验收 `p.weighted` int64 逐字节相同；≥5% 继续，<2% 丢弃。
- 结论：**丢弃并已回退**。逐字节相同成立，但内核级收益只有 **0.2%**（49.48 vs 49.60 µs/call），远低于 2% 丢弃线。归因实验显示表的**指令成本**占 20%，SMEM 只能改善**局部性**、改善不了前者。

## 1. 前提先被证伪一半

`iq3s_grid` 在本仓库是 `GGML_TABLE_BEGIN` 展开的 `static const __device__ uint32_t[512]`（`ggml-common.h:488/509`），即**全局内存 + 只读缓存**，不是 `__constant__`。所以复核报告设想的「常量内存按 lane 分歧串行化」并不存在；SMEM 能争取的只有「2 KB 表被权重流从 L1 挤掉后反复回 L2」这一条。

## 2. 实现与逐字节

`ggml_bridge_compact.cuh` 的 `compact_expert_kernel` 块首把 `D::table()` 拷进 `__shared__ lut[kTableWords]`（仅当 `0 < kTableWords <= 512`，即 IQ3_S 2 KB；IQ2_S 的 8 KB 与 Q4_K 的无表不进入该分支），`__syncthreads()` 后所有 warp 读 SMEM。

- SASS 确认替换成功：IQ3_S 实例 `LDS 32`（= 4 个展开行切片 × 8 次查表），改动前是同样数量的 `LDG.E`；Q4_K 实例仍 `LDS 0`。
- 逐字节：`ninfer_linear_gguf_moe_compact_test` 的 IQ3_S down 全部 **0 of 24576 values differ**（对通用向量 MoE 内核 `memcmp`），且对**CPU 标量 oracle** 的 `p.weighted` int64 `memcmp` 通过；`gguf_moe_compact: OK`。IQ2_S gate/up 路径不受影响（0/73728）。

## 3. 内核级 A/B（`run/tools/probe_iq3_lut.cu`，HYV3 形状 2048×768、24 专家、12 token）

同一探针、同一形状，只切换表来源（`if constexpr` 门关掉即回到全局表），各 40 样本 × 20 次调用：

| 表来源 | 中位数 | min | max | 有效带宽 |
|---|---:|---:|---:|---:|
| SMEM | 49.48 / 49.51 µs | 49.26 | 51.95 | 328 GB/s |
| 全局（改动前） | 49.60 / 49.57 µs | 49.39 | 50.86 | 327 GB/s |

**Δ = −0.1 µs（−0.2%）**，两次重复一致。

## 4. 归因：为什么 SMEM 无效

同一探针再做一次上界实验——把 `grid[idx]` 换成常量（连带 8 个索引计算与 q0/q1/qh 读取一起被优化掉，数值因此错误，只用于计时）：

| 变体 | 中位数 | 相对 |
|---|---:|---:|
| 有表（全局） | 49.60 µs | — |
| **无表（上界）** | **39.3 / 40.0 µs** | **−20%** |

即整条「查表 + 索引算术」约占内核 20%（0.27 ms/step，约整步的 2%），而 SMEM 只拿回其中 0.1 µs。结论：这 10 µs 花在**每元素 8 次索引构造（移位/掩码/或）+ 8 个加载指令槽**上，不是花在「表在哪个存储层」。把表搬到 SMEM 不减少指令数，也就不可能兑现那 20%。

另一条旁证：探针里该内核只有 ~328 GB/s（整机 DRAM 约 900 GB/s 量级），且 24 专家 × 675 KB = 15.9 MB 完全能待在 L2 —— 内核既不是 DRAM 带宽受限也不是缓存缺失受限，缓存层优化没有可赢的空间。

## 5. 处置

- `src/ops/linear/gguf/ggml_bridge_compact.cuh` 与 `ggml_bridge_vec.cuh` 已 `git checkout --` 回退，`git status` 无残留。
- 重建后与封存臂 `H-b1` 做 revert-check：12.8655 → 12.8725 ms/round = **+0.007 ms（+0.05%），3/8**，不可区分（PE 时间戳使 exe 哈希每次链接不同，不能用作「同二进制」证据，改用时长对照）。
- 探针保留：`run/tools/probe_iq3_lut.cu` + `probe_iq3_lut.cmd`（`probe_iq3_global.exe`/`probe_iq3_notable.exe` 为对照臂产物），任何「量化表/查找」类假设可 2 分钟出内核级结论。

## 6. 若要真吃下那 20%（需要新的拍板，不属于 B2）

唯一路径是减少索引算术：把 8 个 9-bit 索引改成 PRMT 一次生成 8 个字节索引 + 每字节补第 9 位，再以字节偏移寻址表（预期省一半索引指令 ⇒ 内核 −10% ⇒ **~0.13 ms/step，约整步 1%**）。风险：IQ3_S 解码算式必须与 `gguf_expert_cpu` 逐位保持一致（`s.w[e]` 与 `sg` 的符号变换一个字节都不能错），且收益只有 B1 同级。判停依据已足够，未动工。