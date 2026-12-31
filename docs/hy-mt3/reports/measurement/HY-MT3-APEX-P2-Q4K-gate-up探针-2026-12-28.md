# HY-MT3 APEX P2 · Q4_K gate/up 专用核探针（2026-12-28）

本报告是 [APEX 性能提升计划](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md) §2.3 P2 的独立探针结果：在 RTX 5070 Ti 16 GB（`sm_120a`）上，对 Compact 的 9 个 Q4_K gate/up 层做小 T 专用核探针，与生产 generic `moe_vector_swiglu` 逐位比较并做 25 轮冷 L2 AB/BA 计时。**不修改产品源码**。

## 1. 结论

**No-Go（未达到预注册 Go 条件；维持 generic，不接入产品）**。

- **最佳 T=2 变体** `stream-R2-plain-min6`（R=2 行/warp、T=2、`__launch_bounds__(128,6)`、plain 加载不做跨 lane shuffle）：真实 p64 路由加权 Op 中位 **−2.32%**（10 个真实 p64 场景；9 个逐层 medoid 聚合为 −2.56%），p90<0 仅 **4/10**（逐层 4/9）；未达到“中位 <0 且 p90<0、≥3%”的 Go 门槛。p96 为 −3.97%（p90<0 7/11），p80 约 −1.9%，p56 约 −0.1%。
- **T=1（p8）全部变体比 generic 慢**，最好的 `stream-R1-coop-min6` 也慢 +2.43%（9 层加权）；本轮结构无法改善单 token Q4_K gate/up（与 P3 的 Q3_K 目标一致，但 Q4_K 单 token 仍需另找结构）。
- **低 active 边界退化**：`edge_p64_a2` +9.9%、`edge_p96_a2` +11.7%、`edge_p64_a7_skew` +0.6%、`edge_p8_a1_all` +57.8%；原因是 stream 变体每 expert 只发 96 个 block（generic 192 个），active 很小时无法填满 70 个 SM。真实 8 路 p64 的 active 为 28–43，不触发该边界，但该退化仍是明确的非目标形状反例。
- **机制归因**：① plain 加载（`qs[0]`/`qs[1]` 两次 16 B 读、无 shuffle）比 cooperative 加载（一次 16 B 读 + `__shfl_xor_sync`）在 p64/p96 快约 2.5–4%；② `MinBlocks=6/7`（79/70 regs，6 block/SM）明显优于 `MinBlocks=1`（106–113 regs，4 block/SM）；③ `Warps=8` 触发 112 B stack / 312 B spill store，p64 +35.6%、p96 +52.0%；④ 显式“权重只解码一次供 T=2 两个 pair 复用”的变体（v17/v18）反而比 plain 慢 1–2 个百分点，说明编译器已对同一 `b` 的加载做 CSE；⑤ R=2 最优（R=1 −1.4%，R=4 +1.5%）。
- 按计划 §3.6 决策表：Op 未达 ≥3% 且 p90 不同时为负 → No-Go，不触发 5×100 服务 ABAB；产品 `ggml_bridge_compact.cuh` 与 `ggml_bridge.cu` 均未改动。

## 2. 环境与对象

- 主机：Windows 11，RTX 5070 Ti 16 GB（cc 12.0，70 SM，48 MiB L2；测量前 GPU 空闲 0 MiB / 0%，运行中 SM 3037–3052 MHz、显存 14301 MHz、约 243 W）。
- 工具链：CUDA 13.3.33 `nvcc -std=c++20 -O3 -arch=sm_120a -Xptxas -v`，VS 2022 Build Tools `vcvars64`；无 CMake、不触发产品构建。
- 探针目录：`docs/hy-mt3/data/probe-20261228-q4k-up/`（gitignored）。
  - `probe_q4k_up.cu`：独立探针，包含 generic `moe_kernel<Q4_K,T,true,false>`、`compact_expert_kernel<Q4_K,true,R,T>` 副本、`compact_up_kernel`（Cooperative 开关）、`compact_up_stream_kernel<R,T,MinBlocks,Cooperative,Warps>`、`compact_up_reuse_kernel`（权重复用）与独立 CPU 标量 oracle。
  - `weights_q4k.bin`（452,984,896 B）：从源 GGUF 提取的 layer 1 与 layer 44 gate/up Q4_K bank（128 experts × 768 rows × 8×144 B）。
  - `q4k_scenarios.bin`（70,584 B）：44 个场景，含 9 个 Q4_K 层（1–4、43–47）的 p8/p64/p96 真实 medoid、`low_p64_a35`/`low_p64_a35_unsorted`、`low_p56/p80`、`bin_p96` 与 8 个边界场景。
- **限制（如实记录）**：只有 layer 1 与 44 两个真实 Q4_K bank；场景中 layer 1–4 复用 L01 权重、43–47 复用 L44 权重（路由数组是逐层真实的）。p96 汇总 `n=11` 中 `L44_p96_a42` 与 `L47_p96_a38` 各出现两次（真实代表列表与逐层列表重叠），逐层唯一集合为 11 个（9 层 + `bin_p96_a44` + `bin_p96_a40`）；p64 真实唯一集合为 10 个（`low_p64_a35` + 9 层 medoid）。
- 源 GGUF 元数据确认：Compact 47 个 MoE 层中 Q4_K gate/up 是 **9 层**（1–4、43–47），Q3_K gate/up 是 38 层（5–42）；此前文档中的“10 层”为计数错误，已同步更正。

## 3. 正确性

- **逐位验证**（`--verify --scenarios=all`）：44 场景 ×（T=1 9 个变体 + T=2 18 个变体）= **675/675 项 `diffs=0 OK`**，日志 `verify_all.log`。
- **独立 oracle**（`--oracle --verify --scenarios=all`）：44/44 场景与独立 CPU 标量 oracle（逐 slice 32-lane×2-slice 累加、16→1 butterfly、`portable_silu`、BF16 转换）**`diffs=0 OK`**，日志 `oracle_all.log`。
- 所有变体都保持与 generic 相同的 64 个 32-value slice 求和顺序与 BF16 输出字节；探针不修改产品头。

## 4. 寄存器与 occupancy（`-Xptxas -v`）

| 内核 | regs | local | blocks/SM | warps/SM | 备注 |
|---|---:|---:|---:|---:|---|
| generic T2 | 80 | 0 | 6 | 24 | 生产基线 |
| generic-coop T2 | 80 | 0 | 6 | 24 | +4.4~6.4% |
| compact base R2T2 | 107 | 0 | 4 | 16 | 现有模板（MinBlocks=1） |
| stream R2T2 plain min6 | 79 | 0 | 6 | 24 | **最佳 T=2** |
| stream R2T2 plain min7 | 70 | 0 | 7 | 28 | p96 最佳 |
| stream R2T2 plain min8 | 64 | 0 | 8 | 32 | 无 spill |
| stream R2T2 coop min6 | 80 | 0 | 6 | 24 | 约 0% |
| stream R2T2 coop min8 | 64 | 32 B | 8 | 32 | spill 40 B |
| stream R2T2 plain W8 (256 thr) | 40 | 112 B | 6 | 48 | spill 312 B → +36~52% |
| stream R1T2 plain min6 | 80 | 0 | 6 | 24 | −1.4% |
| stream R4T2 plain min6 | 77 | 0 | 6 | 24 | +1.5% |
| generic T1 | 56 | 0 | 9 | 36 | 生产基线 |
| compact base R4T1 | 106 | 0 | 4 | 16 | 现有模板 |
| stream R1T1 coop min6 | 80 | 0 | 6 | 24 | T=1 最佳，仍 +2.43% |
| stream R1T1 coop min8 | 64 | 0 | 8 | 32 | +3.6% |

## 5. 计时结果

方法：每变体 25 轮 AB/BA 交错（A=generic、B=变体），3 轮预热；每次测量前用 256 MiB 只读流刷 L2（计时窗外）；冷 L2。`Δ = B − A`（负值表示变体更快）。下表为真实逐层 medoid 场景的按 A 加权结果（`w`）与 p90 为负的场景数。

### 5.1 T=2（p64 / p96，9 个逐层 medoid）

| 变体 | p64 w | p64 p90<0 | p96 w | p96 p90<0 |
|---|---:|---:|---:|---:|
| generic-coop | +4.43% | 0/9 | +6.40% | 0/11 |
| compact-R2（现有） | +3.32% | 0/9 | +2.75% | 0/11 |
| compact-R2-coop | +3.28% | 0/9 | +3.80% | 0/11 |
| **stream-R2-plain-min6** | **−2.56%** | 4/9 | **−3.97%** | 7/11 |
| stream-R2-plain-min7 | −2.20% | 3/9 | **−4.18%** | 9/11 |
| stream-R2-plain-min8 | −1.77% | 1/9 | −3.90% | 4/11 |
| stream-R1-plain-min6 | −1.48% | 0/9 | −1.55% | 3/11 |
| stream-R4-plain-min6 | +1.51% | 0/9 | −0.95% | 2/11 |
| stream-R2-coop-min6 | +0.31% | 0/9 | +0.16% | 0/11 |
| stream-R2-coop-min1 | +6.68% | 0/9 | +8.09% | 0/11 |
| stream-R2-plain-W8 | +35.55% | 0/9 | +52.02% | 0/11 |
| reuse-R2-plain-min6 | −0.64% | 0/9 | −2.16% | 4/11 |
| reuse-R2-plain-min7 | −1.45% | 0/9 | −3.09% | 5/11 |

真实唯一 p64 场景（`low_p64_a35` + 9 层 medoid，n=10）：`stream-R2-plain-min6` 加权 **−2.32%**、中位 −2.19%、p90<0 4/10、wins 199/250；`stream-R2-plain-min7` −2.14%（p90<0 3/10）；`stream-R1-plain-min6` −1.37%。`low_p80_a39` 为 −1.87%（min6）/ −2.02%（min7）；`low_p56_a32` 为 −0.08% / −1.12%。

### 5.2 T=1（p8，9 个逐层 medoid）

全部变体慢于 generic：generic-coop +0.05%、compact-R4 +11.24%、compact-R4-coop +20.17%、stream-R4-min1 +21.68%、stream-R4-min6 +6.45%、stream-R2-min6 +5.27%、stream-R1-min6 **+2.43%**、stream-R1-min8 +3.59%、stream-R4-plain-min6 +6.21%。

### 5.3 边界场景（`stream-R2-plain-min6`）

| 场景 | pairs | active | A (µs) | B (µs) | Δ 中位 | Δ% | wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| edge_p64_a2 | 64 | 2 | 50.75 | 55.58 | +5.02 | +9.90% | 7/25 |
| edge_p96_a2 | 96 | 2 | 61.57 | 68.35 | +7.20 | +11.69% | 0/25 |
| edge_p64_a7_skew | 64 | 7 | 50.18 | 50.59 | +0.29 | +0.57% | 8/25 |
| edge_p16_a3_skew | 16 | 3 | 41.38 | 46.24 | +3.62 | +8.74% | 10/25 |
| edge_p8_a1_all | 8 | 1 | 17.38 | 27.58 | +10.05 | +57.83% | 2/25 |
| edge_p96_a44_tail | 96 | 44 | 107.55 | 107.42 | +0.32 | +0.30% | 12/25 |

`stream-R2-plain-min7` 的 a=2 退化更大（p64 +15.0%、p96 +14.6%）；两变体在 `edge_p96_a44_tail` 均为约 0%。

## 6. Go/No-Go 对照

| Go 条件 | 实测 | 判定 |
|---|---|---|
| 8 路真实路由（p64）9 层加权 Op 中位 <0 且 p90<0、≥3% | 最佳 −2.32%（10 场景）/ −2.56%（9 层），p90<0 4/10 | **未达** |
| 无 batch 8 以外退化 | T=1 全部 +2.4~21.7%；a=2 边界 +10~15%；a=1 +58% | **未达** |
| 接入后 5×100 服务 ABAB wall 中位 <0 且 ≥2σ | 未接入（前两条已 No-Go） | 不适用 |

**决定**：保持 generic `moe_vector_swiglu`；不修改 `ggml_bridge_compact.cuh` / `ggml_bridge.cu`；不重开现有 compact Q4_K gate/up 模板。反例与数据保留在 `docs/hy-mt3/data/probe-20261228-q4k-up/`（`verify_all.log`、`oracle_all.log`、`timing_all.log`）。

## 7. 复现命令

```powershell
cd <workspace>\ninfer-all
& docs\hy-mt3\data\probe-20261228-q4k-up\build.bat
& docs\hy-mt3\data\probe-20261228-q4k-up\probe_q4k_up.exe --verify --scenarios=all
& docs\hy-mt3\data\probe-20261228-q4k-up\probe_q4k_up.exe --oracle --verify --scenarios=all
& docs\hy-mt3\data\probe-20261228-q4k-up\probe_q4k_up.exe --timing --scenarios=all
```

注：本轮修复了探针 `warm_clock()` 的计数错误（原实现每轮重置事件起点，单次 burn kernel 永远达不到 500 ms，导致空转）；修复后单场景计时约 1 s、全量 44 场景约 11 s。该修复只影响探针自身。
