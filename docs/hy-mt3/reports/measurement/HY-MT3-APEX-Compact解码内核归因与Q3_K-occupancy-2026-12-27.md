# HY-MT3 APEX-I-Compact 解码内核归因与 Q3_K 占用率（2026-12-27）

本报告是 [APEX 性能提升计划](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md) 的实测补充，用 nsys 节点级追踪、ncu 计数器和独立探针重新核对计划的前提。结论以本页数据为准，与计划冲突处已注明。

- 目标卡：RTX 5070 Ti 16 GB（70 SM，48 MiB L2，896 GB/s 峰值），CUDA 13.3，sm_120a。
- 模型：`models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`（14,047,939,584 B）。
- 服务端：基线 exe `build-hyv3-ab/apps/Release/ninfer-serve-base-870cb2df.exe`（SHA-256 `870cb2df029b928276a7e7c175a49eb555e0ed7600d8c30048b4b79a29238de3`，即计划 §5.3 的基线）；带 Q3_K 改动的 exe `ninfer-serve-q3k-5823d26f.exe`（SHA-256 `5823d26f15afa01caaa24a197f16338627c2b2f7fa2decf0e703f96702761145`）；回退 dense vec 候选后的最终 exe `ninfer-serve.exe`（SHA-256 `c53067d722447df002abc76eeeb538ddcf65cc3442cc564908429d1f9fd002ee`，与 `5823d26f` 同源，1 对复核 Δwall +0.20%）。
- 负载：`workload_20261210.jsonl`，24 请求，8 路，temperature 0，`max-tokens 1024`，`configs/hyv3-apex-compact.ini`（20,480 INT8 池），24/24 `stop`。
- 证据目录：`docs/hy-mt3/data/profile-20261227-compact8/`（nsys 报告、sqlite、汇总脚本）、`docs/hy-mt3/data/probe-20261227-q3k/`（Q3_K 探针、build.log、ncu 输出）。

## 1. 服务端内核归因（真实 8 路负载）

`nsys profile --trace=cuda --cuda-graph-trace=node` 包住服务端跑完整 24 请求回放：wall 29.7 s、聚合 558 tok/s、服务端 659.7 tok/s、TTFT p95 3.57 s（nsys 开销使其略低于 28.56 s / 581.5 tok/s 的无插桩基线）。总内核时间 28,546 ms，占 wall 的 96%。

| 家族 | 时间 | 占比 | 说明 |
|---|---:|---:|---|
| decode MoE gate/up Q3_K | 6,444 ms | 22.6% | 38 层，`compact_expert_kernel<Q3_K,true,2,2>`，95,798 次，均 67.3 µs |
| decode MoE down Q3_K | 3,395 ms | 11.9% | 38 层，`compact_expert_down_3w_kernel<Q3_K>`，103,208 次，均 32.9 µs |
| dense vec 投影 | 5,601 ms | 19.6% | attention q/k/v/o（Q4_K）≈2.85 s；shared expert + output head + layer-0 dense（Q6_K）≈2.75 s |
| attention（含 reduce/prepare/kv append） | 4,425 ms | 15.5% | `d128_attention<true,16,1,true>` 2.04 s（7-token 形状）+ 0.50 s（8-token）+ 0.15 s（4w decode）等 |
| prefill（MMQ 与 prefill 辅助） | 4,080 ms | 14.3% | `moe_mul_mat_q` 2.90 s、`mul_mat_q` 0.81 s、其余 0.37 s |
| decode MoE gate/up Q4_K | 1,569 ms | 5.5% | 9 层（2026-12-28 元数据更正），`compact_expert_kernel<Q4_K,true,2,2>`，22,689 次，均 69.1 µs |
| router | 1,219 ms | 4.3% | `logits_tile_kernel<4>` 597 ms + `fused_route_sort_kernel` 616 ms |
| decode MoE down Q4_K | 841 ms | 2.9% | 9 层（2026-12-28 元数据更正），24,444 次，均 34.4 µs |
| 其余小核 | 1,782 ms | 6.2% | quantize_vector 590、rmsnorm 321、kv append 276、prepare_qk 255、residual 153、sampling 21 |
| decode MoE gate/up T=1 | 174 ms | 0.6% | `compact_expert_kernel<Q3_K,true,4,1>` 141 ms + Q4_K 34 ms |

单个 7-token 解码层（实测，逐层重复）：attention 侧约 55 µs（q/k/v `jobs_kernel<Q4_K,7>` 11.3、prepare_qk 1.9、kv append 2.0、`d128_attention` 22.8、reduce 2.0、o_proj 12.9、rmsnorm 1.2）、router 7.4 µs、shared expert 15 µs（gate 4.0 + up 5.8 + down 5.1 + quantize）、routed experts 约 100 µs（gate/up 62.5 Q4_K 或 66 Q3_K、down 33–35、quantize/residual 2）。47 层约 8.5 ms，加 layer 0 与 output head 约 9.5 ms/步，与 24 s 解码时间一致。

## 2. 与计划不一致或计划未覆盖的发现

### 2.1 基线 exe 与 HEAD 源码不一致（Q4_K gate/up）

计划 §1.4/§1.5 与产品文档都写「Q4_K gate/up 保持 generic、compact 不接管」，但基线 exe（SHA `870cb2df…`）的 `ggml_bridge.obj` 与可执行文件里都实例化了 `compact_expert_kernel<Q4_K,true,2,2>`，nsys 追踪显示它实际运行 22,689 次（1.57 s，占 5.5%）。当前 HEAD 的 `ggml_bridge_compact.cuh` 已无该 dispatch。也就是说：**基线测量跑的是「Q3_K + Q4_K gate/up 都走 compact」的二进制，而从 HEAD 重编会把 Q4_K gate/up 切回 generic。**

对收益归属的影响：见 §3.3，compact 与 generic 在 Q4_K gate/up 上基本持平（4 个场景 −3%…+7%），所以切换不会显著改变结果，但重编后必须按新 exe 重新做 A/B，不能把两处改动都记到 Q3_K 名下。

### 2.2 解码批宽为何长期只有 7（计划 P1 的真实机制）

按每 38 次 Q3_K gate/up 调用重组解码步：共 2,521 步，批宽分布 8→400 步、7→1,640 步、5→169、3→97、2→117、6→77、4→20、1（T=1 形状）若干。时间线上开头约 300 步为 8 路，之后长期 7 路；而请求事件显示并发一直是 8。

根因在 `hyv3_core.cpp` 的 `boundary()`：新请求只有 `program->reserve(lane, frontier)` 成功才会进入 lane。`frontier = prompt + 输出预算`（约 1,400–2,900 token，22–46 页/条），20,480 池只有 320 页；8 条活动请求占满后，新请求在第 8 个槽位上预约失败，只能留在 `pending`，期间它不 `is_decode_ready()`，`build_round_membership` 便只组 7 行。逐请求日志里 `ttft` 4.96 s / 3.51 s 而 `prefill` 仅 0.23 s，差的 4.7 s 就是预约等待。这与计划 P1 的观察（22,528 把 TTFT p95 从 3.45 s 降到 1.37 s）一致，但机制是**页容量导致的准入等待**，不是调度器 bug，也说明单靠降低 `--max-context` 不会改善（该负载的 frontier 由 prompt+1024 决定，远小于 10,240）。

### 2.3 Q3_K 是延迟受限，不是带宽打满

ncu（场景 p56_a35，即 7 token、56 pairs、35 个活跃专家；dram 读取与理论值一致）：

| 指标 | gate/up `compact_expert_kernel<Q3_K,true,2,2>` | down `compact_expert_down_3w_kernel<Q3_K>` |
|---|---:|---:|
| 时长 | 90.4 µs | 43.8 µs |
| dram__bytes_read | 47,365,120 B（=35×1,353 KB） | 23,846,912 B（=35×681 KB） |
| DRAM 吞吐 | 58.7% | 59.5% |
| L1TEX / SM 吞吐 | 55.9% | 53.0% |
| 指令发射 | 43.6% | 40.5% |
| 活跃 warp | 31.2%（16/48） | 50.5%（27/48） |
| 寄存器 / blocks/SM | 127 / 4 | 72 / 9 |
| long_scoreboard 停顿 | 51.7% | 56.9% |

对照：`compact_expert_kernel<Q4_K,true,2,2>` 只用 72 寄存器（7 blocks/SM、28 warps），探针里达到 727–769 GB/s（81–86% 峰值）；`IQ2_S` 版本 64 寄存器（8 blocks/SM）。Q3_K 的 127 寄存器把占用率压到 4 blocks/SM，长记分牌停顿吃掉一半时间，这就是它只有 59–69% 峰值的原因，也是计划 §1.4 所说「瓶颈不是格式本身」的具体形式。

### 2.4 计划 P1 命令与启动脚本的两处错误

- 计划 §2.1 的 P1 命令写 `--source workload_20261210.jsonl --count 100`，但该源文件只有 36 行，`bench_throughput.py` 在 `len(samples) < count` 时直接报错退出；实际只能 `--count <= 36`（本次用 24，与基线表一致）。100 条的那份是 `real_cand3_minbs5_workload.jsonl`（110 行），两者不是同一负载。
- `docs/hy-mt3/reference/launch/start-ninfer-apex-i-compact.ps1` 的 P0 半成品把参数写成 `--max-context 10240 --kv-capacity 22528`，而注释、打印行和 `configs/hyv3-apex-compact.ini` 都写 20,480。`--max-context 10240` 会把单请求上下文砍半，已按计划 P0 的验收值改为 20480，并把上下文/并发/池容量提为变量，打印与参数同源（`-DryRun` 输出 `concurrency 8, context 20480, KV 22528 INT8 tokens`）。同一错误在 `start-ninfer-apex-i-mini.ps1` 表现为 `--kv-capacity 32768` 与配置 31232 不一致，已同样修正。

## 3. Q3_K 探针（独立 nvcc，25 轮冷 L2，逐位校验）

探针：`docs/hy-mt3/data/probe-20261227-q3k/probe_q3k.cu`，直接 `#include` 生产头文件实例化基线核，变体为本地实现；每个场景先跑基线再跑变体，按 BF16/fixed 输出逐字节 `memcmp`，全部 **0 diffs**。场景：`p56_a35`、`p56_a40`、`p64_a38`、`p64_a45`（7/8 token 的 pairs 与活跃专家数），以及 `p8_a6`、`p8_a8`（单 token）。计时前 256 MiB 只读冲刷 L2。

### 3.1 gate/up 变体

| 变体 | 寄存器 | blocks/SM | p56_a35 | p56_a40 | p64_a38 | p64_a45 |
|---|---:|---:|---:|---:|---:|---:|
| v0 生产核 | 127 | 4 | 81.4 | 89.5–97.7 | 88.3–90.1 | 96.4–102.6 |
| v2 流式解码 + `__launch_bounds__(128,6)` | 80 | 6 | 72.2–77.6 | 78.2–79.4 | 78.0–79.0 | 86.0–87.6 |
| **v12 生产解码 + `__launch_bounds__(128,6)`** | **80** | **6** | **72.6–76.6** | **79.9–83.0** | **81.0–86.2** | **88.0–88.9** |
| v13 批量加载 + 流式点积 + min6 | 80 | 6 | 75.9 | 83.9 | 84.1 | 90.1 |
| v11 生产解码 + min5 | 96 | 5 | 76.6 | 86.1 | 82.3 | 92.1 |
| v16 生产解码 + min7 | 72 | 7 | — | — | — | — |
| v3 流式 + min8 | 64 | 8（40 B 栈、88 B spill） | 74.5 | 79.9 | 80.9 | 91.5 |
| v7/v8 R=1（每 warp 2 行） | 80/64 | 6/8 | 88.5/86.6 | 95.9/92.3 | 98.3/95.8 | 106.6/103.7 |
| v9 generic `moe_kernel<Q3_K,2,true>` | — | — | 97.0 | 103.8 | 105.4 | 113.5 |

单位 µs，取多次 25 轮运行的 p10–中位区间；全部 0 diffs。结论：**收益来自把占用率从 4 提到 6 blocks/SM（127→80 寄存器，0 spill），流式改写不是必需的**；min7 与流式-单次解码（v4/v5）都更慢（前者 DVFS/调度抖动，后者寄存器膨胀到 238 或调度变差）。R=1 与 min8（有 spill）均退化。

### 3.2 down 变体

`compact_expert_down_3w_kernel<Q3_K>` 基线 72 寄存器（9 blocks/SM），流式版 128 寄存器、min12 版 56 寄存器：三个场景下均不优于基线（p64_a38：47.3 / 54.5 / 51.4 µs），generic `moe_kernel<Q3_K,2,false>` 明显更慢（77–87 µs）。**down 保持现状。**

### 3.3 Q4_K 对照与计划 P2

同探针、同路由下 `compact_expert_kernel<Q4_K,true,2,2>` 与 generic `moe_kernel<Q4_K,2,true>` 的中位数：p56_a35 85.7 vs 84.9、p56_a40 103.6 vs 96.1、p64_a38 90.8 vs 93.7、p64_a45 114.1 vs 106.7 µs。差异在 ±7% 内、方向不一致，与计划 §2.3 的「generic 快 0.7–9%」量级相符但更小。Q4_K 核已在 81–86% 峰值、72 寄存器，**计划 P2 的专用核空间很小**；保持 generic（与 HEAD 一致）即可。

### 3.4 单 token（计划 P3）

pairs=8：基线 `compact_expert_kernel<Q3_K,true,2,2>` 27.6/30.1 µs、generic `moe_kernel<Q3_K,1,true>` 27.5/26.7 µs、生产 T=1 形状 `<Q3_K,true,4,1>` 31.6/38.6 µs（与计划 §1.4 的 31.4 vs 27.2 一致）。加 `__launch_bounds__(128,6)` 后 R=2,T=2 为 21.6/28.3 µs（p10 20.6/23.9），R=4,T=1 为 28.1/26.0 µs。即：**单 token 也有正向信号，但 p8_a8 与 generic 基本持平，尚不足以改 dispatch**，留作 P3 候选（需要在真实 1 路回放上做 5 对配对）。

## 4. 已落产品与实测结果

### 4.1 代码改动

`src/ops/linear/gguf/ggml_bridge_compact.cuh`：`compact_expert_kernel` 增加 `MinBlocks = 1` 模板参数并用于 `__launch_bounds__(128, MinBlocks)`；launcher 对 Q3_K gate/up 多 token 路径取 `kMinBlocks = 6`（其余类型/形状不变）。重编 `ninfer-serve`（SHA-256 `5823d26f15afa01caaa24a197f16338627c2b2f7fa2decf0e703f96702761145`）后逐位校验：

- `ninfer_tests ninfer_linear_gguf_compact_kq_test`：Q3_K/Q4_K gate/up 与 Q3_K/IQ2_S down，chunk 1–2、单/均匀/偏斜路由，全部 0 值差异；
- `ninfer_tests ninfer_linear_gguf_moe_compact_test`、`ninfer_linear_gguf_vector_rows_test`：全部 0 值差异；
- `NINFER_HYV3_ARTIFACT=…Compact.ninfer ninfer_hyv3_real_artifact_test`：全部 PASS。

### 4.2 服务端 A/B（24 真实请求，8 路，temperature 0，5 对交错）

| 对照 | Δwall 中位 | σ | Δdecode 中位 | 聚合 tok/s | TTFT p95 | e2e p95 |
|---|---:|---:|---:|---:|---:|---:|
| 新核 vs 基线 exe（均 20,480 池） | **−1.92%**（5/5） | 0.31% | −2.29% | 573.0 → 584.2 | 3.41 → 3.35 s | 12.93 → 12.68 s |
| 22,528 池 vs 20,480（同新 exe） | **−1.09%**（5/5） | 0.41% | −1.29% | 584.4 → 592.2 | 3.32 → 1.39 s | 12.66 → 11.42 s |
| 合并（新 exe+22,528 vs 基线+20,480） | **−3.24%**（5/5） | 0.24% | −3.69% | 572.4 → 591.1 | 3.43 → 1.39 s | 12.95 → 11.42 s |

每对两臂均 24/24 `stop`、零失败；合并对照的 completion token 总量差 +0.05%（阈值 1%）。证据：`docs/hy-mt3/data/verify-20261227-q3k/{kernel,pool,combined}-abab/summary.{json,md}` 与 `agg.py`。

两点必须与收益一并读：

- 第一行的 −1.92% 是**净效应**：新 exe 同时把 Q4_K gate/up 从 compact 切回 generic（§2.1）。探针里两种 Q4_K 形式在 ±7% 内且方向不一致，所以该部分应小于 ±0.5%，但未单独测。
- 22,528 池在 16 GB 卡上加载后只剩 161 MiB（20,480 为 259 MiB，24,576 为 61 MiB）。该池已写入 `configs/hyv3-apex-compact.ini` 与 Compact 启动脚本；`--max-context` 保持 20,480。

### 4.3 未采纳与未验证

- **不采纳**：Q4_K gate/up 专用核（P2，探针与 generic 持平、已在 81–86% 峰值）；down 核流式改写（三变体全不优于基线）；R=1、min8（有 spill）、Once 变体（寄存器膨胀到 238）；单 token 改 dispatch（P3，信号正向但 p8_a8 与 generic 持平，需 1 路真实回放配对）。
- **未验证**：探针用合成 Q3_K 块与 Zipf 路由，非真实权重；只测了 RTX 5070 Ti（sm_120a）；`--kv-capacity 22528` 的剩余 161 MiB 在更长 prompt 或不同模型上的行为未压测；翻译质量未做对照（改动逐位一致，理论上不变）。
- **未做**：attention（15.5%，4,425 ms）与 Q3_K down（11.9%）的下一轮探针；dense vec 投影已探过并回退（见 §5），后续应先做关键路径（串行链）分析再选目标，不再仅凭 nsys 占比。

## 5. dense vec 投影探针（已试、无端到端收益，已回退）

归因表里 dense vec 投影 5,601 ms（19.6%）是第二大项，其中三个核的实测有效带宽只有 110–270 GB/s（o_proj Q4_K 2048×2048：12.9 µs、2.36 MB、183 GB/s；shared down Q6_K 2048×768：11.0 µs、117 GB/s；layer-0 dense Q6_K：110 GB/s）。探针 `docs/hy-mt3/data/probe-20261227-vec/` 实例化生产 `vec::kernel`（基线，完全相同的 codegen）与新增的 `kernel_min<..., MinBlocks>`（同函数体、只加 `__launch_bounds__(128, MinBlocks)`），真实形状 + 合法 Q4_K/Q6_K 块（d=0.5、dmin=0.25），256 MiB L2 冲刷、25 轮、逐字节比对。

关键发现一（孤立探针，后被图内实测推翻）：基线 `vec::kernel` 在 Q4_K T=7 上被编译器选为 **96 寄存器 + 8 B 局部内存溢出**；`min4`（128 寄存器、4 blocks/SM）在孤立探针里快很多（T=7：o_proj 34.0→13.2 µs、qkv 24.0→14.9、s_up 16.0→10.4、l0_down 42.2→24.8；T=8：o_proj 30.8→13.0、l0_down 30.8→24.7），全部 0 diffs。探针必须在 GPU 时钟预热后测：空闲 RTX 5070 Ti 停在 195 MHz，同一核预热前 24 µs、冷却后 52 µs（已加 `clock_spin`）。

关键发现二（推翻上一条的推论）：把它接到产品 `launch_k`（dense Q4_K/Q6_K、T=7/8 取 `min4`）并重编后：

- 逐位：`ninfer_linear_gguf_compact_kq_test`、`_moe_compact_test`、`_vector_rows_test` 与真实 artifact 测试全过；
- 服务 A/B（5 对，对 Q3_K 那一轮的 exe）：Δwall 中位 **+0.11%**（σ 0.31%，5 对 −0.32…+0.49%）、Δdecode +0.11%，**无可测收益**；
- nsys 复核（`docs/hy-mt3/data/profile-20261227-vec/`）：两次捕获的批宽分布不同（22,528 池下 T=8 为主，20480 池下 T=7 为主），不能直接比总量；按同形参逐实例比，图内 Q4_K T=8 dense 仅 10.5→9.9 µs（−5.7%）、Q6_K T=8 dense 7.5→7.5 µs（0%），未改动的 jobs_kernel 12.6→12.8 µs。也就是说图内的 o_proj 本来就只有 10.5–12.9 µs（不是探针里的 30–34 µs），PDL 预取与相邻核重叠已把延迟盖住。

结论：已回退该改动（`ggml_bridge_vec.cuh` 恢复原状，重建得到 `c53067d7…`，符号表里无 `kernel_min`，三个逐位测试与真实 artifact 重跑全过），并把结论写入产品文档与 handoff。教训：**nsys 里内核时间占比不等于墙钟可回收量**；投影核彼此以及与 attention/MoE 通过 PDL 重叠，只有路由专家链与 attention 这种串行关键路径上的改动（如 Q3_K gate/up）才换来墙钟。另外：22,528 池把主形状从 T=7 变成 T=8（T=8 实例 0 → 246k），所以跨池对比不能按同名内核直接比。

## 6. 复现

```powershell
# 1. 服务端归因（nsys 节点级）
bash docs/hy-mt3/data/profile-20261227-compact8/run_profile.sh
#   生成 report.nsys-rep，再用 nsys stats --report cuda_gpu_kern_sum 汇总

# 2. Q3_K 探针（独立 nvcc，不碰 CMake）
cmd /c docs\hy-mt3\data\probe-20261227-q3k\build.bat
./docs/hy-mt3/data/probe-20261227-q3k/probe_q3k.exe --op=all --scenarios=all --verify --timing --rounds=25 --warmup=3

# 3. ncu 归因（gate/up 与 down 各一次启动）
"C:/Program Files/NVIDIA Corporation/Nsight Compute 2025.1.1/ncu.bat" --target-processes all ^
  -k "regex:compact_expert" --launch-count 2 --metrics dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,launch__registers_per_thread ^
  ./docs/hy-mt3/data/probe-20261227-q3k/probe_q3k.exe --op=ncu --scenarios=real

# 4. 服务端 A/B（两臂 exe 必须同目录才能找到 DLL）
bash docs/hy-mt3/data/build-20261227-q3k/run_abab.sh kernel    # 新核 vs 基线，5 对
bash docs/hy-mt3/data/build-20261227-q3k/run_abab.sh pool      # 22,528 vs 20,480，5 对
bash docs/hy-mt3/data/build-20261227-q3k/run_abab.sh combined  # 两者合并，5 对
<repo>/.venv-hyv3/Scripts/python.exe docs/hy-mt3/data/verify-20261227-q3k/agg.py

# 5. dense vec 探针与服务 A/B（反例，已回退）
cmd /c docs\hy-mt3\data\probe-20261227-vec\build.bat
./docs/hy-mt3/data/probe-20261227-vec/probe_vec.exe --rounds=25 --warmup=3 > docs/hy-mt3/data/probe-20261227-vec/run_warm.txt
bash docs/hy-mt3/data/probe-20261227-vec/run_abab.sh 5
bash docs/hy-mt3/data/probe-20261227-vec/run_profile_vec.sh   # nsys 复核
```
