# HY-MT3 HEAD 基线、Roofline 账本与 P1/P2 闭环报告

- 日期：2026-12-19
- 分支 / 提交：`hymt3` @ `7acdf7c1a`（代码等同 `59e7ede53`：`6817827ae` + A0 `a13850c10` + B1 `7caa3faff` + A1 `53e16db79` + test `59e7ede53`）
- 依据：`docs/hy-mt3/reports/review/HY-MT3-硬件极限优化阶段审阅与建议-2026-12-18.md`（P0 → P1 → P2）
- 原始数据目录（已 gitignore）：`docs/hy-mt3/data/baseline-20261219/`

## 1. 结论摘要

本轮按审阅建议完整闭环了 **P0（HEAD 权威基线、新鲜 `nsys` 与完整 `ncu` roofline 账本）→ P1（同分片 prefill A/B、真实负载分布与并发矩阵）→ P2（3 项低风险正确性守卫、回归测试与 12 路性能复核）**：

- **P0 基线与归因**：HEAD 12 路固定 `R10` 为 **`12.8865 ms/round`（A/A ±0.18%）**、prefill `1.1535–1.1563 s`（±0.12%）；24 条 `20261210` 回放为 `611.8 / 598.3 tok/s`（`wall 27.06 / 27.61 s`）。更正封存臂映射后，**B1**（Q/K 融合）贡献 **`-3.82% / -3.91%` prefill 与 `-1.93%` 12 路 decode**，**A0** 贡献 **`-0.59% / -0.60%` prefill**，**A1** 在 prefill 上中性、在 decode 上位于 A/A 噪声内。
- **P0 两大新瓶颈与 1 处 regime 翻转**：
  1. **WDDM 步间 GPU 空转气泡**：12 路 P50 **`609.2 µs/步`（`~4.5%`）**、1 路 P50 **`298.1 µs/步`（`~4.3%`）**（含 `cudaGraphLaunch` `322.9 µs` 与 `cudaStreamSynchronize` 后 CPU 工作 `~273 µs`）。
  2. **Prefill 头号核 `moe_mul_mat_q<IQ2_S>`（占 prefill `53.8%`）**：`b=(32,8,1)`、`reg=254`（`1 CTA/SM`, `16.6%` warp），仅 **`13.8% DRAM` / `31.4% SM`**，`long_scoreboard=247%`（`Q4_K` 的 5 倍）+ `math_pipe_throttle=90.4%`，耗时比 `Q4_K` 慢 **`3.4` 倍**。
  3. **`compact_expert` 跨并发翻转**：1 路下偏 **DRAM 受限（`57–62%` 峰值）**；9–12 路下 L2 命中升至 `64–67%`，翻转为 **SM/L1/解码指令受限（`SM=55–66.5%`, `L1=63.5–74.6%`, `DRAM=10.5–15.3%`）**。
- **P1 真实负载矩阵**：`20261207` / `real_cand3` 总长均值仅 `~1,300 tok`（`0` 条超 `2048`），**prefill 占总墙钟 `25.7%–26.9%`** 且吞吐较 `20261210` 降 **`14.2%`**；`real_cand3` 多样化 12 路 decode 慢至 **`13.806 ms/round`**（比同提示 `R10` 慢 `+1.0 ms`）；D128 宽图发射的 **`93.8%` CTA 为空早退**。
- **P2 正确性守卫与验证**：3 项源码改动已落地并编译通过；`ninfer_hyv3_executor_test`（含新增 `tokens=16/17` 路由→`expert_middle_activation` 逐字节测试）、`ninfer_linear_gguf_moe_compact_test`、`ninfer_linear_swiglu_pair_rowsplit_test` 及 3 项真模型门（`weight_oracle` / `real_artifact` / `engine_real`）全部 **`PASS`**。
- **不利项与验证缺口（如实披露）**：`task-371` 中 `ncu.exe` 超时被 `taskkill` 后将 GPU SM 锁在了 `2287 MHz`（无管理员权限无法执行 `nvidia-smi -rgc`）；P2 后 12 路 `R10` 在同锁频 `2287 MHz` 下与封存 `H-b1` 同条件对比（P2 `1.438 s / 15.90–16.01 ms` vs `H-b1` `1.442 s / 15.98–16.22 ms`）确认**零回退**，满血 boost（`3000 MHz`）下复核待用户提权复位时钟后执行。

## 2. 环境、产物身份与 A/A 噪声基线（P0）

### 2.1 硬件、工具链与产物身份

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti（70 SM，`sm_120a`，16,303 MiB，驱动 `621.47`，功耗墙 `279.00 W`） |
| 负载实测时钟 | SM `2977–3022 MHz`，显存 `14301 MHz`（理论 GDDR7 峰值 **`915.3 GB/s`**） |
| 驱动 / 调度模式 | `driver WDDM, hardware-accelerated GPU scheduling unset` |
| 工具链 | CUDA `v13.3`（`nvcc 13.3.33`, VS2022 BuildTools Release），`nsys 2026.1.3`，`ncu.exe 2025.1.1`（GB203） |
| 模型工件 | `models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`（13,088,435,200 B），SHA-256 `9A01A0A6406D8FAE5E7A51BDB80D439CD0C153A79CC29F437555332CD1546423` |
| HEAD 二进制 | `build-hyv3-ab\apps\Release\ninfer-serve.exe`（2026-12-18 02:27:22），SHA-256 `08C75AC1EF72F31C9165505C4BC7BB42565C1676FC14A88B83B92A0119CED247`（横幅显示 `6817827ae-dirty` 系构建未重 configure 版本头） |
| 封存臂 `A-head6817827ae` | SHA-256 `E6C7136B8216E0BC2F822A6D215DDE1CCA4911D21E93FE510012BC27062AD807`（基线 `6817827ae`，含 wide K/V decode 与 router tile-4） |
| 封存臂 `B-a0` | SHA-256 `1647FB3EB50C1AA0309709FFD763E22F6B6697BED239135897A9D925F32EE82C`（**A0** `a13850c10`：路由专家 fused SwiGLU+quant） |
| 封存臂 `H-b1` | SHA-256 `9C1B45BC28F179A53B2541E4E4993EF13263D8BDD48B2A3FABBCDE7F3C021B6D`（**A0+B1** `7caa3faff`：`prepare_qk_kernel` Q/K RMSNorm+RoPE 融合） |
| 当前 HEAD 改动 | `A0 + B1 + A1`（`53e16db79`：shared gate/up 打包单次发射） |

> 注：本报告同时更正此前压缩记忆中的一处标签对调：`B-a0` 对应 **A0**（`a13850c10`），`H-b1` 对应 **A0+B1**（`7caa3faff`），`HEAD` 对应 **A0+B1+A1**（`53e16db79`）。

### 2.2 无剖面 A/A 噪声基线（HEAD，12 路，INT8 KV，pool=31232，chunk=2048，temp=0）

| 运行 | `wall_s` | `out tok/s` | `n_decode` | `avg_busy` | `ms/round` | `prefill_s` | `prefill tok/s` | `peak_kv_tok` | VRAM MiB | 功耗均/峰 W | 最高温 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `replay-aa1`（24/24 `stop`） | 27.0631 | 611.79 | 1735 | 9.529 | 13.0590 | 4.3675 | 7899.04 | 24463 | 14995 | 239.9/269.2 | 62°C |
| `replay-aa2`（24/24 `stop`） | 27.6134 | 598.33 | 1825 | 9.040 | 12.7238 | 4.3711 | 7892.44 | 24341 | 14991 | 242.0/276.4 | 66°C |

- `replay-aa1` 中 `decode_s + prefill_s = 27.0248 s` vs `wall_s = 27.0631 s`，整批 24 条仅约 `38 ms` 在引擎计时器外；两次回放的 `ms/round` 与 `out tok/s` 差异主要来自 `n_decode`（1735 vs 1825）与 `avg_busy`（9.529 vs 9.040）的真实结束次序波动。
- **固定批 12 路 `R10` (`limit=400`, 5 rounds)**：`ms_per_round` = `12.8829, 12.9109, 12.8695, 12.8865, 12.9162`，中位数 **`12.8865 ms/round`**，A/A 波动 **`±0.023 ms`（`±0.18%`）**；`prefill_seconds` = `1.1535–1.1563 s`（`8012–8031 tok/s`，**`±0.12%`**）。

## 3. 新鲜 Nsight Systems 时间预算与调度气泡（P0）

### 3.1 12 路与 1 路整步时间预算（`nsys 2026.1.3`）

- **12 路 `workload_20261210`（`nsys-head-12lane`，24/24 `stop`，1,461 完整图步 + 全部 21 个 prefill chunk）**：
  - 采集限制披露：收尾时 `taskkill /F` 截断了尾部约 `~328` 个 decode 步；全量 SQLite 统计共 `1,771,862` 个图内核（估计 `1,497.58` 图步）与 `45,231` 个 eager 核。
  - `graph_kern` 整步 P50：**`13.711 ms`**（旧 `A-head6817827ae`：`13.797 ms`）；图内节点数 P50：**`1,196`**（旧 `1,340`，**`-144` 节点 / `-10.7%`**）；图内空隙 `intra_gap` P50：**`0.249 ms`**（旧 `0.273 ms`；均值 `0.323 ms`，`0.273 µs/gap`）。
  - `cudaLaunchKernel_v7000` CPU 提交次数从旧基线 `70,375`（`1,476 ms` CPU）降至 `61,142`（`1,029 ms` CPU）。
- **1 路 `R10`（`nsys-head-1lane`，139 完整图步）**：
  - `graph_kern` P50：**`6.687 ms`**（均值 `6.653 ms`）；`intra_gap` P50：**`0.228 ms`**（均值 `0.474 ms`，`1,098.5` 节点/步）。

### 3.2 重大发现：WDDM 步间 GPU 空转气泡

- **12 路**：在上一轮 `sampling_group_finalize_sample_kernel` 结束至下一轮 `embed_gather_dense_kernel` 开始之间，存在 **P50 = `609.2 µs` / 均值 = `663.4 µs`** 的 GPU 完全空转气泡（占 12 路整步 **`~4.5%`**）。
  - 单步时间线拆解：`cudaStreamSynchronize` 返回后约 **`273 µs`** 纯 CPU 处理 → **`141 µs`** `EventSync/MemcpyAsync` → **`cudaGraphLaunch_v10000` `320–323 µs`**（1,455 步均值 **`322.9 µs`**，合计 `469.9 ms`）→ **`60 µs`** 采样核提交。`lm_head` 已位于 `gid=71` 图内。
- **1 路**：同一区间步间气泡 **P50 = `298.1 µs` / 均值 = `356.2 µs`**（占 1 路整步 **`~4.3%`**）。
- **证据边界**：`nsys` 本身会引入轻微 CPU API 追踪开销，后续若针对 WDDM 步间气泡立项（如降低 `cudaStreamSynchronize` 后 CPU 工作或评估 HAGS），须先用无剖面墙钟或轻量 CUDA Event 复核真实气泡占比。

### 3.3 Top 核时间占比（avg per graph step / prefill eager total）

| 场景 / 分类 | 核 | ms/step（或 total ms） | 占比 | 关键观察 |
|---|---|---:|---:|---|
| 12 路 decode graph | `compact_expert`（IQ2_S + IQ3_S + Q4_K） | `3.114 + 1.440 + 1.208 = 5.762 ms` | **44.0%** | 94 次/步（47 层 × 2） |
| 12 路 decode graph | `d128_attention<1,16,1>` | `1.907 ms`（39.72 µs/层） | **14.6%** | 48 次/步，含空 split 早退 |
| 12 路 decode graph | `mul_mat_q<14,16> + fixup` | `1.222 ms`（`12.77 + 1.83 µs`/次） | **9.3%** | 83.7 次/步 |
| 12 路 decode graph | `bf16_general_gemv_together` (A1) | `0.690 ms`（16.85 µs/次） | **5.3%** | shared gate/up |
| 12 路 decode graph | `lm_head` | `0.568 ms` | **4.3%** | 已在图内 |
| 12 路 decode graph | `bf16_general_gemv` (shared down) | `0.446 ms` | **3.4%** | — |
| 12 路 decode graph | `logits_kernel` | `0.393 ms`（8.37 µs/次） | **3.0%** | 1 token/CTA |
| 12 路 decode graph | `vec::jobs` / `rmsnorm` / `prepare_qk`(B1) / `moe_sort` | `0.332 / 0.321 / 0.200 / 0.189 ms` | 7.9% | — |
| 1 路 decode graph | **`d128_attention<1,16,1>`** | **`1.395 ms`**（29.06 µs/层） | **21.0%** | **反超 `compact_expert`（1.255 ms）成第 1 核** |
| 1 路 decode graph | `compact_expert` / `vec::kernel` / `lm_head` / `bf16_gemv_together` | `1.255 / 0.963 / 0.551 / 0.396 ms` | 47.6% | — |
| 12 路 prefill eager（总 `4,648 ms`，旧 `4,879 ms` **-4.7%**） | `moe_mul_mat_q`（IQ2_S 987 次 + IQ3_S 504 + Q4_K 483） | **`2,502 ms`**（均值 `1,267 µs`/次） | **53.8%** | **Prefill 绝对头号瓶颈** |
| 12 路 prefill eager | `mul_mat_q`（主要为 Q6_K `<14,128>` `667 ms`） | **`~718 ms`**（309–352 µs/次） | **15.4%** | 次大瓶颈 |
| 12 路 prefill eager | `logits_tile_kernel<4>` / `d128_attention` / `nvjet+cutlass` / `weighted_rows` / `glu_matrix`(A0) | `244 / ~150+ / 120 / 87 / 42.4 ms` | ~13.8% | — |

## 4. Nsight Compute Roofline 与资源受限账本（P0）

采集说明：直接调用 `C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.1\target\windows-desktop-win7-x64\ncu.exe`（规避 `ncu.bat` 解析 `|`）。`GB203` stall 指标后缀为 `smsp__average_warps_issue_stalled_*_per_issue_active`。由于 `ncu` 每次重放会刷新 L2 且默认将 SM 锁在 base 时钟（本机 `2287 MHz`，而无剖面 / `nsys` 为 boost `2977–3022 MHz`），绝对耗时高于热缓存 `nsys`；`DRAM% / SM% / TC% / L2 hit / stall` 比例仍有效，评估真实热缓存带宽时并列标注 `nsys` duration 估算值（分母 `915.3 GB/s`）。

### 4.1 Prefill 核心算子（1 路 `R10`，真实模型）

| 算子 | grid / block | reg / smem / occ | ncu 时长 | DRAM (L2 hit) | ncu DRAM% | SM% / TC% / warp% | 主导 stall | 受限类型 |
|---|---|---|---:|---:|---:|---:|---|---|
| **`moe_mul_mat_q<22 (IQ2_S), 64, 0, 30>`** | `(12,225,1)` / `(32,8,1)` | **`254`** / 0 / `r1/s1` | **`1,380–1,384 µs`** | 174.3 MB (72.2–72.7%) | **13.8%** (`126 GB/s`) | `31.4–31.8%` / `28.8–29.2%` / **`16.6%`** | `long_scoreboard=247%`, `selected=100%`, `math_pipe_throttle=90.4%` | **极低占有率 + 长延迟停顿 + 解码指令受限** |
| **`moe_mul_mat_q<12 (Q4_K), 64, 16, 30>`** | `(16,225,1)` / `(32,8,1)` | **`248`** / 0 / `r1/s1` | **`404–409 µs`** | 157.8 MB (76.0–76.5%) | **42.2–42.7%** (`386–390 GB/s`) | `45.3%` / `24.8%` / **`16.6%`** | `selected=100%`, `not_selected=51%`, `long_scoreboard=49%` | 均衡偏带宽/延迟（比 IQ2_S 快 **3.4 倍**） |
| **`mul_mat_q<14 (Q6_K), 128>`** | `(70,1,1)` / `(32,8,1)` | **`255`** / 0 / `r1/s1` | `198–208 µs` | 9.3–12.3 MB (**89.8–91.2%**) | `5.1–6.5%` | **`44.8–47.3%`** / **`44.8–47.3%`** / `16.6%` | **`math_pipe_throttle=112–113%`**, `wait=86–88%` | **Tensor Core / math-pipe 受限** |
| `mul_mat_q_stream_k_fixup<14, 128>` | `(70,4,1)` / `(32,4,1)` | `118` / 512B / `r4/s10` | `24.7 µs` | 8.45 MB (17.2%) | `37.4%` (`341 GB/s`) | `5.8%` / `0%` / `31.9%` | `long_scoreboard=4734%` | 访存延迟受限 |
| `logits_tile_kernel<4>` | `(128,193,1)` / `(128,1,1)` | `40` / 2048B | `135.8 µs` | 4.89 MB (**L2 93.6%, hit 98.8%**) | `3.94%` | **`87.6%`** / — / **`96.2%`** | `long_scoreboard`, `lg_throttle`, `mio_throttle` | **SM/L2 算力饱和（已接近极限）** |

> **关键纠正与发现**：`moe_mul_mat_q<IQ2_S>` 实际发射块为 **`b=(32, 8, 1)`（8 warp/CTA，非此前速记的 32 线程）**，`reg=254` 将每 SM 限制为 **`1 CTA`（`16.6%` 活跃 warp）**。与 `Q4_K` 相比，两者 TC%（29% vs 25%）和 DRAM 字节（174 vs 158 MB）接近，但 **`IQ2_S` 的 `long_scoreboard` 高出 5 倍（247% vs 49%）且额外存在 `math_pipe_throttle=90.4%`，导致耗时高出 3.4 倍（1382 µs vs 407 µs）**。后续若优化 prefill，应首先排查 `moe_mul_mat_q<IQ2_S>` 内造成 `long_scoreboard=247%` 的访存/查表路径与寄存器压力。

### 4.2 12 路多样化请求 Decode 核心算子（`ncu-12lane-steady` & `ncu-followup`）

| 算子 | grid / block | reg / smem / occ | ncu 时长 | DRAM (L2 hit) | ncu DRAM%（热态估算） | SM% / TC% / warp% | 主导 stall | 受限类型 |
|---|---|---|---:|---:|---:|---:|---|---|
| **`compact_expert<IQ2_S>`**（9 tok） | `(96,72,1)` / `(128,1,1)` | `64` / 0 / `r8/s32` | `58.1–61.8 µs` | 8.12 MB (66.1–66.9%) | `14.4–15.3%` | **`55.0–55.9%`** / `0%` / `56.3%` | `long_scoreboard=353%`, `wait=200%`, `not_selected=146%` | **SM/L1(`74.6%`)/解码指令受限** |
| **`compact_expert<IQ3_S>`**（9 tok） | `(128,72,1)` / `(128,1,1)` | `56` / 0 / `r9/s32` | `58.7 µs` | 5.65 MB (64.1%) | `10.5%` | **`66.5%`** / `0%` / `65.0%` | `not_selected=269%`, `wait=226%`, `long_scoreboard=220%` | **SM/L1(`63.5%`)/解码指令受限** |
| `compact_expert<IQ2_S>`（5 tok 爬坡） | `(96,40,1)` / `(128,1,1)` | `64` / 0 / `r8/s32` | `40.0–40.6 µs` | 8.12 MB (48.2–49.2%) | `21.9–22.2%` | `49.7–50.6%` / `0%` / `55.5%` | `long_scoreboard=486%`, `wait=199%` | 过渡态（已显 SM/L1 压力） |
| `compact_expert<Q4_K>`（5 tok 爬坡） | `(128,40,1)` / `(128,1,1)` | `48` / 0 / `r10/s32` | `32.3 µs` | 7.23 MB (46.3%) | `24.6%` | `56.0%` / `0%` / `71.7%` | `long_scoreboard=622%`, `not_selected=249%` | SM/指令受限 |
| **`d128_attention<1,16,1>`**（9 路） | `(1,320,9)` / `(32,1,1)` | `146` / `8448B` / `r12/s10` | `19.8–19.9 µs` | 0.12 MB (42.3–42.6%) | **`0.64%`** | **`2.8–2.9%`** / `0.11%` / `4.6%` | `wait=254%`, `long_scoreboard=223%`, `short_scoreboard=122%` | **极低利用率 / 波次与延迟受限** |
| `d128_reduce`（12 路） | `(1,32,12)` / `(32,1,1)` | `43` / 0 / `r40/s32` | `6.1–6.2 µs` | 1.16 MB (6.2%) | `20.7–21.1%` | `2.8–2.9%` / `0%` / `10.0%` | `long_scoreboard=2077–2116%` | 访存延迟受限 |
| **`mul_mat_q<14 (Q6_K), 16>`** | `(70,1,1)` / `(32,8,1)` | `214` / 0 / `r1/s1` | `18.0 µs` | 7.00 MB (23.3%) | `42.8%` (**`548 GB/s / 59.9%`** @nsys `12.77µs`) | `30.0%` / `10.4%` / `16.6%` | `long_scoreboard=286%`, `selected=100%` | 带宽偏延迟受限（1 CTA/SM） |
| `bf16_general_gemv_together<7>` | `(192,1,1)` / `(256,1,1)` | `122` / 0 / `r2/s16` | `19.8–19.9 µs` | 6.35 MB (27.8%) | `35.1%` (`320 GB/s`) | `22.7–23.1%` / `0%` / `29.5–30.0%` | `long_scoreboard=878%`, `wait=108%` | 访存延迟受限（仅 2 CTA/SM） |
| `bf16_general_gemv<7>` | `(256,1,1)` / `(256,1,1)` | `122` / 0 / `r2/s16` | `13.2–13.6 µs` | 3.19 MB (28.0–28.3%) | `25.7–26.6%` (`241 GB/s`) | `25.8–26.5%` / `0%` / `29.8%` | `long_scoreboard=700–744%` | 访存延迟受限 |
| `logits_kernel`（8 路） | `(128,8,1)` / `(128,1,1)` | `18` / `512B` / `r21/s21` | `14.5–14.7 µs` | 1.09 MB (**89.7%**) | `8.1–8.2%` | `13.7–13.9%` / `0%` / `62–64%` | **`long_scoreboard=4345–4597%`** | 重复读权重 + L2 延迟受限 |

### 4.3 1 路 Decode 核心算子对照（`ncu-1lane`）

- `d128_attention<1,16,1>` `(1,320,1)/32`：`19.4–19.7 µs`，`DRAM 0.04 MB (0.23%, L2 hit 82.8%)`，`SM=0.34%`，`warp=5.1%`（1 路下 `16/320` CTA 活跃）。
- `compact_expert<IQ2_S>` `(96,8,1)/128`：`22.3–22.4 µs`（热态 `nsys 14.93 µs` → **`569 GB/s / 62.2%`**），`DRAM 8.50 MB (41.7% ncu)`，`SM=28.2%`。
- `compact_expert<IQ3_S>` `(128,8,1)/128`：`18.5 µs`（热态 `nsys 11.71 µs` → **`518 GB/s / 56.6%`**），`DRAM 6.06 MB (35.9% ncu)`，`SM=35.4%`。
- `bf16_gemv` `(256,1,1)/256`：`7.4–7.7 µs`（热态 `nsys 5.26 µs` → **`601 GB/s / 65.6%`**），`DRAM 3.16 MB (44.7–47.1% ncu)`，`SM=11.4%`。
- `prepare_qk_kernel` `(1,1,1)/128`：`9.8–9.9 µs`，`DRAM 0.03 MB (0.37%)`，`SM=0.09%`；`moe_sort_kernel` `(1,1,1)/1024`：`7.0–7.1 µs`，`DRAM 0.06–0.08 MB (1.0–1.3%)`，`SM=0.27%`，stall `barrier`。
- **最核心的 Regime 翻转**：在 1 路下 `compact_expert` 偏 **DRAM 带宽受限（57–62% 峰值）**；到了 9–12 路下，权重在 L2/L1 被多 token 复用（L2 命中从 `13–20%` 升至 **`64–67%`**），`compact_expert` 剧烈翻转为 **SM/L1/解码指令受限（`SM=55–66.5%`, `L1=63.5–74.6%`, `DRAM=10.5–15.3%`）**！这意味着 1 路和 12 路下对专家核的优化杠杆完全不同。

## 5. 同条件全量 Prefill A/B 与 A0/B1/A1 归因（P1）

同分片（`chunk=2048`）、同输入、同参数（INT8 KV，无剖面，`temp=0`）下对比四臂封存二进制：

| 臂 | 对应改动 | `R05` 1 路 prefill (`1691` tok, 5 次) | 相对上一臂 | `R10` 12 路 prefill (`9264` tok, 3 轮) | 相对上一臂 | `R10` 12 路 decode `ms/round` |
|---|---|---:|---:|---:|---:|---:|
| `A-head6817827ae` | 基线（含 router tile-4） | `0.2225–0.2231 s`（均 **`0.2229 s`**，`7,588 tok/s`） | — | `1.2077–1.2096 s`（`7,659–7,671 tok/s`） | — | `12.974–13.107`（中位 `13.022`） |
| `B-a0` | **+A0**（路由专家融合 SwiGLU+quant） | `0.2214–0.2217 s`（均 **`0.2215 s`**，`7,633 tok/s`） | **`-1.32 ms / -0.59%`** | `1.1999–1.2024 s`（`7,705–7,720 tok/s`） | **`-7.3 ms / -0.60%`** | `13.015–13.050`（中位 `13.046`，持平） |
| `H-b1` | **+B1**（`prepare_qk_kernel` Q/K 融合） | `0.2129–0.2133 s`（均 **`0.2131 s`**，`7,935 tok/s`） | **`-8.47 ms / -3.82%`** | `1.1535–1.1565 s`（`8,010–8,031 tok/s`） | **`-46.9 ms / -3.91%`** | `12.773–12.846`（中位 **`12.794`**，**`-1.93%`**） |
| `HEAD` | **+A1**（shared gate/up 打包单次发射） | `0.2129–0.2132 s`（均 **`0.2131 s`**，`7,937 tok/s`） | `0.00 ms / 0.00%` | `1.1538–1.1570 s`（`8,007–8,029 tok/s`） | `+0.5 ms / +0.04%` | `12.793–12.849`（中位 `12.820`，A/A 噪声内） |

- **归因结论**：
  - **B1**（`prepare_qk_kernel`）是本轮真实主力收益，同时贡献 **`-3.82% / -3.91%` prefill** 与 **`-1.93%` 12 路 decode**。
  - **A0**（路由专家 SwiGLU+quant 融合）稳定贡献 **`-0.59% / -0.60%` prefill**，对 decode 无影响（仅 matrix 路径生效）。
  - **A1**（shared gate/up 打包发射）对 prefill 中性，对 decode 处于 `±0.023 ms` A/A 噪声内。
  - 另对归档 `A-head6817827ae` `nsys` SQLite 复核：`graph_kern` `12.669 ms/step`，`intra_gap` `0.3285 ms/step`（1,313 次），`eager` 总 `4,878.8 ms`；HEAD `eager` 降至 `4,648.0 ms`（**`-4.7%`**），与无剖面 `R10` prefill 累计收益 **`-4.5%`** 吻合。

## 6. 真实负载分布、D128 活跃 CTA 与并发矩阵（P1）

### 6.1 三套真实负载长度与 D128 活跃 CTA 分布

代码核验：`kPagedKVPageSize = 64`，`SegmentKeys = 4 * 64 = 256`，`kShortContext = 256`；任一路 `visible > 256` 即进宽图（`max_context=20480` → `splits = 80` → 12 路固定发射 **`3,840` 个 CTA**，空 split 在 `d128_attention.cu:280` 早退）。

| 数据集（有效 `stop` 条数） | Prompt 均/P50/max | Total 均/P50/max | Prefill tok 占比 | `>2048` 条数 | 1 路活跃 CTA | 12 路 `sum_vis` P50 | 12 路活跃 CTA P50（占 3,840） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `workload_20261210` (24) | 1437.5 / 1417 / 1855 | 2113.9 / 2275 / 2718 | 68.0% | 16/24 | 12–32（P50 24） | 21,377 | **360**（5.14/SM，**9.4%**） |
| `workload_20261207` (61) | 981.9 / 951 / 1267 | 1294.9 / 1234 / 1731 | **75.8%** | **0/61** | 8–20（P50 16） | 13,663 | **236**（3.37/SM，**6.1%**） |
| `real_cand3_minbs5` (100) | 995.6 / 1021 / 1448 | 1309.8 / 1333 / 1925 | **76.0%** | **0/100** | 4–24（P50 16） | 13,884 | **240**（3.43/SM，**6.2%**） |

### 6.2 并发缩放矩阵（HEAD，固定 `R10` `772 tok`，`limit=128/400`）

| 并发 | `avg_busy` | `ms/round` | `engine_decode tok/s` | `engine_prefill tok/s` | `ttft_p50` | `peak_kv_tok` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (`pool=omit`) | 1.000 | **7.027–7.035** | **142.2** | 6,247–6,271 | 0.125 / 0.139 s | 899–902 |
| 4 | 3.917–3.969 | **8.585–8.642** | **454.0–462.3** | 7,055–7,864 | 0.370–0.402 s | 3,592–3,600 |
| 8 | 7.785–7.815 | **10.878–10.915** | **713.3–718.4** | 7,922–7,948 | 0.613–0.689 s | 7,178–7,202 |
| 12 | 11.471–11.545 | **12.824–13.006** | **885.7–897.6** | 7,981–8,303 | 0.689–0.863 s | 10,757–10,793 |

### 6.3 三套真实负载 12 路回放（全部 `stop`，0 失败/拒绝，`pool=31232`，`limit=1024`）

| 数据集 | 条数 | Prompt tok | Comp tok | `wall_s` | `prefill_s`（占比） | `prefill tok/s` | `decode_s` | `ms/round` | `avg_busy` | `out tok/s` | `ttft p50/p95` | `e2e p50/p95` | `peak_kv_tok` | 功耗均/峰 W | 温 / SMmin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261210` (`aa1`) | 24 | 34,499 | 16,557 | 27.063 | 4.368 (**16.1%**) | **7,899** | 22.657 | 13.059 | 9.529 | 611.8 | 0.934 / 2.039 | 13.174 / 16.322 | 24,463 | 240 / 269 | 62°C / 3007 |
| `20261207` | 61 | 59,897 | 19,233 | 33.718 | 8.668 (**25.7%**) | **6,910** | 25.027 | 13.145 | 10.069 | 570.4 | 0.176 / 1.130 | 5.852 / 9.054 | 17,035 | 256 / 279 | 71°C / 2977 |
| `real_cand3` | 100 | 99,557 | 31,944 | 54.651 | 14.693 (**26.9%**) | **6,776** | 39.928 | **13.806** | 11.011 | 584.5 | 0.174 / 1.142 | 6.293 / 8.807 | 15,982 | **259 / 282** | 71°C / 2977 |

- **不利与关键事实**：
  1. 真实翻译分布（`20261207` / `real_cand3`）的 **prefill 占总墙钟 25.7%–26.9%**，且吞吐较 `20261210` 下降 **`14.2%`**（`7,899 → 6,776 tok/s`）。
  2. `real_cand3` 多样化 12 路 decode 达 **`13.806 ms/round`**，比同提示 `R10`（`12.82 ms`）慢近 **`+1.0 ms/round`**（MoE 专家扇出更宽、功耗触及 `282.4 W` 峰值）。
  3. 短中上下文下宽图发射的 **`93.8%` D128 CTA 为空早退**（每层 `~3,600` 个），活跃 CTA 仅 `3.4/SM`。

## 7. P2 正确性守卫、回归测试与 12-lane 复核

### 7.1 代码改动（4 个文件，`174` 行增 / `55` 行删）

| 文件 | 改动内容 | 目的 |
|---|---|---|
| `src/ops/kernel/rope.cuh` | 抽出 `text1d_rope_sincos(...)` 供 `rope_generic_kernel`（`axes == 1`）调用（`axes == 3` / 其他路径原样保留） | 单一权威，消除重复角度公式 |
| `src/models/hyv3/qk_ops.cu` | 删除本地 `table_angles(...)`，改为直接调用 `ops::text1d_rope_sincos` | 与 `ops::rope` 保持 `theta=1e7` 固定表及任意 `theta` 逐比特一致 |
| `src/models/hyv3/experts.cpp` | 将含可空指针的 `Scratch` 拆分为 `VectorScratch` 与 `MatrixScratch` 两个独立结构 | 编译期隔离 `middle`/`middle_activation` 与 `rows` 生命周期 |
| `tests/models/hyv3/test_executor.cpp` | 新增 `check_expert_middle_activation(int tokens)`（`tokens = 16, 17`），通过 `route_moe`（含偏置/平局强制空专家与热点专家）→ `moe_sort_routes` → `expert_middle_activation`，与显式 FP32 `ops::silu_mul` → BF16 middle → `quantize_moe_matrix_activation` **逐字节比对**（覆盖 `IQ2_S` / `IQ3_S` / `Q4_K`） | 守护矩阵/向量边界与融合激活字节等价 |

### 7.2 构建与测试结果

- **构建**：`.build-hyv3-ab.bat ninfer ninfer-serve ninfer_tests` 及 `.build-hyv3-ab.bat ninfer_hyv3_weight_oracle_test ninfer_hyv3_real_artifact_test ninfer_hyv3_engine_real_test` 均以退出码 `0` 一次通过（build id `2026-12-14.1-22-g7acdf7c1a-dirty`）。
- **单测与真模型门**（`NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`）：
  - `ninfer_tests.exe ninfer_hyv3_executor_test`：`rc=0`（PASS，含新增 `tokens=16/17` 确定性路由+激活逐字节测试）
  - `ninfer_tests.exe ninfer_linear_gguf_moe_compact_test`：`rc=0`（PASS，所有 token/chunk `0` 差异）
  - `ninfer_tests.exe ninfer_linear_swiglu_pair_rowsplit_test`：`rc=0`（PASS）
  - `ninfer_hyv3_weight_oracle_test.exe`：`rc=0`（PASS）
  - `ninfer_hyv3_real_artifact_test.exe`：`rc=0`（PASS，INT8-G64 与 BF16 混合页/图/12&13 路 decode/单块 prefill 全通过）
  - `ninfer_hyv3_engine_real_test.exe`：`rc=0`（PASS，admission / device / host / disk / mixed 全通过）

### 7.3 12 路 `R10` 性能回归复核与锁频说明

- 第一次尝试（`step-p2-r10`）因与 `task-470` 编译并发重叠受 CPU 争用影响（`16.03–17.50 ms/round`），已作废。
- 空闲复测（`step-p2-r10-clean`）发现 GPU SM 仍被 `task-371` 中超时被 `taskkill` 的 `ncu.exe` 锁在 base 频率 **`2287 MHz`**（mem `14501 MHz`），当前会话无管理员权限执行 `nvidia-smi -rgc` / `-rmc`。
- 同锁频（`2287 MHz`）下 apples-to-apples 对比：

| 臂（同锁频 `2287 MHz`） | `R10` 12 路 prefill (`s`) | `engine_prefill tok/s` | `R10` 12 路 decode `ms/round` |
|---|---:|---:|---:|
| 封存 `H-b1`（`step-check-hb1`，2 轮） | `1.3870–1.4416` | `6,426–6,679` | `15.9808–16.2233` |
| **P2 构建**（`step-p2-r10-clean`，3 轮） | `1.4376–1.4392` | `6,437–6,444` | **`15.8954–16.0055`** |

- 结论：**P2 无性能回退**（同锁频 `2287 MHz` 下 decode 与 prefill 与 `H-b1` 持平）。
- **重启后 boost 时钟恢复验证**（2026-12-19 04:33 +08:00）：重启系统后 RTX 5070 Ti 回到 P8 空载（`195 / 405 MHz`, 上限 `3090 MHz`），重跑 3 轮无争用 `R10` 12 路锚点（`step-p2-r10-boost-verified-3r`，带 `nvidia-smi -lms 250` 采样，`load>=50%` 样本 `28/61`）：
  - **硬件频率与功耗**：SM `min=2460 / med=3022 / max=3097 MHz`（`2460 MHz` 仅出现在升频过渡），MEM 稳定 `14301 MHz`，功耗均 `198.5 W` / 峰 `269.7 W`，最高温 `62.3°C`。
  - **端到端锚点对比**（均在 boost 时钟 `~3000 MHz` 下、`R10` `limit=400`、`pool=31232`、INT8 KV）：

| 臂（boost 时钟 `~3000 MHz`） | 轮数 | `R10` 12 路 prefill (`s`) | `engine_prefill tok/s` | `R10` 12 路 decode `ms/round` | `engine_decode tok/s` |
|---|---:|---:|---:|---:|---:|
| pre-P2 `HEAD`（`step-aa-12lane`） | 5 | `1.1535–1.1563` | `8,012–8,031` | `12.8695–12.9162`（中位 `12.8865`） | `888.1–891.3` |
| **P2 构建**（`step-p2-r10-boost-verified-3r`） | 3 | `1.1521–1.1542` | `8,026–8,041` | `12.8139–12.8201`（中位 `12.8197`） | `894.7–895.2` |

  - 说明：另有一组重启后首轮 2-round 预检（`step-p2-r10-boost-verified`，未带 `nvidia-smi` 采样）结果为 `ms/round=12.8133 / 13.0043`、`prefill=1.1654 / 1.1099 s`（round 1 `completion_tokens=1567` vs 其余 `1572`，系首轮请求到达微秒级抖动引起的分块对齐/归约顺序差异）。综合两组数据，P2 在 boost 时钟下**已完全恢复且无任何回退**（`-0.5%` decode 差值位于不同冷启/温度与小样本波动范围内，不宣称为 P2 自身提速）。

## 8. 下一阶段优化优先级与止损边界

依据实测 `nsys` 与 `ncu` 账本，按预期端到端回报与证据确定度排序：

1. **Prefill `moe_mul_mat_q<IQ2_S>`（占全部 prefill 的 `53.8%`，占 `real_cand3` 总墙钟 `~14.5%`）**
   - 事实：`b=(32,8,1)`，`reg=254`（1 CTA/SM、`16.6%` warp），仅 `13.8% DRAM`、`31.4% SM`，`long_scoreboard=247%`（`Q4_K` 的 5 倍）+ `math_pipe_throttle=90.4%`，耗时比 `Q4_K` 高 **`3.4` 倍**。
   - 下一步：先定向剖析 `moe_mul_mat_q<IQ2_S>` 内部产生 `long_scoreboard=247%` 的访存/查表指令与寄存器压力，再决定是否切分为更高占有率/软件预取/去查表序列化方案。
2. **12 路 `compact_expert<IQ2_S / IQ3_S>`（占 12 路 decode 的 `44.0%`）**
   - 事实：9-token 下已从 1 路的 DRAM 受限（57–62%）翻转为 **SM/L1/解码指令受限（`SM=55–66.5%`, `L1=63.5–74.6%`, `DRAM=10.5–15.3%`）**。
   - 下一步：需针对 **12 路高复用区间**评估解码指令数、L1 压力与宽向量分块（不盲目复用 1 路带宽假设，也不在无新证据下重启已被否定的旧 SMEM LUT 方案）。
3. **WDDM 步间 GPU 空转气泡（12 路 P50 `609 µs` / `~4.5%`，1 路 P50 `298 µs` / `~4.3%`）**
   - 事实：`cudaStreamSynchronize` 后 CPU 工作 `~273 µs` + `EventSync/MemcpyAsync` `141 µs` + `cudaGraphLaunch` **`323 µs`**。
   - 下一步：先做无 `nsys` 开销的轻量 CUDA Event 复核；若确认存在，重点缩减步间 CPU 工作并对比开启 HAGS 后的 `cudaGraphLaunch` 开销。
4. **D128 Attention 分段/波次（1 路 **`21.0%`** 第 1 核，12 路 **`14.6%`** 第 2 核）**
   - 事实：宽图 `93.8%` 空早退 CTA，9 路下 `SM=2.9%`、`DRAM=0.64%`；1 路下 `16/320` 活跃 CTA、`SM=0.34%`、`DRAM=0.23%`。
   - 下一步：评估动态/分档 `splits` 或增加中短上下文快路径，避免 `max_context=20480` 的固定 80 split。
5. **Prefill `mul_mat_q<14,128>`（`15.4%` prefill，TC `44.8–47.3%`、`L2 hit 90%`、`math_pipe_throttle=112%`）** 与 **12 路 `logits_kernel`（`3.0%` decode，`long_scoreboard=4,597%`、`8–12` 路重复读权重）**：分别属于中等优先级候选（`logits_kernel` 可评估是否将 `router_tile` 下探至 `T=8..12`）。

### 止损 / 不重启清单（无新证据不投入）

- Flight bucketing（历史已否定）
- D128 staging 复用（历史已否定）
- 盲目重启旧 IQ3_S/IQ2_S SMEM LUT（历史已否定；若未来重新评估，须基于 `moe_mul_mat_q<IQ2_S>` `long_scoreboard=247%` 的源码级归因提出不同设计）
- `logits_tile_kernel<4>` prefill 调优（已达 `SM=87.6%`, `warp=96.2%`, `L2=93.6%`，接近硬件极限）
