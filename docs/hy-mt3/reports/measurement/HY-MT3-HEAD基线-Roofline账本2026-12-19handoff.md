# HY-MT3 (HYV3) 工作交接文档（已归档）

- **最后更新**：2026-12-19 04:23 (+08:00)
- **任务来源**：按 `docs/hy-mt3/reports/review/HY-MT3-硬件极限优化阶段审阅与建议-2026-12-18.md` 的建议推进 P0→P1→P2 闭环（**已全部完成**）。
- **分支 / HEAD**：`hymt3` @ `7acdf7c1a`（已落地 P2 的 4 个源码/测试文件：`src/ops/kernel/rope.cuh`、`src/models/hyv3/qk_ops.cu`、`src/models/hyv3/experts.cpp`、`tests/models/hyv3/test_executor.cpp`；未触碰原有未提交的 `docs/README.md`、`docs/hy-mt3/README.md`、`.codebase-memory/`）。
- **主报告**：`docs/hy-mt3/reports/measurement/HY-MT3-HEAD基线-Roofline账本与P1P2闭环报告-2026-12-19.md`
- **辅助脚本（scratch）**：
  - `<user-home>\.gemini\antigravity\brain\d1c6fd43-1982-41ef-b04c-9a4b62f5f790\scratch\hyv3_baseline_harness.py`（`replay`/`step`/`single-prefill`/`tokenize-suite`/`analyze-nsys`，已支持 `--source` 读 JSONL 与绝对路径 + `--cpuctxsw=none` 调用 `nsys`，已过 `py_compile`）
  - `<user-home>\.gemini\antigravity\brain\d1c6fd43-1982-41ef-b04c-9a4b62f5f790\scratch\ncu_roofline.py`（已修复 Windows PIPE 死锁为文件重定向，支持 `1lane`/`12lane`，已过 `py_compile`）
  - `<user-home>\.gemini\antigravity\brain\d1c6fd43-1982-41ef-b04c-9a4b62f5f790\scratch\reconcile_nsys.py`（SQLite 对账脚本，使用 `COALESCE(graphId,0)`）
  - `<user-home>\.gemini\antigravity\brain\d1c6fd43-1982-41ef-b04c-9a4b62f5f790\scratch\dump_ncu.py`（格式化 `ncu` 汇总 JSON）
- **原始数据目录**：`docs/hy-mt3/data/baseline-20261219/`（已被 `.gitignore` 忽略）

## 1. 环境与身份指纹

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti（70 SM，`sm_120a`，16,303 MiB，驱动 621.47，功耗墙 279 W） |
| 实测时钟（负载下） | SM 3000–3022 MHz，显存 **14301 MHz**（额定 14001 MHz；理论 GDDR7 峰值 = **915.3 GB/s**） |
| 工具链 | CUDA 13.3.33（VS2022 BuildTools Release），`nsys 2026.1.3`，`ncu 2025.1.1` |
| 当前构建（HEAD） | `build-hyv3-ab\apps\Release\ninfer-serve.exe`（2026-12-18 02:27:22；时间晚于全部源码改动），SHA-256 `08C75AC1EF72F31C9165505C4BC7BB42565C1676FC14A88B83B92A0119CED247`（横幅仍显示 `6817827ae-dirty` 系构建时未重 configure 版本头） |
| 封存臂 `A-head6817827ae` | `E6C7136B8216E0BC2F822A6D215DDE1CCA4911D21E93FE510012BC27062AD807`（基线 `6817827ae`，含 wide K/V decode 与 router tile-4） |
| 封存臂 `B-a0` | `1647FB3EB50C1AA0309709FFD763E22F6B6697BED239135897A9D925F32EE82C`（**A0** `a13850c10`：路由专家 gate/up SwiGLU+量化融合） |
| 封存臂 `H-b1` | `9C1B45BC28F179A53B2541E4E4993EF13263D8BDD48B2A3FABBCDE7F3C021B6D`（**A0+B1** `7caa3faff`：Q/K RMSNorm+RoPE 融合） |
| 当前 HEAD 改动 | `A0 + B1 + A1`（`53e16db79`：shared gate/up 打包单次发射） |
| 模型 | `models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`（13,088,435,200 B），SHA-256 `9A01A0A6406D8FAE5E7A51BDB80D439CD0C153A79CC29F437555332CD1546423` |

## 2. 进度清单

- [x] 环境、工具、模型与各臂 SHA-256 身份盘点
- [x] HEAD 无剖面 A/A 基线（`replay-aa1`/`aa2` + `step-aa-12lane`）
- [x] 三套真实负载精确分词与 D128 活跃 CTA 分布计算
- [x] **HEAD 12 路 & 1 路 `nsys 2026.1.3` 完整采集与时间预算分解**（`nsys` 已修复恢复！）
- [x] **1 路 `ncu.exe` 真实模型 roofline 采样**（`docs/hy-mt3/data/baseline-20261219/ncu-1lane/`）
- [x] **12 路多样化请求 & prefill `ncu.exe` roofline 采样全部完成**（`ncu-12lane-steady/` + `ncu-followup/`，含 `moe_mul_mat_q<IQ2_S/Q4_K>`、`mul_mat_q<14,128>`、`mul_mat_q<14,16>`、`compact_expert<IQ2_S/IQ3_S>` 9-token、`bf16_gemv*`、`logits_kernel`、`d128_attn/reduce`）
- [x] P1：同分片同输入完整 prefill A/B（`A-head6817827ae` vs `B-a0` vs `H-b1` vs `HEAD`）
- [x] P1/P2：多并发/上下文代表矩阵（1/4/8/12 路、`limit=128/400`、`real_cand3` 100 条、`20261207` 61 条实测）
- [x] P2：代码正确性与维护防护（`rope.cuh` 共享 `text1d_rope_sincos`、`VectorScratch`/`MatrixScratch` 拆分、`test_executor.cpp` `tokens=16/17` 路由+激活逐字节集成单测）+ 3 单测 + 3 真模型门全 `PASS` + 12 路同频回归无回退
- [x] 汇总新基线、roofline 账本与下一步决策报告：`docs/hy-mt3/reports/measurement/HY-MT3-HEAD基线-Roofline账本与P1P2闭环报告-2026-12-19.md`

## 3. 已完成的关键实测结果

### 3.1 当前 HEAD 无剖面 A/A（12 路，INT8 KV，pool=31232，chunk=2048，temp=0）

| 运行 | wall_s | out tok/s | n_decode | avg_busy | ms/round | prefill_s | prefill tok/s | peak_kv_tok | VRAM MiB | 功耗均/峰 W | 最高温 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `replay-aa1` | 27.0631 | 611.79 | 1735 | 9.529 | 13.0590 | 4.3675 | 7899.04 | 24463 | 14995 | 239.9/269.2 | 62°C |
| `replay-aa2` | 27.6134 | 598.33 | 1825 | 9.040 | 12.7238 | 4.3711 | 7892.44 | 24341 | 14991 | 242.0/276.4 | 66°C |

- **关键观察**：`replay-aa1` 中 `decode_s + prefill_s = 27.024 s` vs `wall_s = 27.063 s`（整批 24 条仅差 **39 ms ≈ 0.02 ms/round** 在引擎计时器之外）。
- **固定批 12 路 `R10` (`limit=400`, 5 rounds)**：
  - `ms_per_round`：`12.8829, 12.9109, 12.8695, 12.8865, 12.9162` → 中位数 **12.8865 ms/round**，A/A 波动 **±0.023 ms（±0.18%）**。
  - `prefill_seconds`：`1.1535–1.1563 s`（8,012–8,031 tok/s，**±0.12%**）。
  - `peak_active_kv_tokens`：`10,793`（228 页）。

### 3.2 真实负载精确长度与 D128 活跃 CTA 分布

代码核验（`src/ops/softmax_attention/dense/causal_cache/d128_attention.h:27`, `d128_attention.cu:280,368`, `src/models/hyv3/program.cpp:33,406`）：
- `kPagedKVPageSize = 64`，`SegmentKeys = 4 * 64 = 256`（非 2048）。
- Decode 时 `grid = (1, 4 * plan.splits, batch)`；`kShortContext = 256`，任一路 `visible > 256` 即进宽图（`max_context=20480` → `splits = 80` → **12 路固定发射 3,840 个 CTA**，无效 split 在 line 280 直接早退）。

| 数据集（有效 `stop` 条数） | Prompt 均/P50/max | Total 均/P50/max | 预填充 token 占比 | `>2048` 条数 | 1 路活跃 CTA (@prompt_end) | 12 路稳态 `sum_vis` P50 | 12 路稳态活跃 CTA P50（占 3840 发射） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `workload_20261210` (24) | 1437.5 / 1417 / 1855 | 2113.9 / 2275 / 2718 | 68.0% | 16/24 | 12–32（P50 24） | 21,377 | **360**（5.14/SM，**9.4%**，3480 空） |
| `workload_20261207` (61) | 981.9 / 951 / 1267 | 1294.9 / 1234 / 1731 | **75.8%** | **0/61** | 8–20（P50 16） | 13,663 | **236**（3.37/SM，**6.1%**，3604 空） |
| `real_cand3_minbs5` (100) | 995.6 / 1021 / 1448 | 1309.8 / 1333 / 1925 | **76.0%** | **0/100** | 4–24（P50 16） | 13,884 | **240**（3.43/SM，**6.2%**，3600 空） |

> [!IMPORTANT]
> 仅看 `workload_20261210` 低估了预填充占比与短上下文波次问题：真实 `20261207` / `real_cand3` 均值总长仅 ~1,300 token（**0 条超过 2048**），12 路稳态活跃 CTA 仅 ~236–240（**3.4 CTA/SM**），宽图发射的 **93.8% CTA 为空早退**（每层 3,600 个 × 48 层 ≈ 17.3 万个/步）。需用 `ncu` 实测这些空 CTA 与真实多层 KV 读取的开销后再决定是否立项优化。

### 3.3 P1 同分片同输入完整 Prefill A/B（无剖面，INT8 KV，chunk=2048，temp=0）

| 臂 | 对应改动 | `R05` 1 路 prefill (1691 tok, 5 次) | 相对上一臂 | `R10` 12 路 prefill (9264 tok, 3 轮) | 相对上一臂 | `R10` 12 路 decode `ms/round` |
|---|---|---:|---:|---:|---:|---:|
| `A-head6817827ae` | 基线（含 router tile-4） | 0.2225–0.2231 s（均 **0.2229 s**，7,588 tok/s） | — | 1.2077–1.2096 s（7,659–7,671 tok/s） | — | 12.974–13.107（中位 13.022） |
| `B-a0` | +A0（路由专家融合 SwiGLU+量化） | 0.2214–0.2217 s（均 **0.2215 s**，7,633 tok/s） | **-1.32 ms / -0.59%** | 1.1999–1.2024 s（7,705–7,720 tok/s） | **-7.3 ms / -0.60%** | 13.015–13.050（中位 13.046） |
| `H-b1` | +B1（`prepare_qk_kernel` 融合） | 0.2129–0.2133 s（均 **0.2131 s**，7,935 tok/s） | **-8.47 ms / -3.82%** | 1.1535–1.1565 s（8,010–8,031 tok/s） | **-46.9 ms / -3.91%** | 12.773–12.846（中位 **12.794**，**-1.93%**） |
| `HEAD` | +A1（shared gate/up 打包发射） | 0.2129–0.2132 s（均 **0.2131 s**，7,937 tok/s） | 0.00 ms / 0.00% | 1.1538–1.1570 s（8,007–8,029 tok/s） | +0.5 ms / +0.04% | 12.793–12.849（中位 12.820） |

- 另：`analyze-nsys` 对归档 `A-head6817827ae` SQLite（`docs/hy-mt3/data/baseline-20261219/prior-head6817827ae-nsys.json`）复核：graph kernel 12.669 ms/step，intra-step gap 0.3285 ms/step（1313 次，均 0.25 µs），eager kernel 总 4878.8 ms（`moe_mul_mat_q` 2478 ms、`mul_mat_q` ~657 ms、`logits_tile` 244 ms、`weighted_rows` 72 ms、`rmsnorm` 62 ms、`swiglu` 43 ms、`quantize_matrix` 27 ms）。

### 3.4 多并发与三套真实负载实测矩阵（HEAD 无剖面，INT8 KV，pool=31232/omit，chunk=2048，temp=0）

固定 `R10`（prompt=772 tok）并发缩放：

| 并发 | `avg_busy` | `ms/round` | `engine_decode tok/s` | `engine_prefill tok/s` | `ttft_p50 (limit=128/400)` | `peak_kv_tok` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (`pool=omit`) | 1.000 | **7.027–7.035** | **142.2** | 6,247–6,271 | 0.125 / 0.139 s | 899–902 |
| 4 | 3.917–3.969 | **8.585–8.642** | **454.0–462.3** | 7,055–7,864 | 0.370–0.402 s | 3,592–3,600 |
| 8 | 7.785–7.815 | **10.878–10.915** | **713.3–718.4** | 7,922–7,948 | 0.613–0.689 s | 7,178–7,202 |
| 12 | 11.471–11.545 | **12.824–13.006** | **885.7–897.6** | 7,981–8,303 | 0.689–0.863 s | 10,757–10,793 |

三套真实负载 12 路回放（全部 `stop`，0 失败/拒绝）：

| 数据集 | 条数 | Prompt tok | Comp tok | `wall_s` | `prefill_s` (占比) | `prefill tok/s` | `decode_s` | `ms/round` | `avg_busy` | `out tok/s` | `ttft p50/p95` | `e2e p50/p95` | `peak_kv_tok` | 功耗均/峰 W | 温/SMmin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261210` (`aa1`) | 24 | 34,499 | 16,557 | 27.063 | 4.368 (**16.1%**) | **7,899** | 22.657 | 13.059 | 9.529 | 611.8 | 0.934/2.039 | 13.174/16.322 | 24,463 | 240/269 | 62°C / 3007 |
| `20261207` | 61 | 59,897 | 19,233 | 33.718 | 8.668 (**25.7%**) | **6,910** | 25.027 | 13.145 | 10.069 | 570.4 | 0.176/1.130 | 5.852/9.054 | 17,035 | 256/279 | 71°C / 2977 |
| `real_cand3` | 100 | 99,557 | 31,944 | 54.651 | 14.693 (**26.9%**) | **6,776** | 39.928 | **13.806** | 11.011 | 584.5 | 0.174/1.142 | 6.293/8.807 | 15,982 | **259/282** | 71°C / 2977 |

- **关键发现**：
  1. `real_cand3` / `20261207` 上 **prefill 占总墙钟 25.7%–26.9%**，且吞吐从 7,899 降至 **6,776–6,910 tok/s (-14.2%)**。
  2. `real_cand3` 12 路多样化请求的 decode 为 **13.81 ms/round**，比 12 路同提示 `R10`（12.82 ms）慢近 **+1.0 ms/round**（因 12 条不同请求激活更多离散 MoE 专家、更高 KV 活跃量，且触及 282.4 W 功耗墙）。因此 `ncu` 12 路采样必须用 12 条**不同**真实请求。
  3. `ncu` 1 路冒烟（`d128_attention<1,16,1>`，`visible=774`）：`16/320` CTA 活跃、DRAM 仅 39.9 KB（L2 命中 82.8%）、却耗时 **19.46 µs/层**（×48 = 0.934 ms/step，占 1 路 7.03 ms 的 **13.3%**，`sm__throughput=0.34%`）。

### 3.5 HEAD `nsys 2026.1.3` 完整时间预算（2026-12-19 实测）

- **12 路 `workload_20261210`（`nsys-head-12lane`，`24/24 stop`，含 1,461 完整图步 + 全部 21 个 prefill chunk；注：`taskkill /F` 截断尾部 ~328 步）**：
  - `graph_kern` 整步 P50：**13.711 ms**（`A-head6817827ae` 13.797 ms）；图内节点数 P50：**1,196**（旧 1,340，**-144 节点/-10.7%**）；`intra_gap` P50：**0.249 ms**（旧 0.273 ms；均值 0.323 ms，0.27 µs/gap）。
  - Top decode graph 核（avg per graph step，1,497.6 steps）：`compact_expert`（IQ2_S 3.114 + IQ3_S 1.440 + Q4_K 1.208 = **5.762 ms / 44.0%**），`d128_attention` **1.907 ms (14.6%)**，`mul_mat_q+fixup` **1.222 ms (9.3%)**，`bf16_gemv_together`(A1) **0.690 ms (5.3%)**，`lm_head` **0.568 ms (4.3%)**，`bf16_gemv` shared down **0.446 ms (3.4%)**，`logits_kernel` **0.393 ms (3.0%)**，`vec::jobs` **0.332 ms (2.5%)**，`rmsnorm` **0.321 ms (2.5%)**，`prepare_qk`(B1) **0.200 ms (1.5%)**，`moe_sort` **0.189 ms (1.4%)**。
  - **重大发现 — 步间 GPU 完全空转气泡**：在 `sampling_group_finalize_sample_kernel` 之后到下一轮 `embed_gather_dense_kernel` 之间，存在 **P50 = 609.2 µs / 均值 663.4 µs 的 GPU 空转气泡**（占 12 路整步 **~4.5%**；单步明细：`cudaStreamSynchronize` 返回后 **273 µs** 纯 CPU 处理 + **141 µs** `EventSync/MemcpyAsync` + **`cudaGraphLaunch` 320–323 µs** WDDM 开销 + **60 µs** 采样提交）。`lm_head` 已在 `gid=71` 图内。
  - **Prefill（`eager` 4,648 ms vs 旧 4,879 ms，-4.7%）**：`moe_mul_mat_q` **2,502 ms (53.8%)**（gate/up `g=(12,256,1) b=32 reg=255` 1,980 µs/次！）、`mul_mat_q` **~718 ms (15.4%)**、`logits_tile` **244 ms (5.3%)**、`d128_attention` ~150+ ms、`nvjet+cutlass` **120 ms (2.6%)**、`weighted_rows` **87 ms (1.9%)**、`glu_matrix_kernel`(A0) **42.4 ms**。
- **1 路 `R10`（`nsys-head-1lane`，139 完整图步）**：
  - `graph_kern` P50：**6.687 ms**，`intra_gap` P50：**0.228 ms**（1,100 节点），步间空转气泡 P50：**298.1 µs**（均值 356.2 µs，占 **~4.3%**）。
  - **Top 1 路核翻转**：`d128_attention<1,16,1>` **`1.395 ms/步`（29.1 µs/层，21.0%）** 超过 `compact_expert`（**1.255 ms/步**）；`vec::kernel` **0.963 ms**、`lm_head` **0.551 ms**、`bf16_gemv_together` **0.396 ms**。

### 3.6 `ncu.exe`（2025.1.1，GB203）真实模型 Roofline 采样

- **注意工具用法**：须直接调用 `C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.1\target\windows-desktop-win7-x64\ncu.exe`（`ncu.bat` 会被 `cmd` 误解析 regex 里的 `|`）；`GB203` stall 指标后缀为 `smsp__average_warps_issue_stalled_*_per_issue_active`；`ncu` 冷 L2 flush 会拉长绝对耗时（核对真实热缓存带宽须结合 `nsys` duration）。
- **1 路 `ninfer.exe`（已完成，`ncu-1lane/1lane_summary.json`）**：

| 算子 | grid / blk | reg / smem | ncu 时长 | DRAM (L2 hit) | ncu DRAM% / nsys 热缓存估算 | SM% / warp% | 主导 stall |
|---|---|---|---:|---:|---:|---:|---|
| `d128_attention<1,16,1>` | `(1,320,1)/32` | `146 / 8448B` | 19.4–19.7 µs | 0.04 MB (82.8%) | **0.23%** | **0.34%** / 5.1% | `long_scoreboard`, `no_instruction`, `wait` |
| `d128_reduce` | `(1,32,1)/32` | `43 / 0` | 4.2–4.3 µs | 0.08 MB (52.3%) | 2.0% | 0.31% / 2.1% | `long_scoreboard`, `wait` |
| `compact_expert<IQ2_S>` | `(96,8,1)/128` | `64 / 0` | 22.3–22.4 µs | 8.50 MB (13.4%) | 41.7% / **569 GB/s (62.2%)** | 28.2% / 53.7% | `long_scoreboard`, `wait` |
| `compact_expert<IQ3_S>` | `(128,8,1)/128` | `56 / 0` | 18.5 µs | 6.06 MB (20.1%) | 35.9% / **518 GB/s (56.6%)** | 35.4% / 60.7% | `long_scoreboard`, `wait` |
| `bf16_gemv` (shared down) | `(256,1,1)/256` | `70 / 0` | 7.4–7.7 µs | 3.16 MB (6.9%) | 44.7–47.1% / **601 GB/s (65.6%)** | 11.4% / 43.5% | `long_scoreboard`, `short_scoreboard` |
| `prepare_qk_kernel` | `(1,1,1)/128` | `29 / 1024B` | 9.8–9.9 µs | 0.03 MB (94–103%) | 0.37% | 0.09% / 8.3% | `long_scoreboard`, `short_scoreboard` |
| `moe_sort_kernel` | `(1,1,1)/1024` | `60 / 4256B` | 7.0–7.1 µs | 0.06–0.08 MB (92.1%) | 1.0–1.3% | 0.27% / 65.5% | `barrier`, `no_instruction` |
| `logits_tile_kernel<4>` (prefill) | `(128,193,1)/128` | `40 / 2048B` | 135.8 µs | 4.89 MB (**L2 93.6%, hit 98.8%**) | 3.94% | **87.6%** / **96.2%** | `long_scoreboard`, `lg_throttle`, `mio_throttle` |

- `1lane` 未捕获 `mul_mat_q_decode`（1 路走 `vec::kernel`）与 `prefill_moe_mmq`（旧 regex 带 `<`）。
- **12 路多样化 `ninfer-serve.exe`（`task-324` 进行中，已落盘 3 项）**：
  - `d128_attn` `(1,320,9)/32`：`19.8 µs`，`DRAM 0.12 MB (0.64%)`，`SM 2.88%`
  - `d128_reduce` `(1,32,12)/32`：`6.1–6.2 µs`，`DRAM 1.16 MB (20.7–21.1%)`，`SM 2.88%`
  - `compact_expert<IQ2_S>` `(96,40,1)/128`（5 路爬坡期）：`40.0–40.6 µs`，`DRAM 8.12 MB (22.2%)`，**`SM 49.7–50.6%`**
  - `compact_expert<Q4_K>` `(128,40,1)/128`（5 路爬坡期）：`32.3 µs`，`DRAM 7.23 MB (24.6%)`，**`SM 56.0%`**

### 3.7 已核对的 P2 三项源码位置（尚未修改）

1. **`rope.cuh` 共享 1D 角度 helper**：`src/ops/kernel/rope.cuh`（lines 256–279）抽出 `text1d_rope_sincos(...)`；`src/models/hyv3/qk_ops.cu`（lines 84–95）`table_angles` 复用之（保持 `theta=1e7` 固定表与 `11158840` `powf+sincosf` 逐比特一致）。
2. **`Scratch::middle` 编译期生命周期约束**：`src/models/hyv3/experts.cpp`（lines 42–90, 222–271）将含可空字段的 `Scratch` 拆为 `VectorScratch` / `MatrixScratch` 两个独立结构，使 matrix 路径无法在编译期访问 `middle`/`middle_activation`，vector 路径无法访问 `rows`。
3. **HYV3 路由→`expert_middle_activation` 确定性集成单测**：`tests/models/hyv3/test_executor.cpp`（413 行），覆盖 `tokens=16/17`、`route_moe`（含偏置/平局制造空专家与热点专家）、`moe_sort_routes` 与 `expert_middle_activation`，并逐字节比对显式 BF16 SwiGLU + `quantize_moe_matrix_activation`（函数声明已核对在 `src/ops/linear/gguf/ggml_bridge.h`）。

## 4. 遗留提醒与下一轮入口

1. **先复位 GPU 时钟（需管理员权限）**：`task-371` 中 `ncu.exe` 超时被 `taskkill` 后 SM 锁在了 `2287 MHz`（mem `14501 MHz`）。请在管理员终端执行：
   `nvidia-smi -rgc && nvidia-smi -rmc`
   然后跑一轮 `R10` 确认恢复 `~3000 MHz` / `12.82–12.89 ms/round`（P2 已在同频 `2287 MHz` 下与封存 `H-b1` 对齐确认无回退）。
2. **下一阶段按 ROI 排序的优化候选**（详见主报告第 8 节）：
   - **#1 Prefill `moe_mul_mat_q<IQ2_S>`（占 prefill 53.8%）**：`b=(32,8,1)`、`reg=254`（`1 CTA/SM`）、`13.8% DRAM`、`long_scoreboard=247%`（`Q4_K` 的 5x）+ `math_pipe_throttle=90.4%`，耗时比 `Q4_K` 慢 3.4 倍；先做源码级归因再决定改造方案。
   - **#2 12 路 `compact_expert<IQ2_S/IQ3_S>`（占 decode 44.0%）**：9-token 下为 `SM=55–66.5%` / `L1=63.5–74.6%` 指令与访存受限（与 1 路 DRAM 受限完全不同）。
   - **#3 WDDM 步间 GPU 空转气泡（12 路 P50 609 µs / ~4.5%，1 路 P50 298 µs / ~4.3%）**：先无 `nsys` 复核，再评估压缩 `cudaStreamSynchronize` 后 CPU 工作（273 µs）与开启 HAGS 对 `cudaGraphLaunch`（323 µs）的影响。
   - **#4 D128 Attention 分段/波次（1 路 21.0% 第 1 核、12 路 14.6% 第 2 核）**：宽图 `93.8%` 空早退 CTA，9 路下 `SM=2.9%` / `DRAM=0.64%`。
   - **#5 Prefill `mul_mat_q<14,128>`（15.4% prefill，TC 44.8–47.3%，`L2 hit 90%`）** 与 **12 路 `logits_kernel`（3.0% decode，`long_scoreboard=4,597%`）**。
3. **本轮未提交 / 勿提交文件**：未动 `docs/README.md` 与 `docs/hy-mt3/README.md` 原有改动；`docs/hy-mt3/data/` 已 gitignore；`.codebase-memory/` 勿提交。
