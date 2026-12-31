# HY-MT3 第七轮优化交接（2026-12-23 起，2026-12-25 归档）

> 归档时间：2026-12-25。由[第八轮交接](../../handoff.md)接替；新计划见[第八轮优化计划](../../plans/HY-MT3-30B-A3B-第八轮优化计划-2026-12-25.md)。正文为第七轮最终 live handoff 的逐字归档，仅本标题与说明为归档时添加。
> **本轮目标**：在不设硬性百分比门槛的前提下，继续最大化 100 条 12 路真实翻译回放（temp 0）的端到端 wall；任何收益必须由同机、同 artifact、同配置的配对测量证明，达不到就如实记为未达。
> **计划依据**：[HY-MT3-30B-A3B 第七轮优化计划（2026-12-23）](../../plans/HY-MT3-30B-A3B-第七轮优化计划-2026-12-23.md)。本文件是 live 执行账本；计划是选题与门控依据，两者冲突时以本文件的实测更新为准，并在 §4 记录。
> **上一轮归档**：[第六轮优化交接（已归档）](HY-MT3-第六轮优化2026-12-23handoff.md) · [第六轮收口报告](HY-MT3-第六轮优化与收口报告-2026-12-23.md)
> **产品事实**：[product/hyv3.md](../../product/hyv3.md)
> **审批边界**：非逐位数值路径已获批（需 FP32/FP64 oracle + 代表形状 + 24 条质量抽检）；`third_party/` 仅 IQ3_S padded `cp.async` 已获批，其余改动需重新请示；验证范围只对 HY-MT3/HYV3，其他模型族只要求编译通过。

## 1. 基线与环境

- **分支 / 基线**：`hymt3`，第六轮源码提交 `ce73f9472`（随后有文档与 `.gitignore` 提交，`git log -1` 为当前 HEAD；基线产物 r3 由 `1e4694534` 构建）。基线产物 `build-hyv3-ab\apps\Release\ninfer-serve-r3.exe`，SHA-256 `EF6407C426A93952BE876A923AC2E771127EAA844A0C5EAA0B123CAA4382FC55`（已设 `+R`，禁止覆盖）。
- **模型**：`models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer`（`13,088,435,200` B，SHA-256 `9A01A0A6406D8FAE5E7A51BDB80D439CD0C153A79CC29F437555332CD1546423`）。
- **配置**：`docs\hy-mt3\workload-suite\configs\hyv3-real-12lane.ini`（`max-context 20480`、`max-concurrency 12`、`kv-capacity 31232`、`kv-dtype int8`、`prefill-chunk 2048`、`decode-rounds-per-prefill 1`、`expert-residency device`）。
- **硬件 / 工具链**：RTX 5070 Ti 16 GB（`sm_120a`、70 SM、48 MB L2、Driver `621.47`）、CUDA `13.3 V13.3.33`、VS2022（`build-hyv3-ab`）、`ncu 2025.1.1`、`nsys 2026.1.3`、Python `3.11`（`.venv-hyv3`）。
- **当前最佳（第六轮收口）**：`build-hyv3-ab\apps\Release\ninfer-serve-q2.exe`，SHA-256 `1f884cdffe91bb4be91f47278a04e545b4feb27763c5299ea3f64082684c9663`（D4b + P1fix + R1 + Q1 + Q2；存档 `docs\hy-mt3\data\bin\serve-q2.exe` 同 SHA）。**本轮所有新候选的 A 臂一律用它**，不要再跟 r3 / d4b / p1r1 / qk1 比；两边都记实际 SHA。
- **P5 opt-in 候选（最终源码）**：`build-hyv3-ab\apps\Release\ninfer-serve.exe`，SHA-256 `872FEB35CCB83DF5F1A6EBCE044F9C863BDF92AD2D0AD02298F826324F763D95`；`--prefix-cache-mib` 是唯一入口（环境变量回退已移除），默认 0 关闭。最终构建 CLI-only q2 vs p5 5×100 ABAB wall 中位 **−1.029%**（五对 −0.690/−1.029/−0.971/−1.069/−1.199%，mean −0.992%，σ 0.188%；prefill −5.134%，decode +0.057%，completion +0.027%；两臂 500/500 stop、failed 0）；BF16 服务端冒烟通过（2-page cache、5/6 命中、320 token）；`ninfer_hyv3_real_artifact_test`/`engine_real_test`/`weight_oracle_test` 全过。旧 p5 `b70b6d41…` 的 2026-12-23 验收数据仍保留。默认输出契约不变；开启时非逐位（既有 prefill width scatter）。
- **A/B 测量入口**：
  ```
  .venv-hyv3\Scripts\python.exe -B -X utf8 docs\hy-mt3\workload-suite\scripts\abab.py \
    --server-a build-hyv3-ab\apps\Release\ninfer-serve-q2.exe --server-b <新.exe> \
    --source docs\hy-mt3\workload-suite\data\real_cand3_minbs5_workload.jsonl \
    --config docs\hy-mt3\workload-suite\configs\hyv3-real-12lane.ini \
    --count 100 --concurrency 12 --temperature 0 --pairs 5 \
    --run-dir docs\hy-mt3\data\verify-<日期>-<项>\abab --label <项>-vs-q2
  ```
  P5 前缀缓存候选另加 `--server-arg-b '--prefix-cache-mib 8'`（环境变量回退已移除）。

## 2. 当前池账本（`profile-20261223-q2`，2026-12-23 P0 已重抓）

分母：全部 kernel **46,303.3 ms**（graph 33,931.5 + eager 12,371.8，含模型加载约 0.31 s）；按 q2 生产 wall **47.482 s**（第六轮 5×100 ABAB 的 B 臂中位数）折算“占 wall”，仅用于排序。P0 采集会话自身 wall 48.804 s（nsys node tracing 放大 2.8%），kernel 覆盖 94.9%；按生产 wall 覆盖 97.5%。完整 top-40、同名 r3 对比与复现见 [profile-20261223-q2/summary.md](../../data/profile-20261223-q2/summary.md)。

| 池（q2 当前构建） | q2 ms | 占 kernel | 占 wall | r3 ms（同名参考） | Δ |
|---|---:|---:|---:|---:|---:|
| `compact_expert_kernel`（up, IQ2_S） | 9,465.9 | 20.44% | 19.94% | 9,425.4 | +0.4% |
| `bf16_general_gemv*`（decode） | 5,780.3 | 12.48% | 12.17% | 5,746.0 | +0.6% |
| `d128_attention`（decode） | 3,607.6 | 7.79% | 7.60% | 3,593.4 | +0.4% |
| `compact_expert_down_3w`（Q4_K） | 3,250.2 | 7.02% | 6.85% | 3,225.8 | +0.8% |
| `mul_mat_q<Q6_K,16>`（decode） | 3,208.4 | 6.93% | 6.76% | 3,199.6 | +0.3% |
| `compact_expert_down_3w`（IQ3_S, smem LUT） | 2,853.2 | 6.16% | 6.01% | 2,879.8 | −0.9% |
| `moe_mul_mat_q<IQ2_S, J=128>`（prefill） | 2,497.2 | 5.39% | 5.26% | 2,386.5 | +4.6% |
| `mul_mat_q<Q6_K,128>`（dense prefill） | 1,889.2 | 4.08% | 3.98% | 1,882.5 | +0.4% |
| `moe_mul_mat_q<IQ2_S, J=64>`（prefill） | 1,828.0 | 3.95% | 3.85% | 1,887.1 | −3.1% |
| `other`（含 d128_reduce/silu/vec 等） | 1,415.2 | 3.06% | 2.98% | 1,399.9 | +1.1% |
| `logits_kernel`（decode router） | 1,175.4 | 2.54% | 2.48% | 1,174.4 | +0.1% |
| `q8_singlepass` + `jobs`（D4b） | 816.7 | 1.76% | 1.72% | 1,073.7 | −23.9% |
| `route` + `moe_sort` / `fused_route_sort`（Q2） | 743.7 | 1.61% | 1.57% | 1,012.4 | −26.5% |
| `logits_tile_kernel`（prefill） | 691.7 | 1.49% | 1.46% | 679.7 | +1.8% |
| `moe_mul_mat_q<IQ3_S, J=64>`（prefill） | 650.9 | 1.41% | 1.37% | 682.9 | −4.7% |
| `d128_attention`（prefill） | 622.2 | 1.34% | 1.31% | 617.7 | +0.7% |
| `moe_mul_mat_q<Q4_K, J=128>`（prefill） | 603.2 | 1.30% | 1.27% | 571.1 | +5.6% |
| `moe_mul_mat_q<IQ3_S, J=128>`（prefill） | 568.1 | 1.23% | 1.20% | 730.3 | −22.2% |
| `weighted_rows_kernel`（prefill） | 536.9 | 1.16% | 1.13% | 529.0 | +1.5% |
| `rmsnorm*`（R1） | 388.1 | 0.84% | 0.82% | 1,214.0 | −68.0% |
| `prepare_qk*`（Q1） | 327.7 | 0.71% | 0.69% | 755.6 | −56.6% |

（小于 1% wall 的池见 `profile-20261223-q2/summary.md` §4；prefill 单核 ±5% 属于 nsys run-to-run 波动，任何收益必须同输入 A/B。）

## 3. 本轮工作项与状态

| 顺序 | 工作 | 池（r3） | 预期 | 状态 |
|---|---|---|---|---|
| P0 | q2 当前构建 nsys 重抓，更新池账本 | — | 决策依据 | **完成 2026-12-23（0.5 天）：46,303 ms kernel / 47.482 s wall；top-40 覆盖 95.4% kernel；四项第六轮改动均实测生效** |
| P1 | Prefill MMQ 的 J/smem 归因（IQ2_S 主，Q6_K/Q4_K/IQ3_S 同批） | 8.6 s / 18.1% wall | 0.9–1.3% wall | **判停（2026-12-23：IQ2_S 生产几何 J=64 async +0.11%；Q6_K J=64 +9.7%；Q4_K/IQ3_S J=64 +338%/+312%；无 ≥5% 候选；详见 data/probe-20261223-p1/report-p1.md）** |
| P2 | `weighted_rows` 逐位向量化 | 537 ms / 1.1% | 0.22–0.33% wall | **判停（2026-12-23 探针：float4−512 最好 −11.8% @1024 token，低于 15% 停止线；逐位 0 diffs；详见 data/probe-20261223-p2/report.md）** |
| P3 | `d128_attention` prefill 归因 | 618 ms / 1.3% | 0.13–0.26% wall | **判停（2026-12-23：真实 q2 ncu 944-token 160–165 µs、SM 30%、DRAM 6–10%、162 regs→3 CTA/SM；Tile64 需 67 KB smem→1 CTA、Warps8→1 CTA、键轴 partial scratch 138 MB+/batch12 GB 级不可行；无 ≥10% 候选；详见 data/probe-20261223-p3/report.md）** |
| P4 | prefill 合批 / 单趟预算分离 | prefill 12.4 s / 26% | 0.3–1.0% wall | **判停（第 1 步：101 个 prefill 单元 → 91 趟，仅 6 个共享趟/16 请求，节省 10 趟 = 9.9%；<10% 停止线；不做 prefill_pass_tokens 原型；详见 data/probe-20261223-p4/report.md）** |
| P5 | prefix cache（KV 前缀命中） | ~7–10% prompt token | 0.5% wall 通过线 | **已验收（2026-12-23，opt-in）：`--prefix-cache-mib 8` 时 5×100 ABAB wall 中位 −1.052%（−0.741/−1.071/−1.027/−1.148/−1.052%），prefill −5.572%，两臂 500/500 stop、failed 0；100/100 命中、复用 6,400 token；质量 24 条 median 0.9682/min 0.9296；8K/16K/20K −1.56%/+0.13%/+0.03%；默认 0 关闭；详见 data/probe-20261223-p5/implementation-report.md** |
| P6 | compact decoder 指令数、router 非逐位、FP8 KV | — | — | **本轮不做，仅记录** |

**每项验收五项**：kernel 计时（25 轮冷 L2、median/p10/p90、regs/stack/occupancy）、真实分派（符号 + ncu/nsys 几何）、数值（逐位 0 diffs 或 oracle+质量）、ABAB（5×100 temp 0，两臂 stop=500/500、failed=0、工作量对齐）、构建 TU/wall 实测。prefill 候选另外必须报 TTFT p95。

## 4. 进度日志

- **2026-12-25 20:45（审阅遗留项收口，GPU 验证待办）**
  - 启动脚本 `reference/launch/start-ninfer-iq2.ps1` 恢复默认 `build-hyv3-ab\apps\Release\ninfer-serve.exe`，`-PrefixCacheMiB` 默认改为 0；仅当大于 0 时才追加 `--prefix-cache-mib`，因此旧 q2 产物也能直接使用该脚本。
  - 移除 `NINFER_HYV3_PREFIX_CACHE_MIB` 环境变量回退：`--prefix-cache-mib` 成为唯一入口，CLI 显式 0 不再有歧义。`abab.py` 增加 `--server-arg-a/--server-arg-b` 按臂透传（每个值按 shell 规则拆分），后续可用 `--server-arg-b '--prefix-cache-mib 8'` 做 CLI-only ABAB。
  - 重编 `ninfer-serve` 与 `ninfer_hyv3_real_artifact_test` 成功；`ninfer_hyv3_{config,frontend,executor}_test` 3/3 通过。最终 `ninfer-serve.exe` SHA-256 `872feb35ccb83df5f1a6ebece044f9c863bdf92ad2d0ad02298f826324f763d95`。
  - **GPU 验证完成（2026-12-25）**：最终构建 CLI-only 5×100 ABAB wall 中位 **−1.029%**（mean −0.992%，σ 0.188%）；prefill 中位 **−5.134%**，decode +0.057%，completion +0.027%；两臂 500/500 `stop`、failed 0。BF16 服务端冒烟：2-page prefix cache、6 请求 5 命中、320 token、failed 0。`ninfer_hyv3_real_artifact_test`（INT8/BF16）、`ninfer_hyv3_engine_real_test`（admission/scoring device/host/disk/mixed）、`ninfer_hyv3_weight_oracle_test` 均 PASS；`config/frontend/executor` 3/3。通过后提交 P5。

- **2026-12-23 15:30（P5 实现 + 验收通过，opt-in）**
  - 子代理实现 v1（64-token 首页面组、copy-on-adopt、`--prefix-cache-mib` 默认 0、LRU 多 entry、`truncate` clamp），主代理修正 CRLF、独立重编并验收。
  - q2 vs p5（cache 8 MiB）5×100 ABAB：wall 五对 −0.741/−1.071/−1.027/−1.148/−1.052%，中位 **−1.052%**，mean −1.008%，σ 0.156%；prefill 中位 **−5.572%**，decode +0.126%（噪声）；两臂 500/500 stop、failed 0，completion 差 +0.013%；B 每轮 `prefix_cache_hit_tokens=6,400`（100×64），prompt 总 token 99,557→93,157。
  - 质量 24 条：identical 1/24，相似度 median 0.9682、min 0.9296、p10 0.9399；长 completion 非逐位，原因是跳过 64 token 后 suffix 的 prefill batch width 变化（与 R1 同类既有宽度 scatter）。长上下文 8K/16K/20K wall delta −1.56%/+0.13%/+0.03%。
  - 产物：`build-hyv3-ab\apps\Release\ninfer-serve-p5.exe`，SHA-256 `b70b6d41da69d8f926f5f986fafb0533586f9284896bc756a2b7f7b740210580`；q2 未覆盖（`1f884cdffe91…`）。默认 0 关闭；启用 `--prefix-cache-mib 8`。
  - 详见 `data/probe-20261223-p5/implementation-report.md`、`abab/summary.md`、`quality24/quality-24-comparison.json`、`long-context/long-context.json`；源码语义 diff 281 行，CRLF 0。

- **2026-12-23 14:45（第七轮收口）**
  - 新增[第七轮优化与收口报告](HY-MT3-第七轮优化与收口报告-2026-12-23.md)，更新 `product/hyv3.md` 的 2026-12-23 第七轮测量小节（P1–P4 无接受改动；P5 作为 opt-in 验收，q2 仍为默认基线）。
  - `src/ third_party/ tests/` 无改动；`git diff --stat` 仅 handoff + product 文档；`git diff --check` 通过；q2 SHA-256 未变；GPU 0 MiB、无残留 serve。
  - 本轮不 commit；handoff 归档为 `reports/implementation/HY-MT3-第七轮优化2026-12-23handoff.md`。

- **2026-12-23 14:40（P3/P4 判停 + P5 可行性设计）**
  - P3（只读 ncu）：真实 q2 的 944-token prefill `d128_attention<1,32,4,0>` 单次 160–165 µs、grid 118×4、SM 30%、DRAM 6–10%、162 regs/128 线程 → 3 CTA/SM；Tile64 需 67 KB smem→1 CTA、Warps8 256 线程→1 CTA、键轴切分 partial scratch 138 MB+（batch 12 到 GB 级）；无 ≥10% 候选，判停。
  - P4（只读 `/stats`）：100 条 + warmup 共 101 个 prefill 单元 → 91 趟；仅 6 个共享趟装 16 个请求，节省 10 趟（9.9% 单元、6.6% 的趟），低于“真实可合并 <10%”停止线；不做 `prefill_pass_tokens` 原型。
  - P5（只读设计）：110 条请求全部前 64 token 相同，前 100 共同前缀 74 token、前 12 共同 81；按 64-token KV 页（3.09 MiB/页组）copy-on-adopt，估 5.7–6.4% prompt token → 1.5–1.7% wall；HYV3 无 GDN/StateImage，但 `DeviceKVPagePool` 无共享引用，需显式页拷贝；只交付设计，不实现、不产品化。
  - 产物：`data/probe-20261223-p3/`（run_ncu_d128.cmd、ncu_stdout3/4.txt、report.md）、`data/probe-20261223-p4/`（run_stats.py、stats-100/*、report.md）、`data/probe-20261223-p5/`（prefix_measure.py、prefix_all.py、prefix_all.json、report.md）。

- **2026-12-23 13:50（P0 完成：q2 重抓 + 池账本更新）**
  - 用 `infer-serve-q2.exe`（`1f884cdffe91…`）+ 同一 100 条 12 路 workload，后台 nsys 会话（`nsys start` → `nsys launch --trace=cuda --cuda-graph-trace=node` 驱动 `ninfer_suite.py replay` → stop），未前台包裹 serve。GPU 0 MiB 起步，100/100 `stop`、failed 0，wall 48.804 s（nsys 会话内；生产等价 47.482 s）。
  - 全部 kernel **46,303.3 ms**：graph 33,931.5（稳态图 71 28,989.9）+ eager 12,371.8；top-40 覆盖 kernel 时间 **95.38%**；按生产 wall 覆盖 97.5%。
  - 第六轮四项实测生效：`rmsnorm` 1,214→388 ms（−68.0%）、`prepare_qk` 756→328（−56.6%）、`jobs/q8_singlepass` 1,074→817（−23.9%）、`route/moe_sort` 1,012→744（−26.5%）；合计 −1,779 ms，总 kernel −1,702 ms（其余为采集波动）。
  - 当前最大可动 prefill 池：`moe_mul_mat_q` 四格式合计 8,580 ms（18.1% wall），IQ2_S J=128 2,497 + J=64 1,828 为主；P1 选题顺序不变。`weighted_rows` 537 ms、`d128_attention` prefill 622 ms、prefill 总量 12.37 s，P2–P4 均仍在。
  - 产物：`docs/hy-mt3/data/profile-20261223-q2/`（summary.md、kernel_table.csv、pool_ledger.csv、compare_r3.csv、analysis.json、nsys.sqlite/nsys-rep）。
- **2026-12-23 14:20（P1 判停 + P2 判停）**
  - P1 Day 1（IQ2_S，只读探针）：真实 GGUF 权重（3 层 gate/up，IQ2_S 656 B/行）+ 真实 2048-token prefill 路由（16,384 pairs）+ 固定种子 activation；生产几何 rows=1536 下 J=64 async 1396.9 µs vs J=128 async 1395.4 µs（**+0.11%，无收益**）；J=32 async +20.9%，sync 全部更慢；async smem 全部 >48 KiB，8 个 J×async 组合均 1 CTA/SM；逐位哈希全 MATCH。
  - P1 Day 2（产品级 profile 单变量，20 条 nsys）：Q6_K J=64 kernel 387.9→425.4 ms（+9.7%）；Q4_K/IQ3_S J=64 kernel 152.8→177.5 / 144.2→271.9 ms（+338%/+312%）；均退化。**P1 停止线触发，无 ≥5% 候选，不改产品。**
  - P2 探针：float4/512 线程最好 −11.8% @1024 token、−6.9% @2048 token（均低于 15% 停止线）；`prep4` 因 224 B stack 落到 local memory 更慢；逐位 0 diffs。**P2 判停，不改 `ggml_bridge.cu`。**
  - 产物：`data/probe-20261223-p1/`（report-p1.md、day1-iq2s/*、q6k/*）、`data/probe-20261223-p2/report.md`。
- **2026-12-23 13:30（第七轮开轮：收口归档 + 计划 + 新 handoff）**
  - 第六轮收口：`serve-q2.exe`（`1f884cdffe91…`）为当前最佳；分段配对 r3→p1r1 −2.551%、p1r1→qk1 −0.899%、qk1→q2 −0.281%（decode −0.416%），三段独立、不可相加成一次测量。
  - 归档第六轮 handoff → `reports/implementation/HY-MT3-第六轮优化2026-12-23handoff.md`；新增收口报告 `reports/implementation/HY-MT3-第六轮优化与收口报告-2026-12-23.md`。
  - 创建[第七轮优化计划](../../plans/HY-MT3-30B-A3B-第七轮优化计划-2026-12-23.md)：P0 profile → P1 prefill MMQ → P2 weighted_rows → P3 d128 prefill → P4 prefill 合批 → P5 prefix cache（停车）。
  - **本轮第一个动作是 P0**：q2 + 100 条 12 路 nsys；P0 完成前只允许做只读准备，不允许按旧 r3 账本直接派产品化任务。

## 5. 已知风险与未决项

- **第六轮遗留未验证**：host/disk 专家驻留仅编译通过；Q2 的 `moe_sort_routes` 256 线程分派是全局 gguf 行为，其他 MoE family 在 `pairs ≤ 256` 时也会使用（未对拍其他 experts 数）；Q2 tokens=13/33 边界未单独端到端计时；Q1 的生产 ~1000-token prefill chunk 未单独计时；D4b 的生产路径 nsys 逐核时间未采；仅 sm_120a / CUDA 13.3 实测。
- **r3 账本过期**：P0 前所有池份额只用于排序；P1 子目标顺序以 P0 为准。
- **P1 的 J=64 前提不成立**：J=64 smem 78,080 B，仍 1 CTA/SM；必须同时看 `tile_y`/smem，不能只换 J。
- **P4 合批可能提高 TTFT**：TTFT p95 回退 >10% 即停；同时检查 KV/workspace。
- **P5 是 serving 特性**：已按 opt-in 实现并验收，默认 `--prefix-cache-mib 0` 关闭；开启时非逐位（既有宽度 scatter），质量抽检 24 条通过但需保留该限制。环境变量回退已在 2026-12-25 移除，最终构建的 CLI-only ABAB 与 BF16 服务端复测已通过。
- **不 commit、不改原始测量数据、不覆盖 q2/p1r1/qk1/d4b/r3 产物。**

## 6. 本机操作陷阱

- **niubash 的 `&` 结合优先级**：`cmd1 && cmd2 & cmd3` 会把整条 `&&` 链丢进后台子 shell，链内 `cd` 不影响父 shell。长流程写成 `.sh` 再 `bash 文件`。
- **`taskkill //F //IM <name>` 不可靠**：用 `powershell -NoProfile -Command "Stop-Process -Id <pid> -Force"`，每次测量前用 `nvidia-smi --query-gpu=memory.used` 确认回到 0 MiB。
- **不要用 `nsys profile` 前台包装 serve**：包装进程与 serve 生命周期绑定，kill 后容易 hang 并残留。要采生产 trace 用后台 `Start-Process` + `nsys start/stop`。
- **GPU 空闲降频会伪造 30× 误差**：闲置 `sm 195 / mem 405 MHz`；计时探针必须先用持续负载拉时钟、轮内读 NVML，并丢弃 `mem_mhz < 10000 || sm_mhz < 2000` 的轮次。
- **先查卡上有没有别人的进程**：测前 `nvidia-smi`；若不为 0 MiB，用 `Get-CimInstance Win32_Process` 看命令行确认归属再决定是否停，不要盲杀。
- **CRLF 污染**：子代理常把整文件转 CRLF；接收交付必查 `git diff --stat` 与 `grep -c $'\r'`，用 `.replace(b'\r\n', b'\n')` 归一化。

## 7. 续接须知

**1) 压缩后最小必读**：§1 基线/ABAB → §2 池账本（知道它过期） → §3 工作项表 → §4 日志最后 2 条 → §6 陷阱 → 本节。

**2) 产物血统**

| 文件（`build-hyv3-ab\apps\Release\`） | 内容 | SHA-256（前 16） |
|---|---|---|
| `ninfer-serve-r3.exe` | 基线 HEAD `1e4694534`（`+R`，禁止覆盖） | `ef6407c426a93952` |
| `ninfer-serve-d4b.exe` | D4b only | `f5fa0b6857382208` |
| `ninfer-serve-p1r1.exe` | D4b + P1fix + R1 | `d6398c71aab2c04e` |
| `ninfer-serve-qk1.exe` | + Q1 | `a4f4b4f97be5199e` |
| `ninfer-serve-q2.exe` | **+ Q2 = 当前最佳** | `1f884cdffe91bb4b` |

存档在 `docs\hy-mt3\data\bin\`（运行时复制回 `apps/Release`，否则 `0xC0000135` 缺 DLL）。

**3) 接手第一条命令**：`git status --short src/ third_party/ tests/`。**当前预期为空**：第六轮源码已在 `ce73f9472` 提交（20 files，`+866/−153`），ABAB harness 在 `1d1615b1a`，文档在 `0d3fbfb5a`，`.codebase-memory/` 已加入 `.gitignore`。工作树是干净的，不要用 `git checkout --` / `restore` / `reset` 清理历史；也不要为了“清理”而 reset 这些已提交的成果。

**4) 数据陷阱**：`probe-20261222-compactbw/samples.csv` 与 `summary.csv` 首批是降频废数据（单核 2278 µs vs 正常 ≈74 µs），只有时钟列 `mem_mhz ≥ 10000` 的轮次有效。ABAB 在 temp 0 下仍有 9–16/100 条长度不同，是不同 T 组合的归约差异；不要把它当回归，以 `ms/token` 与 completion 总量（阈 1%）判可用性。

**5) 构建成本**

| 改动 | 范围 | 成本 |
|---|---|---|
| `device_profiles.json` / device profile 条目（P1） | configure + 重编 builtin 表 1–2 TU | 分钟级 |
| `ggml_bridge.cu`（P2） | 单 TU 158 s + 重链 | **≈3 min** |
| `d128_attention.cu`（P3） | 该 TU + 测试 | 1–3 min |
| HYV3 Program/scheduler（P4） | `hyv3_core`/`program`/`scheduler` | 2–5 min（实测） |
| `mmq.cuh` / `mmq-load-tiles.cuh` | 全量 43 TU | **30–45 min**，本轮除非 P1 明确需要，否则不碰 |

**6) 已实测否证、不要重开**：compact 访存侧 V1/V2/V3；compact K1（smem occupancy）；d128 decode split 旋钮；D2 Q6_K J=8；D3 热/冷分桶；D1a `kGemvFlight`/launch bounds；D1b split-K/fused；`logits_tile_kernel` 调优；A1 全融合。详见第六轮收口报告 §3。

**7) 本轮判据**：P0 先 profile；P1 ≥5% prefill、P2 ≥20% 单核、P3 ≥10% 子核、P4 ≥0.5% wall；任何候选必须过五项验收和 5×100 ABAB，不得用 profile 份额乘算代替。

## 8. 工作树快照（2026-12-25 20:45）

P5 源码/测试/文档及本轮收口修改提交为 `feat(hyv3): add opt-in 64-token KV prefix cache`（基于 `3c161ab5a docs(hy-mt3): record committed round-6 baseline`）。提交范围：

- 已修改：`src/models/hyv3/program.{h,cpp}`、`src/runtime/engine/hyv3_core.cpp`、`src/serve/{generation_service,load_report,request_log,serve_options}.*`、`include/ninfer/{engine_options.h,observability/snapshot.h}`、`tests/models/hyv3/test_real_artifact.cpp`、`docs/hy-mt3/{handoff.md,product/hyv3.md}`、`docs/hy-mt3/reference/launch/start-ninfer-iq2.ps1`、`docs/hy-mt3/workload-suite/{README.md,scripts/abab.py,scripts/ninfer_suite.py}`。
- 未跟踪：第七轮 handoff 归档与收口报告两份。
- `docs/hy-mt3/data/**` 与 `docs/hy-mt3/workload-suite/runs/**` 仍按仓库约定忽略。
- 提交条件已满足：最终 `infer-serve.exe` 的 CLI-only 5×100 ABAB、BF16 服务端冒烟、`ninfer_hyv3_real_artifact_test`/`engine_real_test`/`weight_oracle_test` 均已通过；已提交为 `feat(hyv3): add opt-in 64-token KV prefix cache`。

第六轮已提交成果：`ce73f9472`（20 files，`+866/−153`）、`1d1615b1a`（ABAB harness）、`0d3fbfb5a`（第六轮归档/第七轮开轮，26 files，`+3060/−140`）、`05a2eeabc`（忽略 codebase-memory）。
