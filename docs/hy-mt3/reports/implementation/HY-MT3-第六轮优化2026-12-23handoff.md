# HY-MT3 第六轮优化交接文档（2026-12-22 起，已归档）

> 归档时间：2026-12-23 13:30 +08:00。本轮最终验收产物为 `build-hyv3-ab\apps\Release\ninfer-serve-q2.exe`（SHA-256 `1f884cdffe91bb4be91f47278a04e545b4feb27763c5299ea3f64082684c9663`，存档 `docs\hy-mt3\data\bin\serve-q2.exe`）。分段配对：r3→p1r1 wall −2.551%、p1r1→qk1 −0.899%、qk1→q2 −0.281%（decode −0.416%）；三项是独立配对，不可当作一次 r3→q2 配对相加。由[第七轮交接](../../handoff.md)接替，新计划见[第七轮优化计划（2026-12-23）](../../plans/HY-MT3-30B-A3B-第七轮优化计划-2026-12-23.md)。**本轮源码与文档已提交：`ce73f9472`（20 files）、`1d1615b1a`（ABAB harness）、`0d3fbfb5a`（文档）、`05a2eeabc`（.gitignore）；本文件 §8 是提交前的工作树快照，保留为历史。**
> 本轮目标：**在不设硬性百分比门槛的前提下最大化端到端速度**（100 条 12 路真实翻译回放的 wall，以及可归因的分段 kernel 时间）。任何收益必须由同机、同 artifact、同配置的配对测量证明；达不到就如实记为未达，不用折算值补足。
> 审批边界（用户 2026-12-22 明确）：**已批准非逐位数值路径**（D1b 类：允许改变浮点归约顺序与结果，需独立 FP32/FP64 oracle、代表形状、翻译质量抽检）；**已批准 P1 触碰 `third_party/`**（2026-12-23，仅限 IQ3_S padded `cp.async` 的 `mmq.cuh` / `mmq-load-tiles.cuh` 与 `ggml_bridge_mmq.cuh`，该改动要求比特级不变）。
> **验证范围收缩（用户 2026-12-23 明确）**：**本项目只对 HY-MT3 / HYV3 适配负责，其他模型族不再是验证对象**。含义：不再为 Qwen3.5/Flash-Next/Gemma4/Flint/Inkling/DeepSeek 安排 real-artifact 回归或跨族计时；共享算子的改动仍必须**编译通过**（构建合同不能破）且对 HYV3 **数值可证**，但**上游其他族的运行行为未被验证**，属已知且已接受的残留风险。
> 工作树处置（用户 2026-12-22 明确）：保留 `src/ops/linear/gguf/ggml_vec_q8_0.cu` 的未提交 D4b 候选并把它修好验证；在验收通过前不得在任何文档里写成"已验证/已交付"。
> 计划依据：本轮不再沿用[第五轮计划 v7](../../plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md)的 `≥3.0%` 验收；v7 及其 No-Go 结论保留为历史证据。
> 上一轮归档：[第五轮优化交接（2026-12-20）](../../reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md) · [本机极限评估会话（2026-12-22）](../../reports/review/HY-MT3-本机极限评估2026-12-22handoff.md)
> 评估报告：[本机硬件性能极限评估与下一步建议（2026-12-22）](../../reports/review/HY-MT3-本机硬件性能极限评估与下一步建议-2026-12-22.md) · 执行审计：[第五轮计划执行审计（2026-12-20）](../../reports/review/HY-MT3-第五轮优化计划执行审计-2026-12-20.md)

## 1. 基线与环境（复测前必须核对）

- **分支 / 基线**：`hymt3`，HEAD `1e4694534`。基线二进制 `build-hyv3-ab\apps\Release\ninfer-serve-r3.exe`，SHA-256 `EF6407C426A93952BE876A923AC2E771127EAA844A0C5EAA0B123CAA4382FC55`（已设 `+R`，禁止覆盖）。
- **模型**：`models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer`（`13,088,435,200` B，SHA-256 `9A01A0A6406D8FAE5E7A51BDB80D439CD0C153A79CC29F437555332CD1546423`）。
- **配置**：`docs\hy-mt3\workload-suite\configs\hyv3-real-12lane.ini`（`max-context 20480`、`max-concurrency 12`、`kv-capacity 31232`、`kv-dtype int8`、`prefill-chunk 2048`、`decode-rounds-per-prefill 1`、`expert-residency device`）。
- **硬件 / 工具链**：RTX 5070 Ti 16 GB（`sm_120a`，70 SM，48 MB L2，Driver `621.47`）、CUDA `13.3 V13.3.33`、VS2022（`build-hyv3-ab`）、`ncu 2025.1.1`、`nsys 2026.1.3`、Python `3.11`（`.venv-hyv3`）。
- **基线测量**：
  - `baseline-100-r1`（r3，无 profiler）：wall **`49.003 s`**，`stop=100 / failed=0`，`prompt 99557 / completion 31957`；counters `prefill 12.367 s` / `decode 36.619 s`（`n_decode 2891`）。
  - `nsys-r3-100`（r3，有 profiler，只用于归因）：wall `50.086 s`，`decode 37.421 s`（`n_decode 2890`）。
- **当前最佳（Q2 已验收）**：`build-hyv3-ab\apps\Release\ninfer-serve-q2.exe`，SHA-256 `1f884cdffe91bb4be91f47278a04e545b4feb27763c5299ea3f64082684c9663`（D4b + P1fix + R1 + Q1 + Q2；存档 `docs\hy-mt3\data\bin\serve-q2.exe` 同 SHA；`ninfer-serve.exe` 也是同一 SHA）。相对 qk1 的 5×100 配对见 §4「Q2 验收」：decode −0.416%（5/5，过 2σ）、wall −0.281%（5/5，但低于 wall 检出下限，弱确认）。上一代 `ninfer-serve-qk1.exe`（`a4f4b4f9…`，vs p1r1 wall −0.899%）保留为下一候选的对照备选。**后续任何新候选的 A 臂一律用 `ninfer-serve-q2.exe`，不要再跟 r3 / serve-d4b / p1r1 / qk1 比**；两边都记实际 SHA。
- **A/B 测量入口**：`docs\hy-mt3\workload-suite\scripts\abab.py`（仓库内，已验收；2026-12-23 已补 `all_stop` 与遥测汇总）。典型调用：
  ```
  .venv-hyv3\Scripts\python.exe -B -X utf8 docs\hy-mt3\workload-suite\scripts\abab.py \
    --server-a <当前最佳，现为 ninfer-serve-qk1.exe> --server-b <新.exe> \
    --source <workload.jsonl> --config <hyv3-real-12lane.ini> \
    --count 100 --concurrency 12 --temperature 0 --pairs 5 \
    --run-dir <data\verify-*\名字> --label <标签>
  ```
  它每轮独立启停 serve、自动交替 A/B 顺序，输出 `summary.json` / `summary.md`（含两边 SHA、逐对表、σ、token 对齐有效性）。

## 2. 本轮已核实的账本（2026-12-22 用 `nsys-r3-100/nsys.sqlite` 重算，作为选题依据）

分母说明：`graphed = 35,497.0 ms`（全部入图 kernel，即 decode 侧）；`eager = 12,508.2 ms`（prefill 侧）；合计 `48,005 ms` = profiled wall `50,086 ms` 的 **95.8%**。"占 wall"按 `49.003 s` 基线换算，仅用于排序，**不是可加收益**。

| 池 | kernel ms | 占入图 kernel | 占 wall |
|---|---:|---:|---:|
| `compact_expert_kernel`（up） | 9,402.6 | 26.49% | 19.2% |
| `compact_expert_down_3w_kernel` | 6,479.9 | 18.25% | 13.2% |
| **compact 合计** | **15,882.5** | **44.74%** | **32.4%** |
| `d128_attention`（decode） | 3,524.0 | 9.93% | 7.2% |
| `bf16_general_gemv_kernel` | 3,211.9 | 9.05% | 6.6% |
| `mul_mat_q` | 3,193.5 | 9.00% | 6.5% |
| `bf16_general_gemv_together_kernel` | 2,456.4 | 6.92% | 5.0% |
| `logits_kernel` | 1,169.8 | 3.30% | 2.4% |
| `rmsnorm_generic_kernel` | 1,118.6 | 3.15% | 2.3% |
| `jobs_kernel`（D4b，Q8_0 宽向量） | 1,070.2 | 3.02% | 2.2% |
| `prepare_qk_kernel` | 692.5 | 1.95% | 1.4% |
| `moe_sort_kernel` | 559.6 | 1.58% | 1.1% |
| `mul_mat_q_stream_k_fixup` | 454.5 | 1.28% | 0.9% |
| `route_kernel` | 389.4 | 1.10% | 0.8% |
| **prefill eager 合计** | **12,508.2** | — | 25.5% |
| ├ `moe_mul_mat_q`（IQ2_S/3_S/Q4_K/Q6_K） | 6,817.9 | — | 13.9% |
| ├ `mul_mat_q` | 2,092.0 | — | 4.3% |
| ├ `logits_tile_kernel` / `d128` / `weighted_rows` / `glu` | 679.7 / 621.5 / 529.0 / 259.6 | — | 1.4 / 1.3 / 1.1 / 0.5% |

两条由本表直接得出的判断：

1. **只有 compact 池单独够大**：池内净增益 ~9–10% 即约 3% wall；其余任何单池都需要不现实的池内增益。这也解释了为什么 D4b 即使局部 −28.8% 也只能折算 ~0.6% wall。
2. **decode 非核残差已有上界**：沿用归档数据即得 decode 侧 `37.421 − 35.497 ≈ 1.9 s`（占 wall 2.3–3.8%，含 profiler 开销），与 D5 探针 `0.20–0.25 ms/step`（约 0.6 s）同量级但偏大 2–3 倍。因此 D5 只保留为已知上界，**不再为其单开探针**。

## 3. 本轮工作项（按 ROI 排序）与判定口径

| 顺序 | 工作 | 池（占 wall） | 预期 | 状态 |
|---|---|---:|---|---|
| 1 | **D4b**：`Q8_0` 单遍 kernel 真正链接并调度 | 2.2% | 探针 −28.8% ⇒ 上限 ≈0.6% | **已合入；单项弱确认：wall −0.400% / decode −0.662%**（5/5 同向，但 2σ=0.513% > 0.400%） |
| 2 | **R1**：FP32 norm 权重的 d=2048 快路（原先进泛型回退） | `rmsnorm` 2.5–3.0%（每步 97 次 × 3.9 µs） | 微基准 0.48× ⇒ 推断 1.0–1.6% | **已合入组合；decode −2.139% 实测，wall 约 −1.62%（相位估计，非独立 A/B）**（非逐位） |
| 3 | **P1**：`IQ3_S` padded `cp.async`（已授权改 `third_party`） | prefill `IQ3_S` ≈3.0% | 同族先例 ⇒ 0.6–1.2% | **已合入组合；prefill −1.683% 实测，wall 约 −0.36%（相位估计，非独立 A/B）**（比特级） |
| 4 | **compact 访存侧**（占用率/预取/双缓冲） | 32.4% | 67% → 85% ⇒ 4–5% | **已否证**（已测变体均更慢或无增益，a44 单臂协议） |
| 5 | **compact 计算侧 K1**（每专家只解码一次） | 32.4% | ≤9.3% 池内 | **full/split 静态资源 No-Go（未计时）；down G=1（39 warps）未验证/未计时，不能称为整条路线已否证** |
| 6 | **D1b**：bf16 GEMV split-K | 11.6% | 原型 A/B ⇒ ≈1.7% | **已否证**：shared gate+up 0.820–0.997×、shared down 0.597–0.832×、Block0 down 0.876–1.010×；已归档并回退 |
| 7 | D5/WDDM 与 D128 prefill | ≤3.8% / 1.3% | 上界已知 | 挂起 |
| 8 | **Q1：`prepare_qk` 并行度**（按 `(token, head 组)` 拆 block，`HeadsPerBlock=6`，tokens ≤256 走拆分核、>256 原核） | `prepare_qk` 755.6 ms ≈ 1.5% | 上限 ≈0.9% | **已合入并验收：wall −0.899%（5/5 对，σ 0.248）、decode −1.335%、prefill +0.220%**；T=12 核 4.140→1.482 µs（0.358×），T=2048 保留原核 |
| 9 | **Q2：`route_kernel` + `moe_sort_kernel` 三段分派**（tokens ≤12 融合 384 线程；13–32 原 route + `moe_sort_kernel<256>`；>32 原 1024） | 两者合计 ≈1.9% | 上限 ≈0.5% | **已验收：decode −0.416%（5/5，过 2σ）、wall −0.281%（5/5，弱确认）；T=12 核 6.122→4.809 µs（−21.4%）、T=32 5.136（−16.5%）** |
| 10 | D5/WDDM（核间 gap）与 D128 prefill | ≤3.8% / 1.3% | 上界不确定 | **不做**：不是改核能解决的 |
| — | 已评估但不动：`d128_attention` 7.2%（split 旋钮已被第四轮探针否证）、`mul_mat_q<Q6_K,16>` 6.5%（带宽 60%，同类不可拧）、`logits_kernel`(router) 2.4%（L2 受限且归约树是逐位合同） | — | — | 见 §4 末尾条目 |

**判定口径（验收方执行）**，每个候选都要按顺序走完，缺一项即不算通过：

1. **kernel 级**：固定工作量、25 轮冷 L2 交错，报告 median/p10/p90、regs、`STACK`、occupancy、DRAM/L1；LM Head（`N=120832,K=2048`）作为非劣对照。
2. **真实分派**：产物符号存在（或 obj 中泛型为 `UNDEF`）+ `ncu` 几何 或 `nsys` 在真实 9–12 列路径观察到新核；D4b 的失败形态正是“测试全绿但跑旧核”，所以派发证据必需，但两条路径任一即可。
3. **数值**：逐位路径走 `0 diffs`；非逐位路径走 FP32/FP64 独立 oracle（给出 rel-L2、ULP 分布）+ 代表形状 + 24 条翻译质量抽检。
4. **端到端**：100 条 temp 0 ≥5× 配对 ABAB，报告 wall、prompt/completion token、finish reason、GPU 时钟。**两臂工作量必须对齐**（temp 0 下仍有 9–16/100 条长度或结束原因不同，来自不同 T 组合的归约差异）；除 wall 外同时给 `ms/token` 或等 token 子集对比，否则 0.6% 级结论不成立。
5. **构建成本**：记录本次实际重编 TU 数与 wall，禁止引用"约 26 分钟"估值。

## 4. 进度日志

- **2026-12-22 22:00（本轮启动：归档旧 handoff、建本轮 handoff、派发 D4b 集成修复）**
  - 归档两份旧 handoff：`handoff.md` → [reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md](../../reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md)；`handoff-本次会话-2026-12-22.md` → [reports/review/HY-MT3-本机极限评估2026-12-22handoff.md](../../reports/review/HY-MT3-本机极限评估2026-12-22handoff.md)；本文件接替为当前 handoff。
  - 完成第 2 节的账本重算（`compact` 44.74% / 32.4% wall；`jobs_kernel` 3.02% / 2.2% wall；kernel 覆盖 95.8% wall；decode 残差上界 ~1.9 s）。
  - 派发子代理执行 **D4b 集成修复**：补 `Q8_0` 显式特化声明（首选与 `PTQ1_0` 对称的 `ggml_bridge_vec_launch.cuh`）、实测重编成本、产物符号核验（`vec_launch<8>` 应为 `UNDEF`、产物应含 `q8_singlepass_k2048_kernel<9..12>`）、数值与 sanitizer 验证。验收由本会话执行。

- **2026-12-22 22:30（A/B harness 完成并验收）**
  - 新增 `docs/hy-mt3/workload-suite/scripts/abab.py`（复用 `ninfer_suite` 的 server/bench 管道），并写入 `workload-suite/README.md` §3.5。
  - 已修正旧脚本两处缺陷：只接受完整键名 `llamacpp:prompt_seconds_total` / `llamacpp:tokens_predicted_seconds_total`（缺失即报错，不再写 null）；`output_diffs` 改为明确的 token/finish 口径。
  - 验收证据：`py_compile` / `--help` / `--dry-run` 通过；用归档 `d4b-abab/a1..b5` 离线重算复现 wall 中位差 `-0.0527%`、decode 中位差 `+0.0005%`、σ=`0.1149%`（≈2σ 检出下限 `0.2298%`），与审计记录一致。
  - 已登记限制：不锁 GPU 时钟、warmup 未统一、不能比较输出文本、不能证明目标核被调度（仍需 `nsys`/符号）。

- **2026-12-22 22:40（compact 归因报告完成，附验收方裁决）**
  - 新增分析：[compact-expert-归因与候选假设（2026-12-22）](../../reports/analysis/compact-expert-归因与候选假设-2026-12-22.md)。结构发现已抽检成立（`ggml_bridge_compact.cuh:12/104/201/215-217/162,180`）；
    up 每次调用 `⌈c_e/2⌉` 解码次数、down 每 pair-iteration 两个 `__syncthreads` 均为源码可证。
  - **口径裁决（验收方）**：报告中指出的“`DRAM 10.5–15.3%` vs 分核实测 59–84%”冲突，按物理量判定**采信分核值**。理由：compact 两核每次调用对每个活跃专家只读一遍权重（一块一专家，**无单次内复用**），而相邻两次访问同一层之间要过 47 层 × ~44 MB ≈ 2.1 GB，远超 48 MB L2，
    因此 `3.68 GB/轮` 必走 DRAM；`3.68 GB ÷ 5.84 ms = 630 GB/s ≈ 70% 峰值`与 59–84% 的分核值一致。旧 Roofline 报告里的 `10.5–15.3%`（及其“12 路翻转为指令受限”的推论）**作为失效口径退役**，不再用于定性；其“L2 命中 64–67%”只可能由小表/sector 计数主导，不代表权重。
  - 待核项（不阻塞）：`dram__bytes_read/(active × 1,007,616)` 是否 ≈ 1.0，决定 `Siter≈52` 还是 `≈65`；这影响 up 的可重叠空间（约 1 µs vs 16 µs），不影响 down。
  - 由此得到的排序：compact 的可回收量是“字节项与现有时间的差”（理想 `−0.63 ms/轮 ≈ −1.5 s wall`，现实 `−0.9～−2.9 s`），
    而**字节数不可减**（改格式或改驻留才能减），所以杠杆是抬高访存并发（占用率 + 预取深度），不是再扫 T 或分桶。

- **2026-12-22 23:45（compact DRAM 口径终裁：推翻“指令受限”，改为 DRAM 受限并重排优先级）**
  - 读内核确认行/专家映射（`ggml_bridge_compact.cuh:12-95`）：`row = (blockIdx.x*4 + tid/32)*R`，`blockIdx.x=96` 刚好覆盖 768 行（`H=2` 时同时算 gate/up），`blockIdx.y` 是 `p.active[blockIdx.y]`。
    ⇒ **每个专家的权重只由一个 block 读，块间行不重叠**；块内 `for (start += T)` 会重读同一行切片，但那是 KB 级、由 L1/L2 吸收。所以单次调用的 DRAM 首触字节 = `active × 1,007,616 B`，无冗余可优化。
  - 归档 NCU 的 `8.1 MB`（`ncu-12lane-steady`，grid `(96,40)`）与 `19.22 MB`（`up-12lane`）都不是稳定值：它们在 9 个 replay pass 之间随 L2 是否被刷而漂移，**不能用来给这两个核定性**。
  - **决定性证据（时序，与计数器无关）**：冷 L2 的 `a44` 探针（`probe_r4_results.csv`，40 MB 必走 DRAM）`74.3 µs` vs 生产 `compact_expert_kernel<22>` 实测 `73.8 µs`——等同。所以生产每次调用同样搬 ~44 MB。
  - 结论：`up 44.3 MB/73.8 µs = 600 GB/s = 67%`、`IQ3_S down 29.7/49.6 = 599 GB/s = 67%`、`Q4_K down 38.9/51.4 = 757 GB/s = 84%`。
    字节底 `3.68 GB/轮 ÷ 896 GB/s = 4.11 ms` vs 现 `5.84 ms` ⇒ **可回收 1.73 ms/轮（理想）≈ 4.2 s ≈ 8.5% wall**；按 67→85% 的现实目标 ≈ **4–5% wall**。
  - 因此：分析报告 §7.1 里 “up 解码项 3.42 ms ≈ 现 3.47 ⇒ 只剩 −0.05 ms” 的结论**不成立**（它来自被劝阻的 α 拟合，而该拟合与字节项共变）；up 的可重叠空间应按字节底 `2.32 ms` 算，即 **~1.15 ms/轮**。
  - 优先级已按此重排：compact 提到 D1b 之前（见 §3 表）。仍需一次干净 NCU（`--cache-control all`）确认 `dram__bytes_read ≈ 44 MB/call`，但不阻塞探针。

- **2026-12-23 00:10（D4b 首轮记录：墙钟 −0.400% / decode −0.662%；后按 §3 降为弱确认）**
  - 子代理完成集成：`ggml_bridge_vec_launch.cuh` +6 行（与 `PTQ1_0` 对称的 Q8_0 显式特化声明，含“不得隐式实例化泛型”的注释）；候选 `ggml_vec_q8_0.cu` 代码未再修改，行尾已规范为 LF（`git diff --check` 干净）。
  - **真实构建成本（实测）**：全量目标 `wall 2228.5 s（37 min 8.5 s）`，重编 **24 个 TU**（`ggml_bridge.cu` + 21 个 `ggml_vec_*.cu` + 2 个包含该头的测试 TU）；单 TU ≈`158 s`。后来只改行尾的那次增量构建 = `178 s`（1 TU + 重链）。所以“26 分钟”估算偏乐观，真实共享头方案是 ~37 min。
  - **静态证据（我已独立复核）**：`ninfer-serve.exe` / `ninfer_tests.exe` 各含 **4 个** `q8_singlepass_k2048_kernel<9..12>`（修前 0）；`ggml_bridge.obj` 的 `vec_launch<8>` 已从 `SECT2C43` 已定义变为 **UNDEF**，`vec_launch<143>`（PTQ1_0）同为 UNDEF。⇒ 链接器只能取特化定义，根因已消除。
  - **数值/安全**（子代理跑，GPU 全程空闲）：`ninfer_linear_gguf_vector_rows_test` 46.5 s、`0 differ`（含 alone/dense、列 9/10/11/12/20/64、K≠2048 的回退臂）；`ninfer_hyv3_weight_oracle_test` PASS 12.2 s；`memcheck`/`initcheck` 均 `0 errors`。ncu 在同一测试里实际发起了 `<9>`×2、`<10>`、`<11>`、`<12>`，grid 与“每 warp 一行、每块 4 行”几何吻合（泛型 Rows=2 会是 9/128）——产品路径真的走到了候选。
  - **端到端验收（我跑的，`docs/hy-mt3/data/verify-20261222-r6/d4b-abab`，5×100 条 temp 0，用新 harness `abab.py`）**：
    A=`ninfer-serve-r3.exe`（`EF6407C4…`）vs B=`ninfer-serve.exe`（`E227B0C6…`，该次 D4b-only 构建）。
    - Δwall 逐对：`-0.161 / -0.379 / -0.857 / -0.540 / -0.400%`，**5/5 为负**，中位 **`-0.400%`**、均值 `-0.467%`、`σ=0.257%`。
    - Δdecode：`-0.333 / -0.574 / -1.204 / -0.987 / -0.662%`，中位 **`-0.662%`**。
    - Δprefill：`+0.361 / +0.197 / +0.226 / +0.803 / +0.358%`，中位 `+0.358%`（见下方未解释项）。
    - 有效性：两臂各 `500/500`、`stop=500`、`failed=0`；completion 总量 A=`159813` / B=`159800`（`-0.008%`，阈 1%，通过）；`ms/token` 中位 A `1.548` → B `1.540`（`-0.415%`）。
    - **与预测一致**：`-0.662%` decode ≈ base decode `36.8 s × 0.66% = 0.24 s`，预测省下 `1.07 s × 28.8% = 0.30 s`，同量级；而“未调度”会预测 **0**。
  - **未解释项（保留不回退）**：prefill 中位 `+0.358%`（~45 ms）。K/V 的 Q8_0 宽向量路径只在 decode 的 9–12 列出现，理论上不应影响 prefill；但 5/5 对同为正值。不排除是首轮副作用或环境漂移（A 臂 prefill 区间 `12.555–12.650`、B 臂 `12.621–12.695` 几乎不重叠）。**未单独归因**，下次测其他候选时顺手复看。
  - **验收结论：D4b 当时按局部改进收口（`-0.4%` wall）；后续按 §3 降为弱确认**。**未做**：真实服务路径的 `nsys` 逐核时间（我的两次尝试都把 nsys 包装写成了前台阻塞，已放弃；产品分派由“符号+UNDEF+ncu 几何+定量墙钟匹配”四条共同证明）。这是本项的已知验证缺口，不影响结论。

- **2026-12-23 00:40（D1b 与 P1 开工；验证范围收缩到 HY-MT3）**
  - 用户批准 **P1 触碰 `third_party/`**，并把项目范围收缩为“只对 HY-MT3/HYV3 负责，其他模型族不作为验证对象”；两条都已写入本文件头部的审批边界。
  - D1b：派发实现任务（split-K + 独立 fixup，不改数据流；只对“块数填不满两波”的形态启用，LM Head 与 T≤8 保持原核；FP64 oracle 误差表 + HYV3 oracle 必须过；**计时留待干净窗口**）。
  - P1：派发探针任务（先读先例 `3309ba468` 的 padded-96 `cp.async`，在独立探针里做 IQ3_S 的 padded 112/128 B staging，要求与现状 loader **逐位一致**并覆盖 110 B 尾部/末行/非整除/对齐边界；**产品化与构建留待干净窗口**）。
  - compact 带宽探针已在 boost 时钟下重测（`sm 3105 / mem 14301 MHz`、`100%` 占用），旧降频数据待其自己覆盖。

- **2026-12-23 00:53（P1 第一段完成：span 必须 128 B，`J=128` occupancy 不变）**
  - 产物：`docs/hy-mt3/data/probe-20261223-iq3s/`（`probe_iq3s_async.cu`、`build.cmd`、`report.md`、`correctness/memcheck/racecheck/build.log`）。**产品代码与 `third_party` 均未改动**。
  - **结论一（修正了原计划的 112 B）**：`block_iq3_s` = 110 B、`110 mod 16 = 14`，最小可行 span = `110+14 = 124` → 16 B 倍数只能是 **128 B**。112 B 仅覆盖 `delta≤2`，**真实 HYV3 down 的 75% 块不满足**；112 B 负对照实测 **7,742,212 diffs**。另外 HYV3 `row_bytes = 3×110 = 330`、`330 mod 16 = 10 ≠ 0`，所以**不能**照抄 IQ2_S 的单一偏移公式（IQ2_S 靠 `row_bytes%16==0` 才能用 `kbx0*82`），必须按行内全局块号算 `delta_i = ((kbx0 + i*stride)*110) & 15`。
  - **结论二（占用率，决定“是否白拿”）**：本机 `sharedMemPerBlockOptin = 101,376 B`（99 KiB）、`sharedMemPerMultiprocessor = 102,400 B`（100 KiB）、70 SM。`J=128` base（无 async）**57,856 B ⇒ 已是 1 block/SM**，async 候选 **94,720 B ⇒ 仍 1 block/SM，occupancy 不变**，余量 6,656 B（所以 LUT 的 2 KB 已计入 `mmq_get_nbytes_shared`，不得再加 per-tile smem）。**`J=64` 则从 2 → 1 block/SM**（48,384 → 76,032），它占 IQ3_S 池 6.6%（26.9/406.1 ms），是必须单独计时的退化风险。
  - **结论三（数值与安全）**：真实 HYV3 down 几何（`E=128`、2048×768、`k=768`、stride 3、6,144 tile），`J=128`/`J=64` 各 **56,623,104 int、0 diffs**；汇总 128 B 边界用例 **113,826,816 int、0 diffs**；`memcheck` 0 errors、`racecheck` 0 errors/0 warnings、探针核 0 stack/0 spill。
  - **尾行边界**：最后一块 block 786431 的 `delta=2`，128 B 名义 span 会越出 16 B；候选按块尾收缩为 `chunks = ceil((delta+110)/16)` = 7 chunks（112 B），**0 B past**。产品 async 路径因 `rows % I == 0` 使总块数 ≡0 (mod 8)，尾块 `delta` 只会是 2，不会出现 4..14 的越读情形。
  - 未做（已计划给验收方）：整核/loader 时序；产品化与构建。**`--timing` 只测 loader/staging、不含 MMA，不能当整核加速比**；IQ2_S/Q4_K 的 36–40% 未计入 P1 预期。

- **2026-12-23 01:10（P1 补丁清单完成；裁决 `J=64` 不启用 async；重编成本改为 43 TU）**
  - `docs/hy-mt3/data/probe-20261223-iq3s/patch-plan.md`：逐文件逐锚点的完整目标代码块（`mmq.cuh`、`mmq-load-tiles.cuh`、`ggml_bridge_mmq.cuh`、`README.ninfer.md`），尚未应用。
  - **裁决（验收方）：`J=64` 不启用 async**，只保留 `J=128`。理由：`J=64` 的 occupancy 从 2 → 1 是确定代价，而它在 profile 里只占 **26.9 ms（≈0.64% prefill）**；开关就是现有的 `ggml_cuda_mmq_async_tiles_supported(type, J, fallback)`，对 `IQ3_S` 返 `J == 128` 即可，不改配置表、不会模板爆炸，反而少实例化 J=16/32/64 的 async 核。
  - **实现陷阱（已写入清单）**：`mmq.cuh` 里有**两处** `ggml_cuda_mmq_stage_tile_x` 调用（初始 staging 与循环内下一 tile staging，约 1109 行），两处都必须补 `tile_x_max_i`；另外 `async_tiles_supported` 与其在两个 `run` lambda 的 `if constexpr` 守卫**必须一起改**，只改前者会让 `J=64` 的 async 模板在编译期触发 `mul_mat_q_process_tile` 的 `static_assert`。
  - **重编成本被高估过一次，现按 include 依赖核定**：改 `mmq.cuh` 会重编 **43 个 .cu**（`ggml_bridge.cu` + 20 个 `ggml_mmq_*.cu` + 21 个 `ggml_vec_*.cu` + `ggml_fattn.cu`），不是当初写的“20 个小 TU ≈112 s”；而 compact 产品化只触发 `ggml_bridge.cu` + 1 个 test TU（**≈3 min**），所以 **compact 不必与 P1 合批**。

- **2026-12-23 01:12（compact 探针初步数据：全部“占用率/预取”变体为负，H1 面临 No-Go）**
  - 探针已在 boost 时钟下载得有效数据（`sm 3075 / mem 14301 MHz`、`gpu_util 100%`、每轮 `do_flush()` 刷 L2）。基准臂与生产基本对得上：
    `up` 探针 base **78.2–80.0 µs**（565 GB/s / 63%）vs 生产 73.8 µs；`IQ3_S down` 探针 base **54.4–57.2 µs**（519–547 GB/s / 58–61%）vs 生产 49.6 µs（生产 down 是 `_3w` 三路，探针是单核模型，15% 差值待解释）。
  - **`up`（主要池）：无一变体变快** —— `v1_n10` 114.6（+43%，stack 80）、`v1_n12` 176.5（+120%，stack 136）、`v2_qssg` 86.3（+10.6%，regs 80）、`v2_full` 90.4（+15%，regs 120）。
  - **`IQ3_S down`：`v1_n12` 54.5（−4.8%）是唯一非正结果**，但其 p90 74.5 vs base 72.6，且在探针 base 已比生产慢 15% 的前提下不足以称为增益；`v1_n16` +14%、`v2_pref` +27%、`v3_dbuf` +40% 均更差。
  - 含义（初步，待 E 最终报告确认）：**“抬高访存并发”这条杠杆在本机不成立**——加在飞行中的工作只会增加寄存器/stack 溢出与 DRAM 行局部性损失。原先的“67% → 85% ⇒ 4–5% wall”预期因此**大概率作废**，不再作为排序依据；compact 若要继续，只能靠**结构性不同**的机制（如把“一块一专家”改为更少的块读更长的连续串以获得 DRAM 行局部性），而不是旋钮级参数。

- **2026-12-23 01:35（D1b 第一阶段完成；清理 CRLF 事故；发现构建不可复现；建立二进制血统）**
  - **D1b 实现完成**（仅 split-K，不做 SwiGLU/residual 融合），改动 8 个文件 + 新增 `bf16_general_split.h`：`bf16_general.cuh`（`bf16_general_gemv_split_kernel` / `.._split_fixup_kernel` / `GemvSplitProducts`）、`bf16_general.cu`（wave/occupancy 查询、split 数选择、门控、workspace）、`bf16_dispatch.{h,cpp}`、`bf16_vector.h`、`linear.cpp`、`tests/ops/linear/test_bf16_a16.cpp`。
  - **门控**：`blocks = ceil(N / kGemvWarps)`、`admits = blocks < 2*SM*original_blocks_per_sm`（本机阈值 **280**）、`takes = 9<=T<=16 && admits && workspace` ⇒ LM Head（15004 块）永远走原核，T≤8 不变。
    实测选中的三个形状：shared gate+up（96 块 → split 2）、shared down（256 → split 3）、Block0 down（256 → split 3）。
    **与任务描述的偏差（重要）**：Block0 gate+up 在本仓库其实是 `6912×2 = 1728` 块（约 12.3 波），**不是 1.37 波**，因此按门控**不进生产 split**；探针只能强制评估它。所以 D1b 的预估收益应只按三个被接纳的形状算，不能把 Block0 gate+up 算在内。
  - **资源**：split 核 `80 regs / 0 stack / 0 spill / 0 smem`、`__launch_bounds__(256,3)` ⇒ 3 CTA/SM（原核 `126 regs / 2 CTA/SM`）；fixup `48 regs`。
  - **误差（FP64 oracle，T=9..16）**：split rel-L2/原核 rel-L2 的 **最大 ratio ≤ 1.000**（即不比原核差），BF16 最大 ULP **0.35**，FP32 shared down 最大 ULP **0.69**。测试：`test_bf16_a16` OK（23.7 s）、`hyv3_weight_oracle` PASS（12.8 s）、`hyv3_real_artifact` PASS（17.7 s）。
  - **构建成本实测：58.8 s、4 个源 TU**（`bf16_general.cu`、`bf16_dispatch.cpp`、`linear.cpp`、`test_bf16_a16.cpp`），未触及 `ggml_bridge.cu`。
  - **事故：行尾被写成 CRLF**。该子代理把 `linear.cpp`（389/389 行）、`bf16_dispatch.cpp`（87/87）、`bf16_dispatch.h`（32/32）整文件转为 CRLF，制造了 766 行噪声 diff（真实改动只有 38 行）。**验收方已修为 LF**，现在 diff 为 `7 files, +690/−28`，`git diff --check` 干净。教训：共享代码改动交付前必须看 `git diff --stat` 是否与语义改动量相当。
  - **发现：本机构建不可复现（MSVC 链接期时间戳）**。把 D1b 改动 stash 后重建出的 D4b-only 产物 SHA 为 `f5fa0b68…`，**不等于**验收记录里的 `E227B0C6…`；同理 LF 重建的 D1b 产物也不等于第一次构建的 `abd94b85…`。因此**“SHA 相等”不能用作重建验证**，也**不应在文档里要求别人复现某个 SHA**；ABAB 只需记录实际使用的二进制 SHA。替代证据：符号存在性（见下）。
  - **二进制血统（存在 `docs/hy-mt3/data/bin/`，后续 ABAB 直接引用）**：
    | 文件 | 状态 | SHA-256（前 12） | 验证 |
    |---|---|---|---|
    | `serve-d4b.exe` | D4b only | `f5fa0b685738` | split-K 符号**不存在** ✓、`q8_singlepass` 存在 ✓ |
    | `serve-d1b.exe` | D4b+D1b（LF 源码） | `542263702f87` | split-K 符号存在 ✓、`q8_singlepass` 存在 ✓ |
    | `serve-d1b-crlf.exe` | 首次 D1b 构建（CRLF 源码），仅作回退 | `abd94b851251` | 同上 |
    重建脚本与日志：`docs/hy-mt3/data/bin/rebuild_bisect.sh` / `rebuild_bisect.log`。
  - **P1 第二段已开工**（应用补丁 + 进 43 TU 构建），完成后停，不自行计时。

- **2026-12-23 02:45（P1 产品化完成与验收方逐行复核；两处验证缺口待补）**
  - 改动 4 文件 `+88/−22`（全 LF、`git diff --check` 干净）：`mmq.cuh`（`async_row_bytes(IQ3_S)=128`、只放行 16 B copy word、`async_tiles_supported(IQ3_S)` 仅 `J==128`、两处 `stage_tile_x` 传 `tile_x_max_i`、尾行 clamp、2 KB `iq3s_grid` SMEM LUT 并计入 `mmq_get_nbytes_shared`）、`mmq-load-tiles.cuh`（`.._iq3_s_impl<..., raw_padded>`）、`ggml_bridge_mmq.cuh`（两个 key、`async_copy_width<IQ3_S>` 只要求 `base%16==0`、两个 `run` lambda 的守卫）、`README.ninfer.md`（`NInfer:` 登记）。
  - **构建实测 1838 s（30m38s）**，实际重编 **46 个 CUDA TU**（`ninfer_ggml_quants` 43 = 20 mmq + 21 vec + fattn + bridge；测试 3 = cooperative/mmq_store/moe_compact），与预核的 43 一致。`ggml_bridge.cu` 确实重编。
  - 测试：`ninfer_linear_gguf_*` 相关 ctest **9/9 passed**；`hyv3_weight_oracle` PASS；`memcheck` 在 weight oracle 与真实引擎 3015-token prefill 各 **0 errors**；`ncu` 确认 `moe_mul_mat_q<21,128,16>` 真发射（grid `(16,256)`、dynamic SMEM **94,720 B**、253 regs、achieved occupancy 16.62%），且符号表只有 `<21,64,0>`、无 `<21,64,16>`（J=64 保持同步）。
  - **验收方逐行复核（结论：几何正确）**：`tile_x_max_i = nrows_x - it*I - 1` 是“最后有效行下标”，所以满 tile 也有 `i_max = I−1 < I`，**尾行 clamp 会触发**（我最初担心的“满 tile 不 clamp”不成立）；clamp 的 `ceil((delta+bs)/16)` 对 delta=2/0/14 分别给 7/7/8 chunks，恰好覆盖 `[delta, delta+110)`；loader 的 `(row_block*110)&15` 依赖**全局 base 16 B 对齐**，而这正是 `async_copy_width<IQ3_S>` 的放行条件，两侧一致。
  - **验证缺口 1（必须补）**：**没有产品路径的 async-vs-sync 数值 A/B**。weight oracle 的 IQ3_S 形状未到 J=128，`mmq_store_test` 的 async 对照列表也不含 IQ3_S，所以“比特级不变”目前只靠 Phase 1 的探针（实现与产品同构但不是产品代码）。→ **用 ABAB 的 temp 0 输出恒等性补**：P1 若真比特级不变，`serve-d1b` 与 `serve-p1` 的输出应 token 完全一致；出现任何差异即视为未过。
  - **验证缺口 2**：越界风险集中在“整个权重 bank 的最后一行”（block 786431、delta=2）。现有 memcheck 的 3015-token prefill 已走到 J=128 且 2048 tokens×top-8/128 专家 ≈ 128 pairs 意味着几乎所有专家都被路由（包括最后一个），所以覆盖度尚可，但**未定向构造**。
  - **预期修正**：子代理自己把预期降到 **kernel 25–35% ⇒ prefill 2.4–3.4% ⇒ wall 0.6–0.9%**（原为 0.6–1.2%）；且只对 J=128 生效，短 prompt/tail chunk（如 3015 tokens 的第二块 967）走 J=64 同步，不受益。
  - 二进制存档：`docs/hy-mt3/data/bin/serve-p1.exe` = `71f524cd`（D4b+D1b+P1）。

- **2026-12-23 03:20（D1b 判 No-Go 并回退；P1 端到端验收失败，根因定位为行相位 bug）**
  - **D1b 计时探针结果 = 决定性 No-Go**（`probe_bf16_splitk.exe`，T=9..16、15 轮×40 次、冷权重循环）：
    `shared gate+up` speedup **0.82–0.90×**、`shared down` **0.60–0.76×**、`Block0 down` **0.88–0.95×**（只有未被门控接纳的 `Block0 gate+up` 在 T=10/16 上 1.09/1.03×）。即 split-K 在被接纳的全部形状上**更慢**。
    因此：D1b 实现与数值都对（ULP ≤0.35、oracle PASS），但**性能假设失败**；不再花 25 min 做 ABAB。
  - D1b 处置：补丁归档为 `docs/hy-mt3/data/probe-20261223-d1b/archive/d1b-splitk.patch`（957 行）+ `bf16_general_split.h`，然后**从工作树与产物中回退**（`git checkout` 只碰它自己的 7 个文件 + 删新增头）；重建 41 s；`bf16_general_gemv_split_kernel` 符号数 **0** ✓。
  - **P1 端到端验收失败（数值损坏）**。ABAB `verify-20261223-p1/p1-abab-r3`（A=`serve-d4b` vs B=`serve-p1`，5×100 条 temp 0）：
    A completion **31,942**、全 `stop`、单条 15–494；B completion **91,427**、**86/100 条撞 1024 上限**（`finish_reason=length`）、99/100 条长度不同；
    Δwall `+118%`、Δdecode `+163%`、Δprefill `−17.5%`。**结论：P1 产品路径错，不是波动。**
    注：`memcheck` 0 errors、`ncu` 发射正常、探针逐位 0 diffs —— 三个“绿”加起来仍然漏掉了这个错，"产品路径 async-vs-sync 数值 A/B" 这个缺口正好就是它。
  - **根因（验收方定位、待子代理复核）**：padded loader 的 `stride` 参数在**异步路径里是 smem 行步长**（`blocks_per_iter`），而它的行相位公式 `(kbx0 + i*stride)*110 & 15` 需要的是**全局行步长** `stride_row_x = row_bytes/110`。
    HYV3 `IQ3_S down` 的 `row_bytes = 3×110 = 330` ⇒ 真实步长 **3**，而 `blocks_per_iter = MMQ_ITER_K/qk = 256/256 = 1`；`330 mod 16 = 10` 使每行相位漂移 +10 B，于是每行都从错误偏移取块。
    探针之所以 0 diffs 是因为它给 padded loader 传的是 `stride=3`（真实行步长），恰好对上；IQ2_S 没这个问题是因为其 `row_bytes % 16 == 0`（每行相位相同，单一偏移公式成立）。
  - 已派回子代理：**先写会在当前代码上失败的产品级回归测试**（真实 IQ3_S 形状 `K=768`/`row_bytes=330`/`rows≥128`/`J=128`，async vs sync 逐位比较），再修 delta，再重建（46 TU，30–45 min），然后停。
  - 此时已知有效：`serve-d4b.exe`（D4b only）是**当前唯一无回归的产物**；`serve-p1.exe` 与 `serve-p1-clean.exe` 均含此 bug，**不得引用为可交付**。

- **2026-12-23 04:05（compact K1 也判 No-Go：冗余真实但 smem 毁掉 occupancy）**
  - 探针（`docs/hy-mt3/data/probe-20261223-compactk1/`，base = 生产模板原文）：**`⌈c_e/2⌉` 重复解码确实存在**且源码可证（up 在 `ggml_bridge_compact.cuh:61-63` 的 pair 循环体内、down 在 `:153-155`）；真实路由 `Σ⌈c_e/2⌉` = 54/59/69，可去冗余 **63.0%/25.4%/13.0%**（a20/a44/a60）。
  - K1 实现了“每专家只解码一次、存 1.25 B/value 的 slice 后对全部 T 组复用”，**102 条对比（17 场景 × 3 核 × 2 变体）逐位 0 diffs**、memcheck 0 errors、62–72 regs 无 spill。**数值上完全可行。**
  - **但 occupancy 被杀**（`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测）：本卡 `smem/SM = 102,400 B`（消费级 Blackwell 100 KiB，非数据中心 228 KiB）。decoded slice 是 IQ2_S 存储的 **3.90×**；`up` 基线 8 块/SM = **32 warps**，K1 full 需 40,960 B ⇒ **2 块/SM = 8 warps**，K1 split 也有 20,480 B ⇒ 4 块 = 16 warps；`iq3` 基线 33 warps → K1 split 24 warps。
  - 而归档的同几何证据：`up` 32→24 warps 已 **+10.6%**、down 33→18 warps 已 **+20.6%**。K1 的收益上限（up ≤9.2%、IQ3_S ≤9.3%、Q4_K ≈3.7%，合计 ≤0.47–0.50 ms/轮）**小于其占用率代价** ⇒ 不落产品。
  - 子代理自己标出的最大前提风险也值得记下：“**重复解码是时间**”本身未被证明（T=4 减半解码仅 a24 −3%）；若解码与 DRAM 已充分重叠，K1 实际收益趋近 0。
  - **compact 线到此终结**：访存侧（占用率/预取/双缓冲）与计算侧（decode-once）两侧均被实测/实测算否证。该池的 63–74% peak 就是本卡此核的实际上限，**字节数不可减、指令数也减不动**。

- **2026-12-23 04:10（P1 修复完成；R1 实现完成；合并 ABAB = wall −2.054%，5/5 对为负）**
  - **P1 修复**：新增只用于 padded 相位的 `phase_stride` 参数（`row_block = kbx0 + i*(raw_padded ? phase_stride : stride)`），异步 IQ3_S 调用传入真实全局行步长 `stride_row_x`；同步 wrapper 与 IQ2_S 均未改。
    **回归测试 `compare_iq3s_hyv3_async()` 新增在 `tests/ops/linear/test_gguf_mmq_store.cu`**（真实几何 `rows=2048`/`K=768`/`row_bytes=330`/`experts=128`/`pairs=16384`/`J=128`/`async=16`，逐字节比较整个 MoE 输出面）：
    修前 = `the MoE plane differs between the compiled and async routes`（退出码 1），修后 = `OK ... copy=16`（退出码 0）。**这就是防止同类静默复发的守门人。**
    构建：两次合计 **1919 s**（第一次 1689 s / 51 TU 后在 `rmsnorm.cu` 失败，第二次 230 s / 5 TU，exit 0）；`ctest -R "^ninfer_linear_gguf_"` **9/9 passed**；`hyv3_weight_oracle` PASS；memcheck **0 errors**。
  - **R1 实现**：`rmsnorm.cuh` 新增 `RmsGainPairPtr<Weight>`/`rmsnorm_gain_pair<Weight>`，d2048 核模板化 `Weight`（BF16 读 `__nv_bfloat162`、FP32 读 `float2`）；launcher 的 FP32 权重分支在 `Plain && aligned2 && d==2048 && 权重地址 8B 对齐` 时走 `rmsnorm_d2048_bf16x2_kernel<Plain, float>`（512 线程、同 CTA、**同归约树**），其余几何仍留泛型。
    **FP64 oracle**（14 个行数 + 近零输入）：快路与泛型 rel-L2 四位有效数字**完全相同**（均 1.66e-3）、最大 ULP 同为 0–1，快路相对泛型逐元素差 **≤1 个 BF16 ULP**（未变差）。`ptxas`：d2048 bf16/float 均 **19 regs**、3 CTA/SM 不变。
    微基准（CUDA Graph 64 连发，D=2048）：`rows=12` 泛型 2.582 µs → **fp32 快路 1.239 µs**（0.48×）；`rows=2048` 12.965 → 8.419 µs。
  - **合并 ABAB（验收方跑，`verify-20261223-p1r1/abab`，5×100 条 temp 0）**：A=`serve-d4b`（`f5fa0b68…`） vs B=`serve-p1r1`（`d6398c71…`，P1fix+R1），harness 判 **结论可用=是**。
    | 指标 | 逐对 | 中位 |
    |---|---|---|
    | Δwall % | −1.898 / −2.054 / −2.008 / −2.206 / −2.062 | **−2.054%** |
    | Δdecode % | −1.994 / −2.139 / −2.039 / −2.386 / −2.329 | **−2.139%** |
    | Δprefill % | −1.619 / −1.819 / −1.926 / −1.683 / −1.290 | **−1.683%** |
    | Δcompletion | −5 / 0 / +37 / −11 / −9 | 总量 +12/~159,800 = **+0.008%** |
    两臂均 500/500 `stop`、`failed=0`；`ms/token` decode 由 1.137 → 1.113。
  - **相位归因（估计值，不是独立 A/B）**：P1 只改 prefill（decode 的 J=64 走同步）；R1 同时影响 decode 与 prefill——profile 有 10,573 次 eager RMSNorm、合计 95.375 ms，按快路比例估算 prefill 约省 34 ms ≈ 0.07pp wall，而不是 2 ms。按实测阶段分解，**P1 约 wall −0.36%**、**R1 约 wall −1.62%**；两者相加约 −1.98%，与组合实测 −2.054% 同量级。正式分项需 P1-only / R1-only ABAB，当前只发布组合值 −2.054%。
  - **又一次事故：行尾 CRLF + 跳子代理跨文件干扰**。`rmsnorm.cu`（320/320）与 `rmsnorm.cuh`（375/375）被整文件转成 CRLF，制造 700 行噪声 diff，验收方已规范化为 LF（真实改动 `+26/−4` 与 `+15`）。另外 P1 的构建在 R1 正在编辑的 `rmsnorm.cu` 处失败，P1 子代理自行补了 3 个 cast 才解开构建——**这是我不该让两个子代理共用一个构建林的代价**；现已确认那 3 个 cast 是 R1 自己漏写且必需的，形态正确。

  - **24 条翻译质量抽检（R1 是非逐位改动，这是它的质量门）**：`docs/hy-mt3/data/bin/quality24.py`，两臂各跑同一批 24 条真实请求（temp 0、max_tokens 512），结果存在 `verify-20261223-p1r1/quality/quality-24.json`；脚本已补逐条相似度，并另存只读派生 `quality-24-comparison.json`。
    - 文本完全一致仅 **1/24**；**相似度 median 0.9704、min 0.9248、p10 0.9400**；completion token 总量 7869 → 7843（−0.33%）。
    - **`reasoning` 与 `finish_reason` 24/24 完全一致**，无截断、无空洞。
    - 逐处差异均为**近义替换/语序**（如 瞪→睁、下→招、窜→掠），不是语义崩坏；与 FP64 oracle “rel-L2 相同、ULP ≤1” 的结论一致。
    - **因此必须明确记下副作用：输出不再逐位可复现**。若某场景要求同一输入给出完全相同的译文（回归对照/审计），R1 会破坏这个性质；反之它是可接受的。

- **2026-12-23 04:35（累计验收：r3 基线 → 当前 = wall −2.551%，5/5 对全负）**
  - `verify-20261223-p1r1/abab-cumulative`（A=`ninfer-serve-r3.exe` `ef6407c4…`，B=`ninfer-serve-p1r1.exe` `d6398c71…`，5×100 条 temp 0）：
    | 指标 | 中位 | σ | min ~ max |
    |---|---:|---:|---|
    | Δwall % | **−2.551** | 0.070 | −2.617 ~ −2.425 |
    | Δdecode % | **−2.816** | 0.078 | −2.913 ~ −2.700 |
    | Δprefill % | −1.747 | 0.198 | −2.050 ~ −1.546 |
    | Δwall ms/token % | −2.468 | 0.074 | −2.583 ~ −2.407 |
    | Δcompletion % | −0.053 | 0.044 | −0.085 ~ +0.025 |
    两臂各 500/500 `stop`、`failed=0`；harness 判 **结论可用=是**。绝对量：A wall 49.28–49.40 s → B 48.03–48.14 s（**每 100 条回放省 ~1.25 s**）。
  - **可加性验证通过**：D4b decode −0.662% + R1 −2.139%（实测 vs d4b） = −2.80%，与累计 decode **−2.816%** 几乎重合；wall 方面 −0.400 + −2.054 = −2.45% vs 实测 −2.551%。
  - **本轮净成果：wall −2.551%，decode −2.816%，全部 5/5 对为负，无可加性异常。**

- **2026-12-23 05:05（剩余池子逐项排查：`d128_attention` 的 split 旋钮已被否证，选定 Q1/Q2）**
  - 用归档 nsys 把“未开工”的每项拆到几何层面（均来自 `nsys-r3-100`）：
    | 核 | 总 ms | n | avg | 几何 |
    |---|---:|---:|---:|---|
    | `d128_attention<1,…>` | 3,527.2 | 134,832 | 26.16 µs | `grid=(1,320,12)`、32 线程 |
    | `mul_mat_q<Q6_K,16>` | 3,199.6 | 251,328 | 12.73 µs | `grid=(70,1,1)`、256 线程 |
    | `logits_kernel`（MoE router） | 1,174.4 | 139,214 | 8.44 µs | `grid=(128,12)`、128 线程 |
    | `prepare_qk_kernel` | 755.6 | 146,784 | 5.15 µs | **`grid=(12,1,1)`、128 线程（4 warp）处理 36 行** |
    | `moe_sort_kernel` | 604.9 | 143,726 | 4.21 µs | **`grid=(1,1,1)`、1024 线程（单块）** |
    | `route_kernel` | 407.5 | 143,726 | 2.84 µs | `grid=(12,1,1)`、32 线程 |
    | `d128_reduce` | 262.4 | 139,296 | 1.88 µs | — |
  - **`d128_attention` 的“过分割”假设被归档数据否掉**（重要，勿重开）：`grid.y = 320 = 4 KV head × 80 split`，而 `80 = 20480 max-context / 256 SegmentKeys`，所以短上下文下约 97% 的 split 是空的。但第四轮探针 `probe_r4_d128.exe` 的 Sweep 3（`env=20480, vis=1450`）已扫过：B=12 时 base（80 splits）38.05 µs、`1w_s128`（160 splits）37.95 µs（−0.25%）、`1w_s64` 45.22（+18.8%）；而“紧信封”（6 splits）B=12 下 37.44 µs 与“松信封”38.05 µs 几乎相同。⇒ **12 路并发下 split 数不是成本，瓶颈是分页 int8 KV 的 gather（≈330 GB/s）**。
  - `mul_mat_q<Q6_K,16>` 每次 12.73 µs、87 次/步，按权重读取量估算 ≈540 GB/s（≈60% 峰值）——与 compact 同类，旋钮已被否证，预期低。
  - `logits_kernel` 是 MoE router：每次读 1 MB 路由矩阵但被 12 个 token 各读一遍，1,536 个小 block；代码里明确“Preserve the original stride-halving FP32 reduction tree”（`moe_ops.cu:108`）——那是逐位合同，改动风险高、上限 0.4%。
  - **选定下一批**：**Q1 = `prepare_qk` 并行度**（与 R1 同型：`gridX=12` 只用 12/70 SM，且每块 4 warp 串 9 轮 36 行；拆 (token, head 组) 可保逐位，因为每行仍由同一 warp 同一棵 shfl 树求和）；**Q2 = route+moe_sort 融合**（`moe_sort` 是单块核，最丑；融合可省一次启动与一次全局往返）。
  - Q1 已派子代理（`01a2a085`）；Q2 等构建树空出后再派。

- **2026-12-23 09:35（Q1 子代理无产出、已停；交接完成）**
  - Q1（`prepare_qk` 并行度）的子代理跑了约 4.5 小时，`data/probe-20261223-qk1/` 一直不存在，`src/models/hyv3/qk_ops.cu` **零改动**，已主动停掉。**下个窗口需重派**，任务描述见 `data/handoff/next-window-prompt.md`（已包含全部几何事实与硬约束，不依赖会话上下文）。
  - 下窗口提示词已落盘：`docs/hy-mt3/data/handoff/next-window-prompt.md`（含目标、硬边界、当前状态、Q1/Q2 任务、五项验收口径、ABAB 命令模板、本机陷阱）。
  - 发现卡上有**非本会话**的 `ninfer-serve`（09:29 起，`--port 30000 --max-context 16384 --temperature 0.7`，占 15 GB）；已写入 §6 陷阱：测前先确认归属，不要盲杀。

- **2026-12-23 审阅后口径修正（仅文档，不改变测量与产物）**
  - §1 当前构建改为 `d6398c71…`；后续 A 臂统一为 `serve-p1r1.exe`。
  - D4b 降为弱确认（5/5 同向但低于 2σ）；P1/R1 的 wall 分项标为相位估计，并按 nsys 的 10,573 次 eager RMSNorm、95.375 ms 重估 R1 prefill（约 34 ms，而非 2 ms）。
  - K1 改为 full/split 静态资源 No-Go，down G=1 未验证/未计时；D1b 范围改为精确的 0.820–0.997 / 0.597–0.832 / 0.876–1.010。
  - D4b prefill `+0.358%` 保留为未归因观察，不再写“已被后续测量取代”。

- **2026-12-23 审阅后补齐（脚本与测试，不影响已验收产物）**
  - `abab.py`：把 `all_stop` 加入 `conclusion_usable` 的失败原因；从每个 `bench.json` 汇总 `power_w_avg` / `power_w_max` / `vram_max_mib` / `gpu_sm_clock_mhz` / `gpu_memory_clock_mhz`，写入 `summary.json` 的 `telemetry` 和 `summary.md`。
  - `quality24.py`：新增 `difflib.SequenceMatcher` 逐条分数、首个差异位置和汇总中位数；已从现有 `quality-24.json` 生成只读派生文件 `quality-24-comparison.json`（1/24 一致，median 0.970430、min 0.924761、p10 0.940043，reasoning 两臂均为空）。
  - `test_gguf_mmq_store.cu`：`compare_moe_routes()` 新增 `bank_slack` 参数；HYV3 IQ3_S async 路径使用 `bank_slack=0` 的精确大小 bank，并增加设备能力判断，不支持 async/shared-memory 时跳过而不是误报失败。
  - `test_rmsnorm.cpp`：新增 fast-vs-generic 逐元素最大 BF16 ULP 的直接统计和 >1 ULP 失败检查。
  - 构建验证：`ninfer_tests` 目标已重编通过。GPU 上有一个非本会话的 `ninfer-serve`（端口 30000，占约 15 GB）时仍跑通两项：`ninfer_rmsnorm_test` 全形状 `OK`，fast-vs-generic 最大 BF16 ULP 为 1（门限 ≤1）；`ninfer_linear_gguf_mmq_store_test` 399 个 `OK`、exit 0（含 `iq3_s K=768 pairs=16384` 精确大小 bank 路径）。`compute-sanitizer --tool memcheck` 跑 `ninfer_rmsnorm_test`：exit 0、`ERROR SUMMARY: 0 errors`；`ninfer_linear_gguf_mmq_store_test` 的 memcheck 未跑，留到下一窗口 GPU 空闲时补。命令：`./build-hyv3-ab/tests/Release/ninfer_tests.exe ninfer_rmsnorm_test` 与 `... ninfer_linear_gguf_mmq_store_test`。

- **2026-12-23 11:30（Q1 验收通过：`prepare_qk` 并行度，wall −0.899%，5/5 对为负）**
  - 探针：`docs/hy-mt3/data/probe-20261223-qk1/`（`probe_qk.cu`、`results.csv`、`report.md`、`sweep.log`、`timing.log`、`ncu.log`、`symbols.log`）。6 个拆分变体 × 9 个 token 数 = **54/54 逐位 `0 diffs`**（真实 `theta=11158840.0`、`eps=1e-5`，覆盖 T=1/2/3/6/11/12/13/64/2048 与边界 positions）。
  - 图计时（CUDA Graph 64 次连续发射，25/25 有效轮）：T=12 base **4.140 µs** → split6 **1.482 µs（0.358×）**；T=2048 base 17.390 → split6 23.084（1.327×）。sincos 在 base T=12 只占 0.290 µs（7.0%），拆分的主要收益是行级并行而非 sincos。token 扫描交叉点在 256（0.879×）与 512（1.158×）之间。
  - 产品：只改 `src/models/hyv3/qk_ops.cu`（新增 `prepare_qk_split_kernel<6>`，`tokens ≤ 256` 走拆分核、`>256` 保留原核；`prepare_qk_rows` 签名不变）+ `tests/models/hyv3/test_executor.cpp`（`check_qk` 补 tokens `1/2/3/6/11/12/13/64/256/257/2048` 与边界 positions，256/257 覆盖分派阈值两侧）。`git diff --stat` 2 文件 `+64/−1`，全 LF、`git diff --check` 干净。
  - 构建：`cmake --build build-hyv3-ab --config Release --target ninfer-serve ninfer_tests --parallel 12`，**wall 45.38 s、实际重编 2 个 TU**（`qk_ops.cu` 的 CUDA 编译 + `test_executor.cpp` 的 CXX 编译）+ 重链。
  - 验证（验收方独立复跑）：`ninfer_hyv3_executor_test` exit 0（ncu 实测 tokens 1/2/3/6/8/11/12/13/64/256 全部发射 `prepare_qk_split_kernel<6>`，grid=6×tokens；257 与 2048 发射 `prepare_qk_kernel`）；`ninfer_hyv3_weight_oracle_test` PASS；`ninfer_hyv3_real_artifact_test` PASS（INT8-G64 与 BF16 两套）；`compute-sanitizer memcheck` `ERROR SUMMARY: 0 errors`；`cuobjdump` 符号存在、恢复后的 `ninfer-serve.exe`（p1r1）不含该符号。
  - **端到端 ABAB（`verify-20261223-qk1/abab`，A=`serve-p1r1` `d6398c71…` vs B=`serve-qk1` `a4f4b4f9…`，5×100 条 temp 0，12 路）**：
    | 指标 | 逐对 | 中位 |
    |---|---|---:|
    | Δwall % | −0.491 / −1.129 / −0.742 / −1.010 / −0.899 | **−0.899%**（σ 0.248、2σ 0.496） |
    | Δdecode % | −1.121 / −1.398 / −0.910 / −1.434 / −1.335 | **−1.335%** |
    | Δprefill % | +1.376 / −0.333 / −0.268 / +0.220 / +0.387 | **+0.220%**（噪声内） |
    两臂各 `500/500` stop、`failed=0`；completion A=159,731 / B=159,685（−0.029%）；时钟 sm 3060 / mem 14301 MHz。
  - 产物：`build-hyv3-ab\apps\Release\ninfer-serve-qk1.exe` + `docs\hy-mt3\data\bin\serve-qk1.exe`，SHA-256 `a4f4b4f97be5199eac5d4a82e5711302649bea67457c559a1845315b239c46e7`。**后续 A 臂改为 `serve-qk1.exe`**。
  - 未验证：生产引擎内的 ~1000-token prefill chunk 未单独计时（按 `tokens > 256` 走原核，ABAB 的 prefill 中位 +0.22% 在噪声内）；仅 sm_120a / CUDA 13.3 实测。

- **2026-12-23 12:50（Q2 验收：`route_kernel` + `moe_sort` 三段分派；decode −0.416%，wall −0.281% 弱确认）**
  - 探针：`docs/hy-mt3/data/probe-20261223-q2/`（`probe_q2.cu`、`results.csv`、`report.md`、`timing.log`、`ncu_fused/route/sort.log`、`symbols.log`）。A_ref（原两核）、B_fused1024、C_fused256、D_sort128/256/512、E_fused512、F_fused384 全部 **25/25 有效轮**，CUDA Graph 64 次连续发射/轮。
  - **T=12**：A_ref 6.122 → **F_fused384 4.809 µs（−21.4%）**；D_sort128 5.066、D_sort256 5.131、B_fused1024 5.491、C_fused256 6.226。**T=32**：A 6.149 → **D_sort256 5.136（−16.5%）**；F_fused384 8.430（+37.1%，32 token 需 3 轮）退化。
  - 归因（单核分解）：`R_route` 2.316 µs（T=12）/2.283（T=32）；`S_sort1024` 3.850/3.889；`S_sort256` 2.858/2.893。sort 1024→256 单独省 0.99 µs；融合（同 1024 sort）省 0.63 µs。所以三段分派：tokens ≤12 融合 384；13–32 原 route + sort256；>32 原两核（完全不变）。
  - 产品：排序 body 提取到 `src/ops/linear/gguf/moe_sort_body.cuh`（由 `ggml_bridge.cu` 与 `moe_ops.cu` 共用，唯一实现）；`moe_sort_kernel` 模板化按 `pairs ≤ 256` 分派 256/1024；`moe_ops.cu` 新增 `fused_route_sort_kernel`（384 线程，`route_token` 逐字保留原 top-8 数学）；`program.cpp` 的 `Scratch` 增加 routing 缓冲，`Experts::run` 接收 `void* routing, bool routes_sorted` 并用 `moe_sorted_routes`；`route_moe` 增 `void* routing` 参数并返回是否已融合。9 个改动文件（8 改 + 1 新增），全 LF。
  - 验证（验收方独立复跑）：`ninfer_hyv3_executor_test`、`ninfer_hyv3_weight_oracle_test`、`ninfer_hyv3_real_artifact_test` 全 PASS；memcheck `0 errors`；ncu 在**真实 artifact/engine 路径**看到 `fused_route_sort_kernel` `grid=(1,1,1)`/`block=384`；13/32 用 `moe_sort_kernel<256>`、33 起用 `<1024>`。
  - **端到端 ABAB（`verify-20261223-q2/abab`，A=`serve-qk1` `a4f4b4f9…` vs B=`serve-q2` `1f884cdf…`，5×100 条 temp 0，12 路）**：
    | 指标 | 逐对 | 中位 |
    |---|---|---:|
    | Δwall % | −0.110 / −0.273 / −0.499 / −0.516 / −0.281 | **−0.281%**（5/5 为负；σ 0.171、2σ 0.342 ⇒ **低于 wall 检出下限，弱确认**） |
    | Δdecode % | −0.203 / −0.404 / −0.654 / −0.611 / −0.416 | **−0.416%**（5/5；σ 0.181、2σ 0.363 ⇒ 过线） |
    | Δprefill % | +0.140 / +0.049 / −0.073 / −0.273 / +0.044 | **+0.044%**（噪声内；>32 路径未改） |
    两臂各 `500/500` stop、`failed=0`；completion A=159,718 / B=159,726（+0.005%）；时钟 sm 3060–3067 / mem 14301 MHz。
  - **构建成本如实记录**：首次因 `program.cpp` 缺 `ggml_bridge.h`（`ops::gguf::moe_routing_bytes` 未声明）失败，wall **1703.8 s**（`ggml_bridge.cu` 大 TU 已编出）；修正后 67.4 s、最终 71.9 s、CRLF 归一化重建 49.6 s、standalone 测试 34.5 s；**总 wall 1927.2 s，去重 7 个 TU**（CUDA 2：`ggml_bridge.cu`、`moe_ops.cu`；CXX 5：`experts.cpp`、`program.cpp`、`hyv3_core.cpp`、`test_executor.cpp`、`test_weight_oracle.cpp`）。
  - 产物：`ninfer-serve-q2.exe` + `docs/hy-mt3/data/bin/serve-q2.exe`，SHA `1f884cdffe91…`；`ninfer-serve.exe` 也是同一 SHA（默认产物已切到 q2）。**后续 A 臂用 `serve-q2.exe`**。
  - 未验证：host/disk 专家驻留路径仅编译通过（device residency 由 real artifact/weight oracle 覆盖）；`moe_sort_routes` 的 256 线程分派是全局 gguf 行为，其他 MoE family 在 `pairs ≤ 256` 时也会使用（同一 body，未对拍其他 experts 数）；tokens=13/33 边界时序未单独端到端测；仅 sm_120a / CUDA 13.3。

## 5. 已知风险与未决项

- **D4b**：新核只覆盖 `K=2048`、9–12 列、非 fused；1/4/8 列与其它 `K` 仍走泛型。`vec_launch<GGML_TYPE_Q8_0>` 是共享入口，其他模型族的宽向量路径也会经过它（按 2026-12-23 的范围收缩，**这些族不再验证**，属已接受的残留风险）。
- **D4b 的 0.6% 上限**是"profile 份额 × 局部增益"，不是已实现收益；若配对 wall 未显示改善，撤回候选。
- **D1b** 一旦落地，必须保留独立的 oracle 与质量抽检记录；不得以"0 diffs"作为门槛，也不得把预测 ROI 当实测。原型位置：`docs/hy-mt3/data/hw-limit-opt-2026-12-17/p2_bf16_shared_expert/bf16_shared_expert_opt.cuh`（split-K/fused，`dot_bf16x8_f32` 归约顺序与生产不同）。注意该目录的 `design.md` 是**在未接触本仓库的环境里写的**，其"96 blocks / 1.165 ms/step"前提来自任务描述而非实测；而 `verify-20261217/ab_p2_shared_expert.cu` 的 A/B 基线包含真实 `bf16_general.cuh`，所以 `1.165 → 0.878 ms/step` 这个 A/B 本身是有效的，但**只覆盖共享专家三投影 × 47 层、不含 Block0**，且与融合（SwiGLU/residual）未分离。
- **P1** 已获授权（2026-12-23），边界：只改 IQ3_S 的 padded `cp.async` 路径，必须比特级不变；改完在 `third_party/ggml-quants/README.ninfer.md` 登记 `NInfer:` 标记。不可顺手改其他类型/其他文件。
- **跨族回归已不在范围内**（用户 2026-12-23 收缩到 HY-MT3）：这与“不破构建”不矛盾—— 共享代码仍要能编过所有目标架构，但不再花时间验证其他模型族的运行时行为，也不再要求跑其他族的 real-artifact 测试。
- **`MANIFEST.csv` 未更新**：该清单为 `data/` 与文档的整体归档清单，历史轮次同样未逐轮登记；本轮归档位置以本文件与索引为准。

## 6. 本机操作陷阱（本轮踩到的，下轮直接用）

- **niubash 的 `&` 结合优先级**：`cmd1 && cmd2 & cmd3` 会把整条 `&&` 链丢进后台子 shell，链内的 `cd` 不影响父 shell，后续相对路径会解析错。长流程一律写成 `.sh` 文件再 `bash 文件`。
- **`taskkill //F //IM <name>` 在本 shell 下不可靠**：实测没能杀掉 serve，GPU 仍占着 14.7 GB。用 `powershell -NoProfile -Command "Stop-Process -Id <pid> -Force"`，并在每次 GPU 测量前用 `nvidia-smi --query-gpu=memory.used` 确认回到 0 MiB。
- **不要用 `nsys profile` 包装 serve 做前台验证**：包装进程与 serve 生命周期绑定，手动 kill 后容易 hang，且残留 serve 会污染后续所有测量。要采生产路径 trace 时用后台 `Start-Process` + 单独关闭，或改用 `nsys start/stop`。
- **GPU 空闲降频会伪造 30× 误差**：闲置时 `sm 195 MHz / mem 405 MHz`，同一核从 74 µs 变 2278 µs。任何计时探针必须：先跑持续负载把时钟拉起来、轮内用 NVML 读时钟（`nvidia-smi` 进程调用会引入停顿）、丢弃 `mem_mhz < 10000` 或 `sm_mhz < 2000` 的轮次。
- **先查“卡上有没有别人的进程”**：2026-12-23 09:29 出现过一个**非本会话启动**的 `ninfer-serve`（`--port 30000 --max-context 16384 --temperature 0.7`，占 15 GB），命令行走的是 `docs/hy-mt3/reference/launch/start-ninfer-iq2.ps1` 那套参数（不带 `--config`）。测前必须先 `nvidia-smi --query-gpu=memory.used`；若不为 0 MiB，先用 `Get-CimInstance Win32_Process` 看命令行**确认是谁的**再决定是否停，不要盲杀。
## 7. 续接须知（上下文压缩后先读这一节）

**1) 压缩后的最小必读集合**：§1 的“当前构建”与 A/B 入口 → §3 的工作项表 → §4 日志最后 3 条 → §6 本机陷阱 → 本节。

**2) 当前已验收的产物与血统**（无在飞子代理；Q1/Q2 均已验收）：

| 文件（`build-hyv3-ab\apps\Release\`） | 内容 | SHA-256（前 16） |
|---|---|---|
| `ninfer-serve-r3.exe` | 基线 HEAD `1e4694534`（`+R`，禁止覆盖） | `ef6407c426a93952` |
| `ninfer-serve-d4b.exe` | D4b only | `f5fa0b6857382208` |
| `ninfer-serve-p1r1.exe` | D4b + P1fix + R1（组合实测 −2.054% wall，已被 Q1 超过） | `d6398c71aab2c04e` |
| `ninfer-serve-qk1.exe` | D4b + P1fix + R1 + Q1（vs p1r1：wall −0.899%） | `a4f4b4f97be5199e` |
| `ninfer-serve-q2.exe` | **D4b + P1fix + R1 + Q1 + Q2 = 当前最佳**（vs qk1：decode −0.416%，wall −0.281% 弱确认） | `1f884cdffe91bb4b` |

存档在 `docs/hy-mt3/data/bin/`（运行时必须从存档**复制回 `apps/Release`** 才能启动，否则 `0xC0000135` 缺 DLL）。子代理会话 ID：compact 探针 `01a29e6a`、D1b `01a29e98`、P1 `01a29e9b`、K1 `01a29f2b`、R1 `01a29f37`。

**3) 接手第一条命令必须是 `git status --short src/ third_party/ tests/`**。当前预期是 **19 个跟踪文件 `+751/−153` + 新增 `src/ops/linear/gguf/moe_sort_body.cuh`（115 行）= 20 项**（D4b 2 + P1 4 + R1 4 + Q1 2 + Q2 8），全 LF、`git diff --check` 干净。**禁止** `git checkout --` / `git restore` / `reset` 清理这些路径——那是本轮的成果（D1b 的回退已经做完，不要再改回）。

**4) 数据陷阱**：`probe-20261222-compactbw/samples.csv` 与 `summary.csv` 的**首批**内容是 GPU 降频废数据（单核 2278 µs，正常 ≈74 µs），只有 E 重测后写出的才有效——判据是该文件的时钟列 `mem_mhz ≥ 10000`。看到 405/195 MHz 的轮次一律作废。

**5) 构建窗口与重编成本（P1 那行已用 include 依赖实测核定，旧“20 TU ≈112 s”的估算错误）**

| 改动 | 触发的重编范围 | 成本 |
|---|---|---|
| `third_party/.../mmq.cuh` 或 `mmq-load-tiles.cuh`（P1） | **全量 43 个 .cu**：`ggml_bridge.cu`（158 s 大 TU；依赖链 `ggml_bridge.cu:6 → ggml_bridge_mmq_launch.cuh:6 → ggml_bridge_internal.cuh:11 → mmq.cuh`）+ 20 个 `ggml_mmq_*.cu` + 21 个 `ggml_vec_*.cu` + `ggml_fattn.cu` | **~30–45 min** |
| `ggml_bridge_mmq.cuh` 单独改 | 20 个 `ggml_mmq_*.cu` + `test_gguf_mmq_store.cu`，**不触发** `ggml_bridge.cu` | ~2 min |
| `ggml_bridge_compact.cuh`（compact 产品化） | **仅 `ggml_bridge.cu` + `test_gguf_moe_compact.cu` | **≈3 min**（含重链） |
| `src/ops/linear/bf16/*`（已回退） | — | D1b 已判 No-Go，不得恢复 |
| `src/ops/kernel/rmsnorm.cuh` + `src/ops/launcher/rmsnorm.cu`（R1） | 含它们的 TU（`rmsnorm.cu`、`qk_ops.cu`、wrapper…）+ 重链 | **~1–3 min**，R1 实测两次共 230 s |

因此 **compact 无需与 P1 合批**（各 3 min 与 40 min，不是一个量级）；真正的大头只有 P1 那一次 43 TU。每次构建后立刻记：重编 TU 数、wall、产物 SHA，并重跑相应数值测试。

**额外教训（本轮两次踩到）**：子代理会把整个文件转成 CRLF（`linear.cpp` 389 行、`rmsnorm.cu` 320 行、`rmsnorm.cuh` 375 行、`test_rmsnorm.cpp`），制造几百行噪声 diff。**每次接收交付必查 `git diff --stat` 是否与语义改动量相当**，并用 `grep -c $'\r'` 确认；修法就是 `\.replace(b'\r\n', b'\n')` 重写（不改变编译产物）。另一个次生事故：两个子代理共用一个构建树时，一个会把另一个半成品编到，自己动手打补丁解开——**以后一次只让一个子代理拥有构建树**。

**6) 本轮仍未归因/未采集的项（不要当成已结论）**

- **D4b 的 prefill `+0.358%` 仍是未归因观察**：5/5 为正，但 σ=0.243%、2σ=0.486%，同样低于检出下限；后续累计 prefill −1.747% 是 r3 → p1r1 的不同比较，不能“取代”这组观测。保留，不当作已确认回归。
- D4b 的**生产路径 `nsys` 逐核时间**未采（两次尝试都因前台包装阻塞而放弃）。
- compact 的 **NCU `--cache-control all` 口径核对**未采；但 E 已在 `up` a44 上测到 `dram__bytes_read = 44.41 MB`（理论 44.335 MB，+0.2%），**“每专家只读一遍”已被证实**，`Siter` 悬案不再影响结论。
- **ABAB 不可比的成因已摸清**：A/B 两臂在 temp 0 下仍有 9–16/100 条长度不同，且 D1b 与 R1 那种“非逐位”改动会让输出大面积不同——所以**不要**把 token 差异本身当成回归，以 `ms/token` 与 completion 总量（阈 1%）判可用性。

**7) 终验判据不变**：任何候选都要过 §3 的五项口径；端到端一律用 `abab.py` 的 5×100 条 temp 0 配对，报 wall + `ms/token` + token 对齐；**不得**用 profile 份额或 kernel 局部增益乘算代替。

已核实的水位（本轮）：**累计 r3 → `serve-p1r1.exe` = wall −2.551%（5/5 对，σ 0.070）、decode −2.816%、prefill −1.747%**（`verify-20261223-p1r1/abab-cumulative`）。D4b 单项 −0.400% 是弱确认（5/5 同向但低于 2σ）；P1/R1 的 wall 分项（约 −0.36%/−1.62%）是相位估计，不是独立实测，R1 prefill 估算应按 95.375 ms eager 调用修正。后续任何新改动应以此为 **A 臂**（`ninfer-serve-p1r1.exe`），不要再跟 `r3` 比，否则会把已得的 2.55% 重复计入。

## 8. 工作树快照（2026-12-23 12:50）

`git status --short` 共 36 项。**源代码（本轮合入的四项，不得回退）**：

```
M src/ops/kernel/rmsnorm.cuh          (+22/−4  R1)
M src/ops/launcher/rmsnorm.cu         (+15      R1)
M src/ops/linear/gguf/ggml_bridge_mmq.cuh  (+10/−3  P1)
M src/ops/linear/gguf/ggml_bridge_vec_launch.cuh (+6  D4b)
M src/ops/linear/gguf/ggml_vec_q8_0.cu (+169     D4b)
M tests/ops/linear/test_gguf_mmq_store.cu (+41/−5  P1 的回归测试/设备守门)
M tests/ops/test_rmsnorm.cpp          (+104     R1 的 FP64 oracle/fast-vs-generic ULP 测试)
M src/models/hyv3/qk_ops.cu           (+47/−1  Q1)
M src/models/hyv3/experts.cpp         (+13/−7  Q2)
M src/models/hyv3/experts.h           (+5/−1   Q2)
M src/models/hyv3/moe_ops.cu          (+48/−6  Q2)
M src/models/hyv3/moe_ops.h           (+7/−2   Q2)
M src/models/hyv3/program.cpp         (+11/−5  Q2)
M src/ops/linear/gguf/ggml_bridge.cu   (+25/−91 Q2)
M tests/models/hyv3/test_executor.cpp (+138/−5 Q1+Q2)
M tests/models/hyv3/test_weight_oracle.cpp (+8/−4 Q2)
?? src/ops/linear/gguf/moe_sort_body.cuh (115 行，Q2)
M third_party/ggml-quants/README.ninfer.md          (+13/−7)
M third_party/ggml-quants/src/ggml-cuda/mmq-load-tiles.cuh (+25/−6)
M third_party/ggml-quants/src/ggml-cuda/mmq.cuh     (+44/−6)
```

合计 **19 个跟踪文件 `+751/−153` + 1 个新增文件 115 行**，全 LF、`git diff --check` 干净。

**文档（本轮）**：`M docs/hy-mt3/README.md`、`M docs/hy-mt3/product/hyv3.md`、`M docs/hy-mt3/workload-suite/README.md`、`?? docs/hy-mt3/handoff.md`、`?? docs/hy-mt3/reports/analysis/compact-expert-…`、`?? docs/hy-mt3/reports/implementation/HY-MT3-FP32权重D2048-norm快路…`、`?? docs/hy-mt3/workload-suite/scripts/abab.py`，以及归档改名的 `RM handoff.md -> reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md`；`data/handoff/next-window-prompt.md` 与 `data/bin/quality24.py` 在忽略目录，已同步修改。

**先前会话遗留的未提交文档改动不属于本轮，保持原样**（`plans/**`、`reports/**` 下若干 `M`/`??`）。

**未跟踪的忽略目录**：`.codebase-memory/`、`docs/hy-mt3/data/**`（全部原始数据、探针、二进制存档都在这）。
