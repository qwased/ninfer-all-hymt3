# HY-MT3-APEX N5：Compact Q3_K prefill MMQ padded 128 B cp.async 测量报告（2026-12-31）

**结论：Go，已采用。** 在 RTX 5070 Ti（16 GB、Windows、CUDA 13.3.33、`sm_120a`）上，Compact 8 路
5×100 配对墙钟中位 **−5.194%**（5/5 胜，σ 0.103%，2σ 0.205%，范围 −5.338..−5.092），prefill 配对中位
**−19.336%**；decode 计数器配对中位 **+0.272%**（5/5 为正，σ 0.028%，2σ 0.055%，范围
+0.242..+0.315%）作为不利发现明确记录（解码核设备代码未变，见 §4.3）。基线 A 为 N2 封存
`ninfer-serve-n2-freeze-20261231-d444a960.exe`（SHA-256
`d444a960fcfe5dc9f3dbb8a3234d8a7c9ca1656bec4d678e8aa101d100224187`），候选 B 为 N5 封存
`ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`（SHA-256
`79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`）。

## 1. 改动范围

用户 2026-12-31 授权修改 `third_party` 后实施。只改变 Q3_K prefill MMQ 的加载/staging 方式，
不改变 GGUF block 存储、量化数学、舍入或 tie-break。

- `third_party/ggml-quants/src/ggml-cuda/mmq.cuh`：Q3_K `async_row_bytes` 为 128 B（110 B block
  的 16 B 对齐 span）、仅允许 16 B copy（`async_word_supported`）、`async_tiles_supported`
  仅开放 `J = 16/32/64/128 && !fallback`、`ggml_cuda_mmq_stage_tile_x` 支持 128 B span 与尾行
  clamp。
- `third_party/ggml-quants/src/ggml-cuda/mmq-load-tiles.cuh`：
  `ggml_cuda_mmq_load_tiles_q3_K_impl<type, J, fallback, raw_padded>` 按 `phase_stride` 取相位，
  sync 包装器保持原路径。
- `third_party/ggml-quants/README.ninfer.md`：同步当前 Q3_K async span 状态。
- `src/ops/linear/gguf/ggml_bridge_mmq.cuh`：加入 `gguf_matrix/q3_k` 与
  `gguf_moe_matrix/q3_k` key、`async_copy_width<GGML_TYPE_Q3_K>` 在 16 B 基址对齐时返回 16，
  默认 MoE 空 schedule 允许 Q3_K async；dense Q3_K 未开默认（仍仅由 device profile 驱动）。
- `tests/ops/linear/test_gguf_mmq_store.cu`：新增 `compare_q3k_hyv3_async()`，检查 copy width
  （row_bytes 330/880、非 16 B 对齐返回 0）、默认 MoE 路由在 16/32/64/128 列取 async，以及
  J=128/64/32/16 的 down（K=768, stride 3）与 gate_up（K=2048, stride 8）在 exact-size
  bank（`bank_slack = 0`）下与 compiled 路由逐位一致；`main` 已调用。
- 未改 `configs/`、未重新量化；旧封存二进制全部保留；验收后工作树改动已提交。

## 2. Op 证据（独立探针）

证据目录：`docs/hy-mt3/data/probe-20261231-q3k-async/`（探针源码 `probe_q3k_async.cu`、构建日志
`build.log`、`check.log`、`timing.log`、`sanitize-{plain,memcheck,synccheck,racecheck}.log`、
真实路由 `routes/` 与 `extract.py`）。独立探针使用真实 Compact 权重（L5 gate_up/down）与真实
路由（c0/c1/c2/c18/c21 等）。

### 2.1 逐位与独立 oracle

- Tile loader：生产 sync vs padded 对 J=16/32/64/128，L5 gate_up（stride 8，kbx0=0/3/7）与 down
  （stride 3，kbx0=0/1/2）全部 `diffs=0`。
- Full MoE kernel（真实权重+真实路由）：c2（16,384 pairs）J=128/64/32/16，以及 J64 的
  c18（9,912）/c1（11,136）/c0（11,544）全部 `diffs=0`（sync vs async 逐位）。
- 独立 CPU FP64 Q3_K decoder oracle（按存储的 110 B block 的 hmask/qs/scales/d 独立解码，
  权重乘 D4 q8_1 激活）：`checked=96 max_abs=2.01886e-7 max_ref=1.62157 rel_max=1.25e-7
  rms_err=5.90742e-8 rms_ref=0.425512 rel_rms=1.39e-7`；sync 样本 `0.177043` vs ref `0.177043`
  abs `5.11e-9`。
- compute-sanitizer（探针）：memcheck、synccheck、racecheck 全部 rc=0、0 errors / 0 hazards
  （`sanitize-*.log`）；产品测试 `ninfer_linear_gguf_mmq_store_test` 全量 memcheck 亦 0 errors
  （见 §3.2）。

### 2.2 冷 L2 25 轮 AB/BA（kernel-only）

真实权重、真实路由、确定性合成 D4 q8_1 激活，冷 L2 25 轮 AB/BA；四个 J × 5 个 case 全部
**25/25** async 更快，无单轮退化（完整逐行见 `timing.log`）：

| J | case | sync p50 (µs) | async p50 (µs) | Δp50 | 胜 |
|---:|---|---:|---:|---:|---:|
| 128 | L5 gate_up c2 | 2111.6 | 1462.9 | −30.75% | 25/25 |
| 128 | L5 down c2 | 1106.4 | 819.9 | −25.78% | 25/25 |
| 128 | L5 gate_up c18/c1/c0 | 1745.6/1801.1/1768.2 | 1170.3/1247.9/1207.5 | −32.97/−30.75/−31.74% | 25/25 |
| 64 | L5 gate_up c2 | 2307.9 | 1453.0 | −37.06% | 25/25 |
| 64 | L5 down c2 | 1182.4 | 809.8 | −31.52% | 25/25 |
| 64 | L5 gate_up c18/c1/c0 | 1692.3/1813.7/1809.6 | 1024.4/1108.4/1106.8 | −39.48/−38.92/−38.85% | 25/25 |
| 32 | L5 gate_up c2 | 3040.8 | 1817.3 | −40.19% | 25/25 |
| 32 | L5 down c2 | 1540.7 | 1002.7 | −34.90% | 25/25 |
| 32 | L5 gate_up c18/c1/c0 | 2101.4/2311.8/2310.1 | 1184.9/1318.0/1342.4 | −43.57/−42.99/−41.88% | 25/25 |
| 16 | L5 gate_up c2 | 4471.6 | 3084.3 | −31.03% | 25/25 |
| 16 | L5 down c2 | 2292.5 | 1563.8 | −31.78% | 25/25 |
| 16 | L5 gate_up c18/c1/c0 | 2989.3/3368.4/3352.1 | 1932.8/2151.9/2221.9 | −35.35/−36.10/−33.68% | 25/25 |

- 共享内存/占用：J128 61,952→96,768 B、J64 52,480→78,080 B、J32 48,256→69,760 B、
  J16 46,144→65,600 B，均保持 1 block/SM（fallback=false 原档；探针日志 regs/occ）。
- 选路：生产 `select_moe_launch` 以 `ceil(pairs/max_active)` 选 J；1,239–1,443 token 的真实路由
  （pairs 9,912–11,544，max_active 128）选 **J128**；J64 对应 ≤1,024 token，J32 ≤4,096，
  J16 ≤2,048。J64 已在 1,239/1,392/1,443 三条真实路由上补测（均 25/25 胜）。

## 3. 产品构建与正确性验证

### 3.1 构建与封存

- `ninfer_linear_gguf_mmq_store_test` 构建：`docs/hy-mt3/data/probe-20261231-q3k-async/build-test.log`
  rc=0（耗时主要来自 `ggml_bridge.cu` 约 20+ 分钟 ptxas）；`ninfer_tests` 重链接 rc=0
  （`build-ninfer-tests.log`）；`ninfer-serve` 构建 rc=0（`build-serve.log`/`build-serve.rc`）。
- 新 exe SHA-256 `79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`，封存为
  `build-hyv3-ab/apps/Release/ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`；旧 N2 封存
  `ninfer-serve-n2-freeze-20261231-d444a960.exe`（`d444a960…`）与更早封存均保留。

### 3.2 测试

- `ninfer_linear_gguf_mmq_store_test`：rc=0、49 s；Q3_K 新增用例全部输出
  `OK GGUF MoE MMQ async q3_k K=768 pairs={16384,8192,4096,2048} copy=16` 与
  `K=2048 pairs=16384 copy=16`（`test-mmq-store.log`）。compute-sanitizer memcheck 全量通过：
  rc=0、`ERROR SUMMARY: 0 errors`（`memcheck-mmq-store.log`/`.rc`，脚本 `run_memcheck.bat`）。
- 9 个受影响 `ninfer_linear_gguf_*` 测试（通过 `ninfer_tests.exe <name>` 运行，均 rc=0；
  `product-linear-tests-summary.log` 与各自 `product-*.log`）：
  `gguf_test` 97 s、`moe_iq1m_test` 3 s、`vector_rows_test` 41 s、`moe_compact_test` 33 s、
  `compact_kq_test` 3 s、`moe_glu_activation_test` 2 s、`moe_nvfp4_a4_test` 3 s、
  `mmq_limits_test` 0 s、`cooperative_test` 1 s。
- HYV3 真实权重 oracle（IQ2，`NINFER_HYV3_ARTIFACT=models/.../Hy-MT3-30B-A3B-IQ2.ninfer`）：
  rc=0、18 s、`PASS HYV3 real-weight embedding, Q/K/V/O, dense, routed and shared FFN, logits`
  （`weight-oracle-iq2.log`）。
- HYV3 real artifact：Compact rc=0 11 s、IQ2 rc=0 12 s，均 PASS（`real-artifact-{compact,iq2}.log`），
  eager/Graph 与默认/profile 路由公共 logits 逐位一致。

### 3.3 单文件跨族编译检查

对象：`src/ops/linear/gguf/ggml_mmq_q3_k.cu`（Q3_K MMQ 独立 TU；`-c`，`-Xptxas -v`，CUDA 12.8
与 CUDA 13.3，VS2022 vcvars64；证据 `crossarch/*.{bat,log,rc,obj}`）。全部组合 rc=0、每项生成
44 个设备入口：

| CUDA | 架构 | 结果 | 入口数 | 备注 |
|---|---|---:|---:|---|
| 12.8 | sm_60/61/75/86/89 | 通过 | 44 | sm_75 有既有 MMQ 形态 spill（20 个非零项，非本次新增 async Q3_K） |
| 13.3 | sm_75/86/89/120a | 通过 | 44 | sm_120a Q3_K async J16/32/64/128 均 0 spill；未运行非 120a 设备 |

（CUDA 13.3 不支持 sm_60/61，故这些目标使用 CUDA 12.8；sm_120a 使用 CUDA 13.3。）

### 3.4 单请求输出一致性与 24 条回归

- A/B 单请求确定性输出比较（`service/compare_outputs.py`，首条负载 prompt、max_tokens 64）：
  Compact 与 IQ2 均 `same_text=True`（`service/output-compare.{log,json}`）。
- 新 exe 24 条回归（`workload_20261210.jsonl`，temp 0，top-k 64，max 1024）：

| 指标 | Compact 8 路 | IQ2 12 路 |
|---|---:|---:|
| 完成 / failed / stop | 24/24 / 0 / 24 | 24/24 / 0 / 24 |
| wall（s） | 26.609 | 23.840 |
| prefill（tok/s） | 8,962.3 | 9,057.8 |
| agg decode（tok/s） | 624.06 | 695.73 |
| TTFT p95（s） | 1.18 | 1.79 |
| peak KV pages | 334 / 352 | 483 / 488 |
| `active_kv_tokens` 结束 | 0 | 0 |
| CUDA Graphs | 16 | 24 |
| peak VRAM（MiB） | 15,343 | 14,957 |
| power avg / max（W） | 253.1 / 283.2 | 251.9 / 277.1 |
| ERROR/FATAL/OOM | 无 | 无 |

（`service/regress-{compact,iq2}/`；IQ2 无任何 Q3_K 张量，仅做 24 条回归 + 单请求逐字对比，不重跑
5×100；Compact 24 条回归与 §4 的 5×100 配对共同构成采用证据。）

## 4. 服务 5×100 配对（Compact 8 路）

### 4.1 条件

A = `ninfer-serve-n2-freeze-20261231-d444a960.exe`，B = `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`；
同一 GPU（RTX 5070 Ti 16 GB、CUDA 13.3.33）、`Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`、
`configs/hyv3-apex-compact.ini`（8 路、22528-token INT8-G64 pool、352 pages、decode-rounds-per-prefill 1）、
`real_cand3_minbs5_workload.jsonl`、temperature 0、top-k 64、max 1024、INT8-G64 KV；
5 对 × 100 条 AB/BA 交错，每臂每次独立启动服务（8 路 / 16 graphs / free 197.0 MiB 两臂一致；
所有 run `service.log`/`service.err` 无 ERROR/FATAL/OOM）。原始目录
`docs/hy-mt3/data/probe-20261231-q3k-async/service/abab-n5q3k-compact/`（`summary.md/json`、10 个
run 子目录、`abab-n5q3k-compact.log`）。

### 4.2 配对结果

| 指标 | A（N2） | B（N5 Q3_K） | 配对 Δ / 范围 |
|---|---:|---:|---:|
| wall 中位（s） | 54.776 | 51.883 | **−5.194%**（σ 0.103%，2σ 0.205%，范围 −5.338..−5.092，5/5 胜） |
| wall ms/token 中位 | 1.727 | 1.636 | −5.290%（σ 0.086%，范围 −5.335..−5.128） |
| prefill 中位（s） | 15.27 | 12.32 | **−19.336%**（σ 0.359%，2σ 0.717%，范围 −19.775..−18.967） |
| prefill tok/s 中位 | 6,519 | 8,081 | — |
| decode 计数器配对 | — | — | **+0.272%**（σ 0.028%，2σ 0.055%，范围 +0.242..+0.315，5/5 为正） |
| decode ms/token 中位 | 1.2442 | 1.2479 | +0.234%（σ 0.047%，2σ 0.094%，范围 +0.184..+0.303） |
| server decode tok/s 中位 | 801.2 | 798.8 | — |
| TTFT p95 中位（s） | 0.40（0.39..0.64） | 0.33（0.32..0.42） | — |
| TTFT p50 / max 中位（s） | 0.18 / 1.09 | 0.15 / 0.94 | — |
| E2E p95 中位（s） | 6.12 | 5.77 | — |
| 每臂完成 / failed / stop | 500/500 / 0 / 500 | 500/500 / 0 / 500 | 两臂均 100% stop |
| completion tokens | 158,560 | 158,627 | +67（+0.042%，阈值 1%） |
| peak KV pages | 280 / 352 | 280 / 352 | `active_kv_tokens=0`，peak active 8，deferred 0 |
| CUDA Graphs | 16 | 16 | 一致 |
| peak VRAM（MiB） | 15,343 | 15,343 | 一致 |
| power avg 均值 / max 中位（W） | 258.64 / 266.0 | 266.70 / 277.5 | B 平均更高（见 §5） |

逐对（Δ 为 B 相对 A）：Δwall = −5.092/−5.338/−5.282/−5.129/−5.194%；Δprefill =
−18.967/−19.775/−19.706/−19.094/−19.336%；Δdecode = +0.272/+0.242/+0.315/+0.259/+0.285%。
整体墙钟收益 2.84 s ≈ prefill 收益 2.96 s 减去 decode 增量 0.11 s。

### 4.3 关于 decode +0.27% 的核查与判定

- 5 对 decode 全部为正（+0.242..+0.315%，2σ=0.055%），是统计上可检出的稳定小幅退化；`n_decode`
  （4,147 vs 4,149）、平均 busy slots（7.5718 vs 7.5710）与 completion（+0.042%）基本一致。
- 二进制设备代码对比（`elfcheck/`，`cuobjdump -xelf all` 提取 653 个 cubin）：651 个 cubin 与 A
  逐字节相同；Q3_K MMQ TU 对应的 cubin 619 按预期变化；`ggml_fattn` 对应的 cubin 611 哈希也不同
  （同为 688,672 B、`.text` 段大小一致，HYV3 不使用该 TU，未进一步归因）。Compact 解码使用的
  `compact_expert_kernel`/`quantize_vector_kernel` 所在 cubin 610、`rmsnorm` cubin 71、
  `bf16_general` cubin 63 与 A 字节完全相同。decode 路径本身未被修改，该小幅差异更可能来自更快
  prefill 后的运行态/功耗-频率或二进制布局，未进一步归因。
- 判定：墙钟 −5.194%（|Δ|≈50×2σ）、prefill −19.336%、TTFT/E2E p95 均改善，decode 绝对增量仅
  0.11 s / 0.234%（约为墙钟收益的 1/25），且解码设备代码未变；按总体收益判 **Go**，但把
  decode +0.272% 稳定退化与 B 平均功耗 +8 W 明确记为不利发现，不声称 decode 无回归。

## 5. 限制与未验证项

- 翻译质量盲评已在验收补充（§6）完成；单请求输出一致仅覆盖首条负载（64 completion tokens），24/100 请求的
  completion 总量差在阈值内（+0.042%）。
- 仅 RTX 5070 Ti / `sm_120a` 实测；其他架构只做单文件编译检查（sm_60/61/75/86/89 用 CUDA 12.8，
  sm_75/86/89/120a 用 CUDA 13.3），未链接或运行，不能外推数值/性能；CUDA 13.3 不支持
  sm_60/61。
- 未对 Compact 之外使用 Q3_K 的模型/格式做服务验证；dense Q3_K 仍仅 profile 驱动、未开默认。
- decode +0.272% 稳定退化的根因未查明（解码设备代码相同）；B 平均功耗更高（266.70 vs 258.64 W，
  运行时间更短导致平均归一化更高；总能量未单独计量）。
- 验收后工作树改动已按用户要求提交；旧封存二进制均保留。

## 6. 验收补充（2026-12-31）

- 最终 N5 构建两制品轻量节点级 profile：`docs/hy-mt3/data/accept-20261231/n6-n5/`；IQ2/Compact 24/24 stop、failed 0、无 ERROR/FATAL/OOM，wall 24.763/27.511 s、prefill 8,953.7/8,798.2 tok/s、agg decode 670.48/602.75 tok/s、TTFT p95 1.82/1.21 s、peak pages 483/334、`active_kv_tokens=0`、Graphs 24/16；Graph Launch 1,932/2,695、events 76,392/47,904，N1/N2 核与 Q3_K `moe_mul_mat_q` 均命中。详见验收报告 §2.1。
- Compact 5×100 复跑（A=N2 `d444a960…`，B=N5 `79fd6532…`，`docs/hy-mt3/data/accept-20261231/n5-5x100/`）：两臂 500/500 stop、failed 0，Δwall 中位 −5.222%（5/5，σ 0.092%，2σ 0.185%）、Δprefill −19.299%、Δdecode +0.171%（4/5 为正，range −0.011..+0.352%，2σ 0.284%）、completion −0.014%；TTFT p95 0.39→0.33 s、E2E p95 6.12→5.77 s、peak pages 280/352、`active_kv_tokens=0`、Graphs 16、VRAM 15,343 MiB、power avg 均值 258.22→265.54 W。复跑确认 Go；decode 正向差与功耗上升仍为不利发现，不能声称无回归。
- 翻译质量盲测（子代理 `deepseek1017` / `huawei-rust/deepseek-v4.1-flash-1017`，24 条真实请求，匿名 X/Y）：N2→N5 Compact 16/24 相同，总分 A=461/B=459（20 平、各胜 2，B 多 1 个 `untranslated`、A 多 1 个 `addition`）；旧基线→最终 N5 Compact 16/24 相同、A=460/B=465（B 胜 4）；旧基线→最终 N5 IQ2 14/24 相同、A=451/B=458（B 胜 5）；未见可归因于改动的系统性退化，但并发回放存在运行间文本波动（同一最终 N5 两次 Compact 采集 8/24 不同），且为抽样盲评。详见验收报告 §2.2。
- 非 RTX 5070 Ti/`sm_120a` 运行仍无法在本机验证；相关架构仅保留编译检查证据。
