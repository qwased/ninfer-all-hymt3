# HY-MT3-30B-A3B 端到端性能优化交接（下一轮，2026-12-30 起）

**本页是下一轮执行账本，已授权并完成的任务已验收（见文末验收报告链接）：N1（BF16 行复用覆盖）与 N2（Compact/IQ2 norm→q8 融合）均已实测 Go 并采用；N3（route 分派 host 开销插桩）已完成并判停 No-Go（不实施缓存）；N6 两制品 24 条回归与轻量 profile 已完成；N4 Compact Q3_K gate/up 4-pair 资源检查不闭合已判停 No-Go；N4 D128 split cap 用户 2026-12-31 明确不做并关闭；N5 已获用户授权（2026-12-31），第一项 Compact Q3_K prefill MMQ padded `cp.async` 已完成产品构建/测试/跨族编译/服务 5×100（Go，已采用，见 §3.6 与报告，新封存 exe `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`，SHA-256 `79fd6532…`）；N5 第二项 IQ2 Q6_K padded `cp.async` 已完成独立探针并判 No-Go（J16 decode 主核 0% 收益、J128 shared 超限；未接产品/未服务，补丁已还原，见 §3.6.2 与报告）；N5 第三项 Q6_K J16 fixup 按条件不启动**。launch 启动脚本已统一加 `--default-max-tokens 1536`。验收补充已完成最终 N5 两制品轻量 profile、Compact 5×100 复跑与两制品 24 条翻译质量盲评（子代理 `deepseek1017`），详见 §3.7。** 上一轮（2026-12-29）已按真实代码、原始 sqlite/日志与当前二进制完成验收并归档：[验收报告](reports/review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)、[归档 handoff](reports/implementation/HY-MT3-APEX性能提升2026-12-29handoff.md)。下一轮计划见 [HY-MT3-APEX下一轮性能优化计划-2026-12-30.md](plans/HY-MT3-APEX下一轮性能优化计划-2026-12-30.md)。

本文档及关联报告中的本机路径已脱敏为占位符（如 `<repo>`）；路径中的 `\n` 不是换行。硬件为 RTX 5070 Ti 16 GB、Windows、CUDA 13.3.33、`sm_120a`；主构建目录 `build-hyv3-ab`。本轮改动已在验收收口后提交；所有封存二进制保留、不覆盖。

## 1. 当前状态与基线

- 当前工作树（2026-12-31）：分支 `hymt3`，HEAD `4c9ca4f1a5b1bd467b3782f34bd134d7bd77062b`。N1 已改动产品源码：`src/ops/linear/bf16/bf16_general.cu`、`src/ops/linear/bf16/bf16_vector.h`、`src/runtime/engine/device_profiles.json`；已改测试：`tests/test_device_profile.cpp`、`tests/ops/linear/test_bf16_a16.cpp`、`tests/models/hyv3/test_weight_oracle.cpp`、`tests/models/hyv3/tests.cmake`；新增 N1 探针 `tests/models/hyv3/bf16_rows_probe.{h,cu}`。N2 已改动：`src/ops/kernel/rmsnorm.cuh`、`src/ops/launcher/rmsnorm.cu`、`src/ops/wrapper/rmsnorm.cpp`、`include/ninfer/ops/rmsnorm.h`、`include/ninfer/ops/linear.h`、`src/ops/linear/linear.cpp`、`src/models/hyv3/{program.cpp,experts.h,experts.cpp}`；测试 `tests/ops/test_rmsnorm_quantize.cpp`、新增探针 `tests/models/hyv3/norm_q8_probe.{h,cu}`（已注册 `tests.cmake` 和 `test_weight_oracle.cpp` 钩子）。`third_party/` 未改（`configs/` 后续仅按 2026-12-31 前缀缓存复评更新 IQ2 12 路与 Compact 配置，见下）；验收后已按用户要求提交本轮改动。N3 已完成测量并判停 No-Go：临时 `device_route.cpp` host 计时插桩与日志存档到 `docs/hy-mt3/data/probe-20261231-route-instr/`，产品源码 `src/ops/common/device_route.cpp` 已用 `git checkout --` 还原干净；临时插桩二进制 `build-hyv3-ab/apps/Release/ninfer-serve-n3-instr-20261231.exe`（SHA-256 `ed600c60…`）非产品构建；当前 `ninfer-serve.exe` 为 N5 Q3_K 封存版 `79fd6532…`（N2 `d444a960…` 保留）。
- 换行整理：本轮经 edit 工具改写的 5 个文件（`include/ninfer/ops/linear.h`、`include/ninfer/ops/rmsnorm.h`、`src/models/hyv3/experts.cpp`、`src/ops/wrapper/rmsnorm.cpp`、`tests/ops/test_rmsnorm_quantize.cpp`）已统一回仓库索引的 LF；`git diff --check` 当前无告警。N3/N6 未改产品源码（`device_route.cpp` 插桩已撤回）；`ninfer-serve.exe` 已更新为 N5 Q3_K 封存 `79fd6532…`（见 §3.6.1）。
- N5 Q3_K（2026-12-31，用户已授权 `third_party`，已完成并 Go 采用）：已改 `third_party/ggml-quants/src/ggml-cuda/mmq.cuh`（`async_row_bytes(Q3_K)=128`、仅 16 B copy、`async_tiles_supported` 仅允许 J=16/32/64/128 且 !fallback、`stage_tile_x` 128 B span 与尾行 clamp）、`mmq-load-tiles.cuh`（`ggml_cuda_mmq_load_tiles_q3_K_impl<type,J,fallback,raw_padded>`，按 `phase_stride` 计算每行相位，sync 包装器保持原路径）、`README.ninfer.md`（当前状态同步）、`src/ops/linear/gguf/ggml_bridge_mmq.cuh`（`gguf_matrix/q3_k`/`gguf_moe_matrix/q3_k` key、`async_copy_width<Q3_K>` base%16==0 → 16、默认 MoE 空 schedule 允许 Q3_K；dense Q3_K 仍仅 profile 驱动、未加默认）、`tests/ops/linear/test_gguf_mmq_store.cu`（新增 `compare_q3k_hyv3_async()` 覆盖 gate_up/down 及 J16/32/64/128，`main` 已调用）。产品测试、跨族编译与服务 5×100 均通过（§3.6.1）；新 exe 已封存 `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`，当前 `ninfer-serve.exe` 与它相同。
- N5 IQ2 Q6_K（2026-12-31，用户已授权 `third_party`，已完成并判停 No-Go）：独立探针 `docs/hy-mt3/data/probe-20261231-q6k-async/` 使用真实 IQ2 L0 query/output Q6_K 权重（`[4096,2048]`/`[2048,4096]`，row_bytes 1680/3360）验证 224 B padded span 加载器：tile/full 逐位 0 diff、独立 FP64 Q6_K oracle `rel_rms` 7.1e-8～9.7e-8、memcheck/synccheck/racecheck 0 errors；但 IQ2 decode J16 主核配对中位 0.00%（48/100 胜）、完整产品 −0.34%/0.00%（100 轮），J128 async shared 候选 104,960 B > 设备 101,376 B 无法启用，J64 async 代替 J128 sync 在 1,443 列 query +4.08%（0/25 胜）、output −1.27%（22/25 胜）。按 Op 门槛不接产品、不跑服务；测试过的 `third_party` 补丁保存为 `q6k-async.patch` 并从源码还原（当前 `third_party` diff 仅含 N5 Q3_K 已采用改动），`ggml_bridge_mmq.cuh` 未改，`ninfer-serve.exe` 保持 N5 Q3_K 封存 `79fd6532…`。报告 [IQ2 Q6_K padded cp.async No-Go](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md)；第三项 Q6_K J16 fixup 按条件不启动。
- 产品二进制：旧封存基线 `build-hyv3-ab/apps/Release/ninfer-serve-freeze-20261229-ef7cd450.exe`（SHA-256 `ef7cd45072d642bc60b97708e7d4074787889e0c237b5b47ac3c280ec1182a58`）；N1 封存 `ninfer-serve-n1-freeze-20261231-09cc6ee1.exe`（SHA-256 `09cc6ee14721436bcc1c776cb15bce2a00b3c8c1efd004085b86db4b56f1c6f6`）；N2 封存 `ninfer-serve-n2-freeze-20261231-d444a960.exe`（SHA-256 `d444a960fcfe5dc9f3dbb8a3234d8a7c9ca1656bec4d678e8aa101d100224187`）；N5 Q3_K 封存 `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`（SHA-256 `79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`）为当前产品 exe。临时 NVTX 构建 `ninfer-serve-nvtx-375d94b5.exe` 已不再使用。
- 2026-12-31 64-token KV 前缀缓存复评（当前 N5 封存 `79fd6532…`）：两制品真实制品测试通过；IQ2 12 路 0→1 MiB 5×100 Δwall **−1.118%**（5/5，2σ 0.286%，prefill −5.223%，decode +0.107%），Compact 8 路 **−0.893%**（5/5，2σ 0.367%，prefill −6.254%，decode +0.302%）；IQ2 四运行 110 条均 110/110 stop、无乱码/行数错误；全 110 盲评 + 31 题干净复核的旧 §6.4 严格门槛仍 No-Go（候选独有 severe Q023、实质错误 17 vs 16、偏好 2 vs 3），按用户补充实用标准 Go。已将 `start-ninfer-iq2.ps1`/`start-ninfer-apex-i-compact.ps1` 默认 `-PrefixCacheMiB` 设为 1，`configs/hyv3-iq2-12lane.ini`/`configs/hyv3-apex-compact.ini` 设 `prefix-cache-mib = 1`，同步 `product/hyv3.md` 与索引；全局 `EngineOptions` 默认、APEX-I-Mini、`configs/hyv3-iq2.ini` 仍为 0。报告：[HY-MT3-64token-KV前缀缓存当前构建复评-2026-12-31.md](reports/measurement/HY-MT3-64token-KV前缀缓存当前构建复评-2026-12-31.md)。
- 上一轮基线（24 条真实负载，INT8-G64 KV，temperature 0，top-k 64，max 1024；完整修正账本见归档 handoff §2.1）：

| 指标 | IQ2 12 路 | Compact 8 路 |
|---|---:|---:|
| wall（s） | 25.032 | 28.107 |
| prefill（tok/s） | 8,978.6 | 7,615.0 |
| agg decode（tok/s） | 663.22 | 589.99 |
| TTFT p95（s） | 1.81 | 1.25 |
| peak KV pages | 483 / 488 | 334 / 352 |
| CUDA Graphs | 24 | 16 |

验收复核用冻结 exe 重跑得 IQ2 wall 24.415 s / 680.53 tok/s、Compact 27.64 s / 600.72 tok/s，均 24/24 `stop`、`active_kv_tokens=0`，在动态批次运行波动范围内。

- 上一轮已判 No-Go、不进入产品：共享专家/router 图内并行（2.2 层银行）、候选 7（router tile8/prefill 多 expert/x）、候选 8（residual+RMSNorm）。2.4 NVTX 只读归因确认可干预 commit 上界 IQ2 0.79% / Compact 0.26%，未改 runtime。产品路径没有新增已落地优化。
- 当前证据：验收重跑与复算在 `docs/hy-mt3/data/verify-accept-20261229/`；原始 profile 在 `docs/hy-mt3/data/profile-20261229-{iq2-12,compact8}/`，探针日志在 `docs/hy-mt3/data/probe-20261229-*`。

## 2. 本轮任务与状态（已验收）

| 任务 | 状态 | 目标/证据入口 |
|---|---|---|
| N1 BF16 行复用覆盖审计（非 12 宽 shared + dense0） | 已完成（Go，已采用） | 见 §3.1 与 [N1 报告](reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md)；探针/服务证据 `data/probe-20261230-bf16-rows/`；封存 exe `09cc6ee1…` |
| N2 Compact q8 norm+quantize 融合 | 已完成（Go，两制品采用） | 见 §3.2 与 [N2 报告](reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md)；证据 `data/probe-20261230-norm-q8/`；封存 exe `d444a960…` |
| N3 prefill 分派插桩/缓存 | 已完成：No-Go（不实施缓存） | 见 §3.3 与 [N3 报告](reports/measurement/HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md)；证据 `data/probe-20261231-route-instr/`；IQ2 22,906 次调用共 4.82 ms（0.042% wall），Compact 23,161 次共 4.12 ms（0.030% wall），`device_route_measured` 0 次 |
| N4 条件项：Compact Q3_K gate/up 4-pair | 已完成：No-Go（资源不闭合） | 见 §3.5 与 [4-pair 资源检查报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-gate-up-4pair资源检查-2026-12-31.md)；证据 `data/probe-20261231-q3k-t4/`；T4 min6 有 104 B stack / 248+360 B spill，无 spill 需降到 4 blocks/SM |
| N4 条件项：Compact D128 split cap | 不做（用户 2026-12-31 决定，已关闭） | 用户明确不做 split cap，不再探针/服务验证 |
| N5 `third_party` 授权项 | 第二项 No-Go；第三项不启动 | 计划 §3 N5；第一项 Compact Q3_K prefill padded `cp.async` 已完成产品测试、跨族编译与 Compact 5×100 服务判定（Go，§3.6/§3.6.1，[报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md)）；第二项 IQ2 Q6_K padded `cp.async` 独立探针逐位/oracle/sanitizer 通过但 Op 计时与 J128 资源不闭合，判 No-Go、未接产品、补丁已还原（§3.6.2，[报告](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md)）；第三项 Q6_K J16 fixup 按条件不启动 |
| N6 收尾验证与文档 | 已完成（2026-12-31） | 见 §3.4 与 [N6 报告](reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md)；证据 `data/n6-final-20261231/` |

统一约束与门槛见计划 §2；已判停项不重开。所有 Op/服务证据、原始日志和报告路径按计划 §2/§5 记录到本页。

## 3. 执行账本

| 项 | 状态 | 证据/结论 |
|---|---|---|
| 上一轮验收归档（2026-12-29 轮） | 已完成（2026-12-30） | 验收报告 [HY-MT3-APEX性能提升验收报告-2026-12-30.md](reports/review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)；归档 handoff [HY-MT3-APEX性能提升2026-12-29handoff.md](reports/implementation/HY-MT3-APEX性能提升2026-12-29handoff.md)；探针/基线/links 修正与残留 flaky 日志披露已完成 |
| N1 | 已完成（2026-12-31） | 探针/逐字节/oracle/单测/服务 A/B 全通过；报告 [N1 报告](reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md) |
| N2 | 已完成（2026-12-31，Go） | Op 逐字节/oracle/冷 L2 + Compact/IQ2 服务 5×100 均通过；报告 [N2 报告](reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md) |
| N3 | 已完成（2026-12-31，No-Go） | 真实负载实测 route 分派 host 总耗时 ≤0.042% wall，无可测收益；不实施缓存、不改产品；报告 [N3 报告](reports/measurement/HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md) |
| N4 Q3_K gate/up 4-pair | 已完成（2026-12-31，No-Go） | ptxas 资源检查：T4 同 6-block 档 spill 248/360 B；无 spill 需 128 regs/4 blocks；按计划停止，未写产品代码/未计时；报告 [4-pair 资源检查报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-gate-up-4pair资源检查-2026-12-31.md) |
| N4 D128 split cap | 不做（用户 2026-12-31 决定，已关闭） | 按要求关闭；不探针/不服务验证 |
| N5 Q3_K prefill padded cp.async | 已完成（2026-12-31，Go，已采用） | 探针逐位 0 diff/oracle rel_rms 1.39e-7/三 sanitizer 0/冷 L2 25 轮全胜；产品测试 9+mmq_store+memcheck 0 errors、HYV3 oracle/real artifact PASS、跨族编译 9 组合通过；Compact 5×100 Δwall −5.194%（5/5，2σ 0.205%）、Δprefill −19.336%、Δdecode +0.272%（不利发现，解码设备代码未变）；封存 exe `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`；[报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md) |
| N5 Q6_K padded cp.async / J16 fixup | 第二项 No-Go；第三项不启动 | Op 逐位/oracle/sanitizer 通过，但 J16 decode 主核 0.00%（48/100 胜）、完整产品 −0.34%/0.00%，J128 async shared 104,960 B > 101,376 B；未接产品/未服务，`third_party` 补丁已还原；报告 [IQ2 Q6_K padded cp.async No-Go](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md) |
| N6 | 已完成（2026-12-31） | 两制品 24 条回归 + 轻量 nsys 节点级 profile；N1/N2 新核命中、24/24 stop、active_kv_tokens=0、无报错；报告 [N6 报告](reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md) |

### 3.1 N1 BF16 行复用覆盖（已完成，Go）

- 探针：`tests/models/hyv3/bf16_rows_probe.{h,cu}`，环境变量 `NINFER_HYV3_BF16_ROWS_PROBE=1`；日志 `docs/hy-mt3/data/probe-20261230-bf16-rows/{iq2.log,compact.log}`。Compact 的 shared/dense0 权重不是 BF16，4 个形状全部 `[skip]`，故 N1 只作用于 IQ2。
- 实测（IQ2，冷 L2 25 轮 AB/BA，全部 T=1..12 逐字节 0 diff，48 项 FP64 oracle 全部 PASS）：shared pair 768x2048 T=1 −23.8%、T=3..11 −20.8%～−41.3%（T=2 仅 −3.5%/p90 −0.1%）；shared down 2048x768 T=3..12 −22.3%～−39.8%（T=1/T=2 −0.1%/−0.6% 且 p90 正值）；dense0 pair 6912x2048 T=1..11 −1.9%～−23.5%；dense0 down 2048x6912 BF16 T=1..11 −10.4%～−51.2%；除 shared pair T=2 为 24/25 外均 25/25 胜。
- 产品改动：`bf16_general.cu` 的 `bf16_general_row_reuse_kernel<P,N,K,W,R,Tokens,Out>` 泛化到 4 个形状、T=1..12 模板与 FP32/BF16 输出；profile keys `bf16_fp32_rows/12/2048x768`、`.../768x2048`、`.../6912x2048`、`bf16_bf16_rows/12/2048x6912`；所有 launch 路径强制 `tokens` 1..12；`device_profiles.json`（仅 5070Ti）bands：shared down `[[2,""],[12,"rows"]]`，shared pair `[[1,"rows"],[2,""],[12,"rows"]]`，dense0 pair/down `[[12,"rows"]]`；origin 追加 `N1 BF16 row reuse non-12 and dense0, 2026-12-30`；`Bf16Fp32RowsKernel` 新增 `Bf16Down` 计数。
- 单测/校验：`ninfer_linear_bf16_a16_test` OK（含更新的 Down/Pair 宽度预期与新增 `run_n1_row_reuse_shapes`，日志 `unit-bf16-a16.log`）；`ninfer_linear_add_bf16_a16_test` OK；`ninfer_device_profile_test` passed；默认 `ninfer_hyv3_weight_oracle_test` 在 IQ2 实权重下 PASS（`weight-oracle-iq2-n1.log`；check_ffn 强制新 keys 后覆盖真实 FP64 oracle）。曾发现并修复 pair 对 T>12 误落 T=12 模板的缺陷（测试暴露后已修，最终全通过）。
- 服务 A/B（IQ2 12 路，`configs/hyv3-iq2-12lane.ini`，`real_cand3_minbs5_workload.jsonl` 100 条×5 对，temp 0，max 1024）：A=旧封存 `ef7cd450…`，B=N1 新封存 `09cc6ee1…`；运行目录 `docs/hy-mt3/data/probe-20261230-bf16-rows/service/abab-n1-iq2/`（`summary.md/json`）。两臂均 500/500 `stop`、failed 0；completion A=159740/B=159732（−0.005%，<1%）；配对 Δwall 中位 **−0.458%**（mean −0.511%，σ 0.204%，2σ 0.408%，范围 −0.841～−0.301%，5/5 胜）→ 刚过 2σ；Δdecode 中位 −0.586%（σ 0.273%，2σ 0.546%）；Δprefill 中位 −0.117%；power A 262.04W/B 261.28W，VRAM 14993 MiB。24 条烟雾 A/B 亦过（wall −1.626%，decode −2.003%，completion +0.19%，见 `service/smoke/`）。
- 报告已补：[HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md](reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md)。Compact 未跑 A/B（其无 BF16 路径；N2 服务配对以含 N1 的 `09cc6ee1…` 为基线）；N6/N5 最终构建轻量两制品 profile 已完成（见 §3.4/§3.7）；N1 改动已提交。

### 3.2 N2 D=2048 norm→q8 融合（已完成，Go）

- 实现：`rmsnorm_d2048_bf16x2_kernel<Epilogue, Weight, Quantize>` 增加 `Q8Sink`，通过 `RmsQ8Pairs<2>` 写 q8（512 线程 CTA、FP32 gain、BF16 RNE 与单 FP32 归约不变）；`q8_route` 开放 D=2048 plain，`rmsnorm_quantize_supported` 接受 FP32-gain D=2048 plain。`Program` Scratch 新增 `norm_q8`（`vector_activation_bytes(2048,sequences)`，IQ2 27,648 B / Compact 18,432 B）：input norm 在 `t<=sequences` 且 Q/K/V 同一非 None `gguf_vector_input` 形式时融合并传给 `linear_together`（新增可选 `vector_input`，逐组校验形式）；FFN norm 在 MoE 向量路径 `t<=min(sequences,16)` 融合供 `Experts::run` 可选 `quantized_input` 复用，Compact shared/dense GGUF gate/up 在 Planar 形式复用同一 q8；IQ2 BF16 shared 不消费 q8 但 routed 复用；prefill/matrix 与不匹配形式保持原路径；router 仍读 BF16 norm。
- Op 探针 `tests/models/hyv3/norm_q8_probe.{h,cu}`（`NINFER_HYV3_NORM_Q8_PROBE=1`，日志 `data/probe-20261230-norm-q8/{compact.log,iq2.log}`）：两制品 T=1..12 全部 `out_diffs=0 q8_diffs=0 host_q8_diffs=0`，独立 host q8 覆盖 ±0/全零块/离群值，FP64 oracle 全部 max_ulp=0；冷 L2 25 轮 AB/BA 两制品均 12/12 宽度 p50/p90<0（Compact p50 −37.8%～−52.7%，IQ2 p50 −35.9%～−49.5%，仅 IQ2 T=2 为 24/25 胜且 max +1.6%）。
- 单测/产物：`ninfer_rmsnorm_quantize_test`（新增 FP32-gain D=2048 T=1..12、转置、T=8 graph，`unit-rmsnorm-quantize.log`）与 `ninfer_rmsnorm_test` 均 OK；默认 IQ2 权重 oracle（`weight-oracle-iq2.log`）与 Compact/IQ2 real-artifact 测试（`real-artifact-{compact,iq2}.log`）均 PASS，eager/Graph 与默认/profile 路由 logits 逐位一致；A/B 单请求输出文本相同（`service/output-compare.{log,json}`）。
- 服务 5×100（A=N1 封存 `09cc6ee1…`，B=N2 封存 `d444a960…`，源 `real_cand3_minbs5_workload.jsonl`，temp 0，top-k 64，max 1024）：Compact（`service/abab-n2-compact/`）两臂 500/500 stop、completion +0.043%，配对 Δwall 中位 **−0.598%**（mean −0.589%，σ 0.110%，2σ 0.219%，range −0.738..−0.448%，5/5 胜），Δdecode −0.809%（2σ 0.244%）；IQ2（`service/abab-n2-iq2/`）两臂 500/500 stop、completion −0.033%，Δwall 中位 **−0.232%**（mean −0.292%，σ 0.131%，2σ 0.261%，range −0.457..−0.144%，5/5 胜），Δdecode −0.296%（2σ 0.197%）——IQ2 无回归且同步改善。详细表与限制见 [N2 报告](reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md)。
- N6 轻量两制品 profile 已在 N2 构建完成，最终 N5 补充 profile 见 §3.7；N2 改动已提交。

### 3.3 N3 route 分派 host 开销插桩（已完成，No-Go）

- 方法：在 `device_route.cpp` 中加 `NINFER_ROUTE_PROFILE=1` 才启用的临时 `steady_clock` 插桩，统计 `device_route_schedule` / `device_route_measured` 的线程本地调用数与耗时（宽度 `<=16` / `>16` 两桶）；构建插桩版 serve 后用 24 条真实负载各跑一对（A=N2 封存 `d444a960…`，B=插桩版），两臂均 24/24 `stop`、failed 0。
- 结果：IQ2 12 路 wall 11.508 s，`device_route_schedule` 22,906 次共 4.8231 ms（**0.042% wall**；`>16` 13,475 次 2.9293 ms，`<=16` 9,431 次 1.8938 ms）；Compact 8 路 wall 13.690 s，23,161 次共 4.1196 ms（**0.030% wall**；`>16` 15,002 次 2.7381 ms，`<=16` 8,159 次 1.3815 ms）；两制品 `device_route_measured` 均为 0 次。耗时为含计时开销的保守上界。
- 判定：全部查询即使完全缓存为零也只能省 ≤0.042% wall，远低于计划 <0.5% 上界与可测噪声；不实施缓存，不改变校准 force/换卡/profile 替换语义。临时插桩已从产品源码撤回；产品源码干净，`ninfer-serve.exe` 已恢复 N2 封存版。报告见 [N3 报告](reports/measurement/HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md)。

### 3.4 N6 收尾：两制品 24 条回归与轻量 profile（已完成）

- 回归（当前 N2 封存 `d444a960…`，`workload_20261210.jsonl` 24 条，temp 0，top-k 64，max 1024）：IQ2 12 路 24/24 stop、failed 0，wall **23.873 s**、prefill **9,154.1 tok/s**、agg decode **696.14 tok/s**、TTFT p95 1.74 s、power 248.8/277.6 W、VRAM 14,957 MiB、峰值 KV 页 483/488、active_kv_tokens=0、24 graphs、free 647.0 MiB；Compact 8 路 24/24 stop、failed 0，wall **27.311 s**、prefill **7,568.3 tok/s**、agg decode **607.85 tok/s**、TTFT p95 1.37 s、power 250.2/270.9 W、VRAM 15,343 MiB、峰值页 334/352、active_kv_tokens=0、16 graphs、free 197.0 MiB；无 ERROR/FATAL/OOM。单次回归非配对结论，因果证据仍为 N1/N2 5×100。
- 轻量 nsys 节点级 profile（`--cuda-graph-trace=node --duration=65`，两制品 24/24 stop）：IQ2 `cudaGraphLaunch` 1,932、Instantiate/Destroy 24，graph node events 76,392（distinct 51,312）；Compact Launch 2,708、Instantiate/Destroy 16，events 47,904（distinct 32,192）。IQ2 命中 N1 `bf16_general_row_reuse_kernel`（如 pair 768x2048 T=12 22,795 次 239.49 ms、T=11 23,500 次 238.07 ms；down 2048x768 T=12 22,795 次 143.02 ms）和 N2 `rmsnorm_d2048_bf16x2_kernel<Plain,float,true>`（121,752 次 197.52 ms）；Compact 命中 N2 融合核（260,736 次 425.37 ms），无 N1 核（符合其无 BF16 路径）。`quantize_vector_kernel` 剩余路径 IQ2 184,774 次/159.14 ms、Compact 391,223 次/318.40 ms。
- 5×100 配对沿用 N1/N2 已完成的证据（最终构建 `d444a960…` 为 N2 5×100 的 B 臂，N1/N2 两步链非单次直接配对）；本轮未重复对旧基线直接跑 5×100。报告见 [N6 报告](reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md)。

### 3.5 N4 Compact Q3_K gate/up 4-pair 资源检查（No-Go）

- 目标：把现产品多 token Q3_K gate/up 的 `compact_expert_kernel<Q3_K,true,R=2,T=2,MinBlocks=6>`（80 regs、0 spill、6 blocks/SM）扩为 T=4（同一遍权重解码服务最多 4 个 routed pair）。按计划先只做 ptxas 资源检查，不写产品代码。
- 独立探针（`docs/hy-mt3/data/probe-20261231-q3k-t4/{resource_check.cu,build.bat,build.log,occupancy.log}`，CUDA 13.3.33，sm_120a，`-Xptxas -v`；内核体为生产模板逐行副本，仅放宽 T 断言）：
  - 基线 T2 R2 min6：80 regs、0 stack/spill、6 blocks/SM（24 warps/SM）。
  - T4 R2 min6：80 regs、**104 B stack、248 B spill stores / 360 B spill loads**、6 blocks/SM。
  - T4 R2 min5：96 regs、40 B stack、64/64 B spills、5 blocks/SM。
  - T4 R2 min4：128 regs、0 spill、4 blocks/SM（放弃 min6 占用档，即历史 10–19% 收益所依赖的档位）；T4 R2 min1 为 189 regs/2 blocks；T4 R4 min6 更差（176 B stack、568/616 B spills）。
- 判定：同占用档 spill 明显，无 spill 需降占用；按计划“资源不闭合直接停止”判 **No-Go**。未运行独立计时探针、未做逐字节验证、未改产品源码，也不产生性能收益声明。报告见 [4-pair 资源检查报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-gate-up-4pair资源检查-2026-12-31.md)。

### 3.6 N5 Compact Q3_K prefill MMQ padded cp.async（已完成，Go）

- 授权与范围：用户 2026-12-31 授权 N5。第一项针对 Compact Q3_K prefill MMQ padded 128 B span（110 B block），覆盖 J128/J64/J32/J16、`phase_stride` 与 1,239–1,443 token 真实路由；Op 通过后已接产品候选，未过服务门槛则回退接线。
- 真实数据：`models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`（单文件，payload_offset=180224）中 Q3_K 绝对文件偏移：L5 gate_up `weight/000152` offset 2188935168 B=173015040（128 experts×1536 rows×K2048）、down `weight/000153` offset 2361950208 B=86507520（128×2048 rows×K768）；L24 gate_up 7254295040/down 7427310080；L42 gate_up 12053057024/down 12226072064。真实路由来自 `docs/hy-mt3/data/tuning-20261215/run/measure/d128-mmq-diag-20261217/prefill_routes.bin`，探针 `extract.py` 已提取层 5/24/42/47 的 chunk0(1443)、1(1392)、2(2048)、18(1239)、21(1443)、9(166 token) 到 `routes/`。
- 独立探针：`docs/hy-mt3/data/probe-20261231-q3k-async/`（`probe_q3k_async.cu`、`build.bat`、`build.log`、`extract.py`、`manifest.txt`、`routes/`、`check.log`、`timing.log`、`sanitize-{plain,memcheck,synccheck,racecheck}.log`）。
  - **Tile loader**：生产 sync 与 padded 在 L5 gate_up（stride 8，kbx0=0/3/7）及 down（stride 3，kbx0=0/1/2）对 J=16/32/64/128 全部 `diffs=0`。
  - **Full MoE kernel**：真实 L5 gate_up/down + c2 路由（16384 pairs）J=128/64/32/16、以及 J64 的 c18(9912)/c1(11136)/c0(11544) 全部 `diffs=0`（sync vs async 逐位）。配置 shared：J128 61,952→96,768 B、J64 52,480→78,080 B、J32 48,256→69,760 B、J16 46,144→65,600 B，均 1 block/SM（fallback=false 原档）。独立 host FP64 Q3_K decoder oracle（110 B block hmask/qs/scales/d，按存储权重×D4 q8_1 激活）：`checked=96 max_abs=2.01886e-7 max_ref=1.62157 rel_max=1.25e-7 rms_err=5.90742e-8 rms_ref=0.425512 rel_rms=1.39e-7`，sync 样本 `0.177043` vs ref `0.177043` abs `5.11e-9`。探针首轮 memcheck 报激活越界，定位为探针未分配生产 `kMatrixActivationSlack=128*144 B`，补后 memcheck/synccheck/racecheck 全部 rc=0、0 errors / 0 hazards（见 sanitize 日志）。
  - **冷 L2 25 轮 AB/BA（kernel-only，真实权重与路由，确定性合成 D4 q8_1 激活）**：J128/64/32/16 的 5 个 case 全部 25/25 胜，无单轮退化。J128：gate_up c2 p50 2111.6→1462.9 µs（−30.75%，单轮 pct min/med/max −31.17/−30.67/−24.72），down c2 1106.4→819.9（−25.78%），gate c18 −32.97%，c1 −30.75%，c0 −31.74%。J64：gate c2 −37.06%、down c2 −31.52%、c18 −39.48%、c1 −38.92%、c0 −38.85%。J32：gate c2 −40.19%、down c2 −34.90%、c18 −43.57%、c1 −42.99%、c0 −41.88%。J16：gate c2 −31.03%、down c2 −31.78%、c18 −35.35%、c1 −36.10%、c0 −33.68%。
  - **选路结论**：生产 `select_moe_launch` 以 `ceil(pairs/max_active)` 选 J∈{16,32,64,128}；1,239–1,443 token 的 pairs=9,912–11,544、max_active=128 时平均 78–91，实际选 **J128** 而非 J64；J64 对应 ≤1,024 token（pairs≤8,192），J32 ≤4,096，J16 ≤2,048。已在 c18/c1/c0 真实路由上补测 J64（均 25/25 胜）。
- 产品实现（已写入并完成构建/服务验证）：`mmq.cuh`（Q3_K padded span/16B copy/`async_tiles_supported` 仅 16/32/64/128&&!fallback/tail clamp）、`mmq-load-tiles.cuh`（`ggml_cuda_mmq_load_tiles_q3_K_impl`，`row_block=kbx0+i*phase_stride`，3 个指针点）、`ggml_bridge_mmq.cuh`（q3_k keys、`async_copy_width` base 16B、默认 MoE 空 schedule 含 Q3_K；dense Q3_K 未开默认）、`README.ninfer.md`、`tests/ops/linear/test_gguf_mmq_store.cu`（新增 `compare_q3k_hyv3_async()`：copy width 330/880、默认 async=16 四个 J、exact-size bank slack=0 的 pairs 16384/8192/4096/2048 down + 16384 gate）。
#### 3.6.1 产品验证与服务 5×100（Go）
- 产品验证（2026-12-31 完成，证据均在 `docs/hy-mt3/data/probe-20261231-q3k-async/`）：
  - 构建：`build-test.log`/`build-test.rc=0`（`ninfer_linear_gguf_mmq_store_test`，主要耗时为 `ggml_bridge.cu` ptxas）、`build-ninfer-tests.log` rc=0、`build-serve.log`/`build-serve.rc=0`。新 `ninfer-serve.exe` SHA-256 `79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`，封存 `build-hyv3-ab/apps/Release/ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`；旧 N2 `d444a960…` 保留。
  - 测试：`ninfer_linear_gguf_mmq_store_test` rc=0/49 s，新增 Q3_K K=768 pairs={16384,8192,4096,2048} 与 K=2048 pairs=16384 均 `copy=16` 且 0 diff（`test-mmq-store.log`）；compute-sanitizer memcheck 全量 rc=0、`ERROR SUMMARY: 0 errors`（`memcheck-mmq-store.log`/`.rc`）。9 个 `ninfer_linear_gguf_*` 测试全部 rc=0（`product-linear-tests-summary.log`）；HYV3 weight oracle IQ2 rc=0/PASS（18 s）、real artifact Compact rc=0（11 s）/IQ2 rc=0（12 s）均 PASS。
  - 单文件跨族编译：`src/ops/linear/gguf/ggml_mmq_q3_k.cu` 在 CUDA 12.8 sm_60/61/75/86/89 与 CUDA 13.3 sm_75/86/89/120a 共 9 组合全部 rc=0、每项 44 个设备入口（`crossarch/`）；sm_120a 新增 Q3_K async J16/32/64/128 为 0 spill；sm_75 既有多形态 spill、本次 async Q3_K 未发现新增问题；未在非 120a 运行。
  - 服务：A/B 单请求确定性输出 Compact/IQ2 均 `same_text=True`（`service/output-compare.{log,json}`）。新 exe 24 条回归：Compact 8 路 24/24 stop、wall 26.609 s、decode 624.06 tok/s、prefill 8,962.3 tok/s、TTFT p95 1.18 s、peak pages 334/352、16 graphs、active_kv_tokens=0、VRAM 15,343 MiB、power 253.1/283.2 W；IQ2 12 路 24/24 stop、wall 23.840 s、decode 695.73 tok/s、prefill 9,057.8 tok/s、TTFT p95 1.79 s、pages 483/488、24 graphs、active_kv_tokens=0、VRAM 14,957 MiB、power 251.9/277.1 W；均无 ERROR/FATAL/OOM。IQ2 无 Q3_K 张量，未重跑 5×100。
  - Compact 8 路 5×100 配对（`service/abab-n5q3k-compact/`，A=N2 `d444a960…`，B=N5 `79fd6532…`，`real_cand3_minbs5_workload.jsonl`，temp 0，top-k 64，max 1024，AB/BA 5 对）：两臂 500/500 stop、failed 0，completion A=158,560/B=158,627（+0.042%，<1%）。配对 Δwall 中位 **−5.194%**（σ 0.103%，2σ 0.205%，range −5.338..−5.092，5/5 胜）；Δprefill −19.336%（σ 0.359%，2σ 0.717%，range −19.775..−18.967）；Δdecode **+0.272%**（σ 0.028%，2σ 0.055%，range +0.242..+0.315，5/5 为正；decode ms/token +0.234%）。TTFT p95 中位 0.40→0.33 s，E2E p95 6.12→5.77 s，peak KV pages 280/352 两臂一致、active_kv_tokens=0，Graphs 16 两臂一致，VRAM 15,343 MiB 两臂一致，power avg 258.64→266.70 W。
  - 判定与不利发现：墙钟收益 2.84 s ≈ prefill 收益 2.96 s − decode 增量 0.11 s；decode +0.272% 是 5/5 且超过 2σ 的稳定小幅退化，但解码用 `compact_expert_kernel`/`quantize_vector_kernel`（cubin 610）、`rmsnorm`（71）、`bf16_general`（63）设备代码与 A 字节相同（651/653 cubin 相同；仅 Q3_K MMQ cubin 619 按预期变化，`ggml_fattn` cubin 611 亦 hash 不同但同 `.text` 大小、HYV3 不使用，未进一步归因）。按总体墙钟/prefill 收益判 **Go**，并明确记录 decode +0.272%、平均功耗 +8 W 为不利发现；翻译质量盲评与复跑见 §3.7 与验收报告；非 120a 仅编译验证。报告：[HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md](reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md)。
- 后续 N5 项：IQ2 Q6_K padded `cp.async`（210 B→224 B）见 §3.6.2：已完成独立探针并判 No-Go（未接产品、未跑服务）；Q6_K J16 stream-k fixup 按“前项 Go 且仍占明显比例”条件不启动。

#### 3.6.2 N5 第二项 IQ2 Q6_K dense MMQ padded 224 B cp.async（No-Go）
- 探针与证据：`docs/hy-mt3/data/probe-20261231-q6k-async/`（`probe_q6k_async.cu`、`extract.py`、`manifest.txt`、`info.log`、`check.log`、`timing.log`、`detail.log`、`sanitize-{memcheck,synccheck,racecheck}.{log,rc}`、`q6k-async.patch`）；真实 IQ2 权重 `weight/000051` Q_L0 `[4096,2048]`（row_bytes=1680）与 `weight/000054` O_L0 `[2048,4096]`（row_bytes=3360）。
- 正确性：tile loader J=16/32/64/128 全部 kbx0 0 diff；完整 dense product（J16 T=12/16/64、J32 T=24/64、J64 T=48/128/1443、J128 T=128 同步基线；float/BF16 store/accumulate、fixup/partials_only）逐位 0 diff；独立 FP64 Q6_K oracle `rel_rms` 7.07e-8/9.71e-8/7.57e-8（`max_abs` ≤8.13e-8）；memcheck/synccheck/racecheck 均 rc=0、0 errors/0 hazards（exact-size 权重分配）。
- 资源（`info.log`）：shared J16 42,048→73,792 B、J32 44,160→77,952 B、J64 48,384→86,272 B，均 1 CTA/SM（J16 async 0 spill；J32/J64 async local 24/40 B，J64 sync 原 72 B）；**J128 候选 57,856+18,432+28,672=104,960 B > 设备 101,376 B**，无法启动，补丁仅开放 J=16/32/64（J128 fallback=sync）。
- 冷 L2 25/100 轮 AB/BA：J16 T=12 Q/O 完整产品 25 轮 −0.28%/−0.28%（15/25、14/25 胜），100 轮 −0.34%/+0.00%（60/100、45/100 胜）；J16 主核 100 轮 0.00%/0.00%（48/100）；J32 T=24 主核 −8.02%（79/100，完整产品因 fixup 仅 −1.01%）；J64 T=128 主核 −14.52%（100/100）但非 IQ2 decode 选路；J128 T=1443 同步 Q 275.07 µs / O 322.24 µs（async 不可用）；J128 sync vs J64 async 在 1,443 列 Q +4.08%（0/25 胜）、O −1.27%（22/25 胜）。
- 判定与状态：IQ2 decode J16 无可测收益、prefill J128 资源不闭合、J64 替代无净收益 → **No-Go**；未改 `ggml_bridge_mmq.cuh`（无 `gguf_matrix/q6_k`）、未构建产品、未跑服务；`third_party` Q6_K 补丁已还原（`q6k-async.patch` 可 `git apply --check`），当前 `ninfer-serve.exe` 仍为 N5 Q3_K 封存 `79fd6532…`。报告：[HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md)。

### 3.7 验收补充与收口（2026-12-31）

- N4 D128 split cap：用户明确不做，关闭。
- 最终 N5 两制品轻量节点级 profile（`data/accept-20261231/n6-n5/`）：IQ2 24/24 stop、wall 24.763 s、decode 670.48 tok/s、TTFT p95 1.82 s、peak pages 483、Graphs 24、Launch 1,932、events 76,392；Compact 24/24 stop、wall 27.511 s、decode 602.75 tok/s、TTFT p95 1.21 s、peak pages 334、Graphs 16、Launch 2,695、events 47,904；两制品 failed 0、active_kv_tokens=0、无错误，N1/N2 核与 Q3_K MMQ 命中。
- Compact 5×100 复跑（`data/accept-20261231/n5-5x100/`，A=N2 `d444a960…`→B=N5 `79fd6532…`）：500/500 stop，Δwall 中位 −5.222%（5/5，σ 0.092%，2σ 0.185%）、Δprefill −19.299%、Δdecode +0.171%（4/5 为正，2σ 0.284%）、completion −0.014%、peak pages 280/352、Graphs 16、VRAM 15,343 MiB、power avg 均值 258.22→265.54 W；复跑确认 Go，decode 正差与功耗上升仍为不利发现。
- 翻译质量盲测（三组 24 条真实请求匿名 X/Y，子代理 `deepseek1017` / `huawei-rust/deepseek-v4.1-flash-1017`；`data/accept-20261231/quality/`）：N2→N5 Compact 总分 A=461/B=459（16/24 文本相同，20 平、各胜 2；B 多 1 个 untranslated、A 多 1 个 addition）；旧基线→最终 N5 Compact 16/24 相同、A=460/B=465（B 胜 4）；旧基线→最终 N5 IQ2 14/24 相同、A=451/B=458（B 胜 5）；未见可归因于改动的系统性质量退化，但并发回放有运行间文本波动（同一最终 N5 两次 Compact 采集 8/24 不同），为抽样盲评。非 RTX/`sm_120a` 运行仍未验证（仅编译检查）。
- 验收报告已更新：[HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md](reports/review/HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md)。

## 4. 进度日志

- **2026-12-30** 上一轮验收发现问题并修正文档后通过收口；归档 handoff 与报告、更新 README/链接，建立下一轮计划与本页。
- **2026-12-31** 用户授权 N5。N5 第一项 Q3_K padded `cp.async` 完成独立探针（`probe-20261231-q3k-async/`）：tile/full 逐位 0 diffs、独立 FP64 decoder oracle rel_rms 1.39e-7、memcheck/synccheck/racecheck 0 errors、冷 L2 25 轮 AB/BA 四 J 全部 25/25 胜（−25.8～−43.6%）→ Op 门槛通过；产品候选已写入 `mmq.cuh`/`mmq-load-tiles.cuh`/`ggml_bridge_mmq.cuh`/`README.ninfer.md`/`test_gguf_mmq_store.cu`，默认 MoE async 已含 Q3_K（dense 未开）；随后完成产品构建、测试、跨族编译与服务 5×100（见下条与 §3.6.1）。
- **2026-12-31** N5 Q3_K 完成产品化：`mmq_store` 测试 rc=0/49 s（Q3_K 全部 `copy=16`、0 diff），compute-sanitizer memcheck 0 errors；9 个 linear GGUF 测试、HYV3 weight oracle IQ2 与 Compact/IQ2 real artifact 全 PASS；单文件跨族编译 9 组合通过；新 serve 封存 `79fd6532…`。Compact 5×100 配对 Δwall −5.194%（5/5，2σ 0.205%）、Δprefill −19.336%、Δdecode +0.272%（不利发现；解码设备代码未变），判定 Go 并更新报告/handoff/README/product。
- **2026-12-31** N5 第二项 IQ2 Q6_K padded `cp.async` 完成独立探针并判 No-Go：真实 IQ2 Q/O 权重下 tile/full 逐位 0 diff、独立 FP64 Q6_K oracle rel_rms 7.1e-8～9.7e-8、memcheck/synccheck/racecheck 0 errors；但 J16 decode 主核 100 轮中位 0.00%（48/100 胜）、完整产品 −0.34%/+0.00%（25 轮 −0.28%/−0.28%），J128 async shared 104,960 B 超过设备 101,376 B 上限，J64 async 替代 J128 sync 在 1,443 列 Q +4.08%（0/25 胜）/O −1.27%（22/25 胜）。未接产品、未跑服务，测试补丁保存 `q6k-async.patch` 并已还原，第三项 Q6_K J16 fixup 不启动；报告写入 `reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md`。
- **2026-12-31** launch 启动脚本（`docs/hy-mt3/reference/launch/*.ps1`）统一加 `--default-max-tokens 1536` 并更新显示文案（DryRun 三个脚本均验证 command 含该参数）。N4 Compact Q3_K gate/up 4-pair 完成 ptxas 资源检查：T4 min6 有 104 B stack / 248+360 B spill，无 spill 需 128 regs/4 blocks，按计划直接 No-Go；独立探针日志存 `data/probe-20261231-q3k-t4/`，未改产品源码、未跑计时。
- **2026-12-31** 执行 N1：实现 4 形状 BF16 行复用与 profile bands；IQ2 探针逐字节 0 diff + 48 次 oracle PASS；默认 weight oracle、bf16 A16、linear_add、device profile 单测全过；IQ2 5×100 服务 A/B wall 中位 −0.458%（5/5 胜，2σ=0.408%）→ Go；新 exe 封存 `09cc6ee1…`。N2 完成实验与实现：FP32-gain D=2048 norm→q8 融合、Op 逐字节/oracle/冷 L2、两制品服务 5×100 配对（Compact Δwall −0.598%，IQ2 Δwall −0.232%，均 5/5 胜）→ Go；新 exe 封存 `d444a960…`；N1/N2 报告已写入 `reports/measurement/`，handoff/README/product 已更新。N3 完成 route 分派 host 开销插桩测量：IQ2 22,906 次 4.82 ms（0.042% wall）、Compact 23,161 次 4.12 ms（0.030% wall），`device_route_measured` 0 次 → No-Go，不实施缓存；临时插桩已还原，报告写入 `reports/measurement/`。N6 完成两制品 24 条回归与轻量 nsys profile：IQ2 wall 23.873 s / decode 696.14 / prefill 9,154.1，Compact wall 27.311 s / decode 607.85 / prefill 7,568.3；两制品 24/24 stop、active_kv_tokens=0、Graphs 24/16、N1/N2 新核命中，无报错；报告写入 `reports/measurement/`。

- **2026-12-31（验收收口）** 按用户要求补做最终 N5 两制品轻量节点级 profile（`accept-20261231/n6-n5/`：IQ2/Compact 24/24 stop、wall 24.763/27.511 s、Graphs 24/16）、Compact N2→N5 完整 5×100 复跑（Δwall −5.222%，5/5，2σ 0.185%；Δprefill −19.299%；Δdecode +0.171%，4/5 为正；power 均值 258.22→265.54 W）与两制品 24 条翻译质量盲评（子代理 `deepseek1017`/`huawei-rust/deepseek-v4.1-flash-1017`：旧基线→最终 Compact A=460/B=465、IQ2 A=451/B=458，未见系统性退化；并发回放存在运行间波动）；用户明确 N4 D128 不做并关闭；本轮工作树改动已提交。

## 5. 参考入口

- 本轮验收报告（已收口）：[HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md](reports/review/HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md)
- 验收补充证据：`docs/hy-mt3/data/accept-20261231/`（`n6-n5/`、`n5-5x100/`、`quality/`；`capture_quality_current.py`、`build_blind.py`、`build_blind_generic.py`、`run_profile_n5.sh`）
- 上一轮验收报告：[HY-MT3-APEX性能提升验收报告-2026-12-30.md](reports/review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)
- 上一轮归档：[HY-MT3-APEX性能提升2026-12-29handoff.md](reports/implementation/HY-MT3-APEX性能提升2026-12-29handoff.md)
- 更早归档：[HY-MT3-APEX性能提升2026-12-28handoff.md](reports/implementation/HY-MT3-APEX性能提升2026-12-28handoff.md)
- 下一轮计划：[HY-MT3-APEX下一轮性能优化计划-2026-12-30.md](plans/HY-MT3-APEX下一轮性能优化计划-2026-12-30.md)
- 剩余优化空间评估：[HY-MT3-APEX-剩余优化空间评估-2026-12-29.md](reports/analysis/HY-MT3-APEX-剩余优化空间评估-2026-12-29.md)
- 串行链候选调研：[HY-MT3-APEX-串行链候选调研-2026-12-28.md](reports/analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)
- 下一会话提示词：`docs/hy-mt3/data/handoff/next-window-prompt-2026-12-31.md`（旧 2026-12-30 版保留作历史）
- N1 报告：[HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md](reports/measurement/HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md)
- N2 报告：[HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md](reports/measurement/HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md)
- N1 探针与服务证据：`docs/hy-mt3/data/probe-20261230-bf16-rows/`（`iq2.log`、`compact.log`、`weight-oracle-iq2-n1.log`、`unit-*.log`、`service/abab-n1-iq2/`、`service/smoke/`）
- N2 探针与服务证据：`docs/hy-mt3/data/probe-20261230-norm-q8/`（`compact.log`、`iq2.log`、`unit-*.log`、`real-artifact-*.log`、`service/abab-n2-{compact,iq2}/`、`service/smoke-compact/`、`service/output-compare.*`）
- N3 报告：[HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md](reports/measurement/HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md)
- N3 证据：`docs/hy-mt3/data/probe-20261231-route-instr/`（`device_route.cpp.orig`、`device_route.instrumented.cpp`、`iq2-abab.log`、`compact-abab.log`、`iq2-24/`、`compact-24/`）
- N6 报告与证据：[N6 报告](reports/measurement/HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md)；`docs/hy-mt3/data/n6-final-20261231/`（`{iq2,compact}/regress/`、`{iq2,compact}/profile/`）
- N4 Q3_K gate/up 4-pair 资源检查报告与证据：[4-pair 资源检查报告](reports/measurement/HY-MT3-APEX-Compact-Q3K-gate-up-4pair资源检查-2026-12-31.md)；`docs/hy-mt3/data/probe-20261231-q3k-t4/`
- N5 Q3_K 报告：[HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md](reports/measurement/HY-MT3-APEX-Compact-Q3K-prefill-padded-async-2026-12-31.md)
- N5 Q6_K 报告：[HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md](reports/measurement/HY-MT3-APEX-IQ2-Q6K-padded-async-2026-12-31.md)
- N5 Q6_K 证据：`docs/hy-mt3/data/probe-20261231-q6k-async/`（`probe_q6k_async.cu`、`extract.py`、`manifest.txt`、`info.log`、`check.log`、`timing.log`、`detail.log`、`sanitize-*.log/.rc`、`q6k-async.patch`）
- N5 Q3_K 证据：`docs/hy-mt3/data/probe-20261231-q3k-async/`（探针源码/构建日志、`check.log`、`timing.log`、`sanitize-*.log`、`routes/`、`manifest.txt`、`build-test.log`/`build-test.rc`、`test-mmq-store.log`、`memcheck-mmq-store.{log,rc}`、`product-*.log`、`weight-oracle-iq2.log`、`real-artifact-*.log`、`crossarch/`、`service/`、`elfcheck/`）；真实路由 `docs/hy-mt3/data/tuning-20261215/run/measure/d128-mmq-diag-20261217/prefill_routes.bin`
