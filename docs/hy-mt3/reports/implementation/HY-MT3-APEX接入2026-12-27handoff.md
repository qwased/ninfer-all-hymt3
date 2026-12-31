# HY-MT3 APEX 接入交接（2026-12-26 起）

**（已归档，2026-12-28；后续在行工作见 [handoff.md](../../handoff.md)）本轮目标：把 `Hy-MT3-30B-A3B-APEX-I-Mini` 与 `APEX-I-Compact` 两个 GGUF 接入 HYV3，完成可用的转换、加载、正确性验证和必要的 decode 性能补齐。** 不 requantize、不改 GGUF blocks 的存储语义、不做无关清理。前一阶段（第八轮优化与项目现状修复）已[归档](HY-MT3-第八轮优化2026-12-26handoff.md)；本页只记录本轮实际执行、材料位置和下一步。性能提速的后续工作见[APEX 性能提升计划](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md)。

已完成的代码、artifact 与证据见[APEX 接入已完成清单](HY-MT3-APEX接入已完成2026-12-26.md)；尚未完成项、验证缺口和已测退化见[APEX 接入未完成与风险](HY-MT3-APEX接入未完成与风险2026-12-26.md)。两份清单随本页同步维护，结论以它们为准。

## 1. 复现与核对（本轮已全部执行）

下列步骤是复核本页证据的顺序，不是待办；每一步的结果已记在 §3 与 §4。

1. 在 `<repo>` 执行 `git status --short` 和 `git log -1 --oneline`。本轮起点为 `hymt3` 的 `73ba442c6`（工作树干净，除本轮改动）。若分支或源树已变，先记录差异，再判断下列证据是否仍可用。
2. 核对两个 artifact 是否存在、大小与 SHA，并重新跑一次字节核对：
   ```bash
   <repo>/.venv-hyv3/Scripts/python.exe -m tests.convert.verify_hyv3 \
     --gguf "<llama.cpp-dir>/model/Hy-MT3-30B-A3B-APEX-I-Mini.gguf" \
     --artifact models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer \
     --manifest <临时输出>.json
   ```
   Compact 用同名替换。期望：766 源张量、719 bindings、575 weight objects，全部字节一致，无未解释张量。
3. 用 `build-hyv3-ab` 全量重编受影响目标（`ninfer_ggml_quants` 的 `ggml_bridge.cu` 在改动 `ggml_bridge_compact.cuh` 后约需 26 分钟，其余目标较快）。构建树枝 `build-hyv3-ab` 与 GPU 由主 agent 独占；子任务用独立临时 probe。
4. 依次跑 `ninfer_hyv3_real_artifact_test`、`ninfer_hyv3_engine_real_test`、`ninfer_hyv3_frontend_test`、`ninfer_hyv3_weight_oracle_test`，两个 artifact 各跑一遍；真实 GPU 测试需要空闲 5070 Ti。
5. 用 `ninfer-serve` + `--request-log-jsonl` 读 `server_start.memory`，核对 [产品文档](../../product/hyv3.md) APEX 内存表中的 Mini/Compact 实测值（weights、workspace、`available_after_weights`、KV payload、tables、prompt chunk）。

## 2. 基线与证据位置

### 2.1 源文件与 artifact

| 对象 | 路径 | 字节数 |
|---|---|---:|
| Mini GGUF | `<llama.cpp-dir>/model/Hy-MT3-30B-A3B-APEX-I-Mini.gguf` | 11,276,059,424 |
| Compact GGUF | `<llama.cpp-dir>/model/Hy-MT3-30B-A3B-APEX-I-Compact.gguf` | 14,043,349,792 |
| Mini artifact | `models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer` | 11,280,649,216 |
| Compact artifact | `models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer` | 14,047,939,584 |

- 发布 sidecar（`config.json`、`tokenizer.json`、`tokenizer_config.json`、`generation_config.json`、`chat_template.jinja`）从 `<wsl-home>` 复制到 `<user-home>/AppData/Local/Temp/hymt3-release/`。必须用这里的 `config.json`（`enable_lm_head_fp32: true`）；`gguf_apex_mini_sidecar/config.json` 把它改成了 `false`，转换器会拒绝。
- 两个 GGUF 都是 `hy_v3`、48 层、766 张量，张量名与形状同 IQ2；只有每张量的 GGUF 块类型不同，见[产品文档的格式表](../../product/hyv3.md)。

### 2.2 本轮改动文件

| 文件 | 作用 |
|---|---|
| `tools/convert/hyv3.py` | `_Weight.kinds` 允许集合；`_parameter()` 按实际 `gguf.info(t).type_name` 选 F32/BF16/_gate_up/block_source；`_gate_up()` 与 `validate()` 检查 gate/up 同格式；`_weights()` 列出 IQ2 + APEX 的格式集合 |
| `src/models/hyv3/model.cpp` | `token_embedding` 改 `b.parameter`；output/attention/dense/shared 格式由存储几何决定；`require_input` 用实际 geometry 的 `is_gguf`；`expert_region` 支持 gate/up `{IQ2_S,Q3_K,Q4_K,Q5_K,Q6_K}`、down `{IQ2_S,IQ3_S,Q3_K,Q4_K,Q5_K,Q6_K}` |
| `src/ops/linear/gguf/ggml_bridge_compact.cuh` | compact 专家核显式模板 `Up`；gate/up 增加 Q3_K（`pairs > 8`）；down 增加 Q3_K、IQ2_S；Q4_K gate/up parity 通过但不 dispatch（见风险清单）；2026-12-27 增加 `MinBlocks` 形参，Q3_K gate/up 多 token 取 6（`__launch_bounds__(128, 6)`） |
| `tests/convert/test_hyv3.py` | 保留 IQ2 全部断言，新增 Mini/Compact fixture、格式负例、shape/格式不一致负例 |
| `tests/convert/verify_hyv3.py` | 从 IQ2 专用推广到任意 HY-MT3 GGUF：按源类型推导格式，支持分组 q/k/v 对象、packed gate/up、向量张量与所有 GGML 块类型 |
| `tests/models/hyv3/test_weight_oracle.cpp` | oracle 按 artifact 实际格式解码（新增 Q3_K/Q5_K 解码），attention 覆盖 layer 0/10，MoE 覆盖 layer 1/4/10/45，embedding 对 GGUF 表用容差比较 |
| `tests/ops/linear/test_gguf_compact_kq.cu`（新） | compact 新格式 parity/直接模板启动测试；注册在 `tests/ops/linear/tests.cmake` |
| `configs/hyv3-apex-mini.ini`、`configs/hyv3-apex-compact.ini`（新） | 两个 APEX 部署起点；Compact 2026-12-27 改 22,528 池 |
| `docs/hy-mt3/reference/launch/start-ninfer-apex-i-{mini,compact}.ps1`、`.cmd`（新） | 两个 APEX 就绪启动器；2026-12-27 把上下文/并发/池容量提为变量、打印与参数同源 |
| `docs/hy-mt3/reports/measurement/HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md`（新） | nsys/ncu 归因、探针变体表、服务 A/B 结果与未采纳项 |
| `docs/hy-mt3/product/hyv3.md`、`docs/README.md` | 格式表、转换命令、APEX 配置入口；APEX 内存表已按 `server_start` 实测填写 |

### 2.3 构建与测试命令

```bash
# 构建（VS 2022 generator，CUDA 13.3，sm120a）
cmake --build build-hyv3-ab --config Release --target \
  ninfer_hyv3_real_artifact_test ninfer_hyv3_engine_real_test ninfer_hyv3_frontend_test \
  ninfer_hyv3_weight_oracle_test ninfer_hyv3_executor_test ninfer_hyv3_config_test

# 转换器测试
<repo>/.venv-hyv3/Scripts/python.exe -m pytest tests/convert/test_hyv3.py -q

# 真实 artifact（PowerShell）
$env:NINFER_HYV3_ARTIFACT='models\hyv3\validated\Hy-MT3-30B-A3B-APEX-I-Mini.ninfer'
$env:NINFER_HYV3_TEST_DIR='<user-home>\AppData\Local\Temp\hymt3-release'
build-hyv3-ab\tests\Release\ninfer_hyv3_real_artifact_test.exe
build-hyv3-ab\tests\Release\ninfer_hyv3_engine_real_test.exe
build-hyv3-ab\tests\Release\ninfer_hyv3_weight_oracle_test.exe
build-hyv3-ab\tests\Release\ninfer_hyv3_frontend_test.exe
```

运行时从 `build-hyv3-ab\apps\Release\` 或 `tests\Release\` 目录启动，以便解析同目录 DLL；否则可能报 `0xC0000135`。

### 2.4 测量入口

- `ninfer-serve.exe <artifact> --config configs/hyv3-apex-mini.ini --request-log-jsonl <log>`；`server_start` 记录在 JSONL 第一行，字段 `memory.devices[].weights/sequence/workspace.capacity_bytes`、`memory.available_after_weights_bytes`、`kv_payload_bytes`、`kv_capacity_headroom_bytes`、`cuda_graph_allowance_bytes` 等。
- 显存估算（非实测）：IQ2 权重 12,472.8 MiB；Mini 约 10,755 MiB；Compact 约 13,393 MiB。16 GB 5070 Ti 上 Mini 用 31,232 INT8 池约剩 2.3 GiB；Compact 31,232 池预计超约 0.3 GiB，24,576 临界，20,480 约剩 0.18 GiB。

## 3. 执行状态

| 工作项 | 现状与接续动作 |
|---|---|
| 转换器 | **完成**：允许集合 + 实际类型 dispatch；`pytest tests/convert/test_hyv3.py` **40 passed**，含 IQ2 原断言（766/719/671）与 APEX 新 fixture（719/719/575） |
| 加载器 | **完成**：`src/models/hyv3/model.cpp` 改动已随 `ninfer_model_loading` 编过；两 artifact 的 real/engine/oracle 测试均通过 |
| 两个 artifact | **完成**：Mini 11,280,649,216 B、Compact 14,047,939,584 B；`verify_hyv3` 均 766/719/575 全字节一致 |
| 字节核对工具 | **完成**：`tests/convert/verify_hyv3.py` 已推广到 APEX，Mini/Compact 均通过 |
| compact 专家核 | **完成**：模板 `Up`、Q3_K gate/up（`pairs>8`）、Q3_K/IQ2_S down；parity 56+70 项 0 diffs；25 轮计时与 Q4_K up 不启用结论见风险清单 |
| C++ 构建 | **完成**：`ninfer_ggml_quants`、`ninfer_ops`、`ninfer_model_loading`、`ninfer_model_runtime`、`ninfer_engine`、`ninfer_tests` 与 `ninfer-serve`（23:37，130,288,128 B）均产出；`ninfer_hyv3_executor_test` 与 `ninfer_tests.exe` 里注册的 op 测试均通过 |
| 真实 artifact / engine / frontend | **已通过（2026-12-26）**：两 artifact 各跑 `ninfer_hyv3_real_artifact_test`（BF16 + INT8-G64、eager/Graph、12/13 路 decode、prefix 边界/LRU/容量/KV copy、single-piece prefill）与 `ninfer_hyv3_engine_real_test`（Device/Host/Disk/mixed 分数一致），均 exit 0；`ninfer_hyv3_frontend_test` 用 release sidecar 通过 |
| weight oracle | **已通过**：源码按实际格式改造后，IQ2、Mini、Compact 三个 artifact 均 `PASS`（embedding、Q/K/V/O、dense/shared、routed、logits，FP64 oracle） |
| 显存实测 | **完成（2026-12-26）**：Mini 31,232 池 weights 10,749.1 MiB / KV 1,509.8 MiB (488 pages) / workspace 323.0 MiB / free 2,333 MiB；Compact 20,480 池 weights 13,387.9 MiB / KV 990.0 MiB (320 pages) / workspace 318.8 MiB / free 259 MiB；两者均加载并回答短请求。Compact 24,576 也加载但仅剩 61 MiB，不推荐 |
| 文档 | **完成**：格式清单/转换命令/配置入口、compact 覆盖说明、APEX 实测内存表均已更新；审阅指出的 31 cases 已改 40、三 artifact 表述已改“converter accepts” |
| `git diff --check` / 行尾 | **已通过**：`tests/convert/test_hyv3.py` 已由 CRLF 转回 LF；全树 `git diff --check` exit 0；仅剩 `monitor.pid` 待清 |
| 提交 | **已收口**：本轮改动随本页所在提交入库（`git log -1` 可查） |
| 2026-12-27 内核归因与 Q3_K 占用率 | **完成**：nsys 节点级归因 + ncu 计数器 + 独立探针；`compact_expert_kernel` 加 `MinBlocks` 形参，Q3_K gate/up 多 token 取 6（80 寄存器、0 spill）；parity 三测试 + 真实 artifact 全过；5 对 ABAB wall −1.92%（σ 0.31%）、decode −2.29% |
| 2026-12-27 KV 池与启动脚本 | **完成**：Compact 默认池改 22,528（5 对 ABAB wall −1.09%、TTFT p95 3.32→1.39 s、e2e p95 12.66→11.42 s）；`configs/hyv3-apex-compact.ini` 与两个 APEX 启动脚本已与打印/参数同步（原 `--max-context 10240` 与 Mini `--kv-capacity 32768` 不一致已修） |

## 4. 进度日志

- 2026-12-26 开轮。已确认两个 GGUF 的路径、大小、766 张量、`hy_v3` 几何与前端 sidecar 与 `<wsl-home>` 一致；据此直接实施，不再重做架构评估。
- 2026-12-26 转换器改造。`_Weight.kind` → `kinds: tuple[str, ...]`，覆盖 IQ2/Mini/Compact 的每张量格式集合；`_parameter()` 按 `gguf.info(...).type_name` 实际类型选择 F32/BF16/`_gate_up`/`block_source`；`validate()` 在读取权重前校验类型集合与 gate/up 同格式；`_gate_up()` 自身也拒绝两 bank 格式不一致。`text_config()` 不放宽 `enable_lm_head_fp32`。
- 2026-12-26 转换器测试。子代理 B 在 `tests/convert/test_hyv3.py` 新增 Mini/Compact fixture 与负例；`pytest tests/convert/test_hyv3.py -q` → **40 passed in 4.73 s**（无 failed/skipped/xfail）；IQ2 fixture 的 `(766, 719, 671)` 仍通过；APEX 两个 fixture 的 `719 parameters / 719 bindings / 575 weights` 通过。
- 2026-12-26 artifact 生成。sidecar 复制到 `<user-home>/AppData/Local/Temp/hymt3-release/`；`--device cpu` 转换（默认 CUDA 在该 venv 不可用）：Mini 22.0 s、Compact 25.4 s，579 objects、1 file。文件大小 11,280,649,216 / 14,047,939,584 B。
- 2026-12-26 字节核对。`tests/convert/verify_hyv3.py` 原为 IQ2 专用，已推广：源类型决定期望格式；分组 q/k/v 用一个对象、各参数按自己的元素区间比较；packed gate/up 与交错专家 bank 按 expert 半区比较；一维 norm/router bias 单独处理。Mini：`matched_bytes=11,270,929,920`，格式计数 Q3_K 226 / Q4_K 138 / Q5_K 30 / IQ2_S 84 / Q6_K 1 / F32 287；Compact：`matched_bytes=14,038,220,288`，Q4_K 220 / Q6_K 145 / Q3_K 114 / F32 287。两者均 766 源张量、719 bindings、575 对象，无未解释张量。
- 2026-12-26 加载器改造。`token_embedding` 由 `b.direct(...,BF16)` 改为 `b.parameter`（`ops::embedding` 已对 GGUF 表走 `gguf_embedding`）；output head、attention q/k/v/o、layer-0 dense、shared FFN 都改为按存储几何绑定（不再写死格式），`require_input` 的 A8 要求由 `reader.geometry(...).format` 的 `is_gguf` 决定；`expert_region` 支持集合扩到 Q3_K/Q4_K/Q5_K/Q6_K。`nan` 等无关路径未动。
- 2026-12-26 compact 专家核（子代理 A）。`compact_expert_kernel` 改为 `<type, Up, R, T>`，`Up` 显式区分 gate/up 与 down；gate/up 新增 Q3_K、down 新增 Q3_K 与 IQ2_S；Q4_K gate/up 模板已实现并 parity 通过，但 5070 Ti 25 轮比 generic 慢 0.7–9.0%，**不接入产品 dispatch，保留 generic**。Q3_K gate/up 单 token（`chunk=1, pairs<=8`）比 generic 慢 15.5–17.5%，dispatch 只接管 `pairs>8`。parity：独立 probe 56 项 + 测试 TU 70 项，全部 0 diffs（K=2048/N=768 gate/up；K=768/N=2048 down；chunk 1/2；部分 active pair；乱序 active/sorted）。计时见风险清单。
- 2026-12-26 文档与配置。新增 `configs/hyv3-apex-mini.ini`（12 lanes、31,232 INT8）与 `configs/hyv3-apex-compact.ini`（8 lanes、20,480 INT8）；产品文档新增 IQ2/Mini/Compact 逐张量格式表、APEX 转换命令、APEX 实测内存表与“未测吞吐/质量”的限制；`docs/README.md` 的 HYV3 描述已改。
- 2026-12-26 构建。`build-hyv3-ab`（VS 2022 + CUDA 13.3，sm120a）重编：`ninfer_ggml_quants`（含 compact 头，约 26 分钟）、`ninfer_ops`、`ninfer_model_loading`、`ninfer_model_runtime`、`ninfer_engine`、`ninfer_tests` 与 `ninfer-serve`（23:37，130,288,128 B）均已产出。
- 2026-12-26 运行时验证。config/executor/compact/frontend 测试 exit 0；`ninfer_hyv3_real_artifact_test` 与 `ninfer_hyv3_engine_real_test` 对 Mini、Compact 均 exit 0（BF16/INT8-G64、eager/Graph、12/13 路、prefix、single-piece prefill；Device/Host/Disk/mixed 分数一致）；`ninfer_hyv3_weight_oracle_test` 对 IQ2/Mini/Compact 均 PASS。
- 2026-12-26 weight oracle 适配。FP64 oracle 原按 BF16 判据比较 dense/shared 与 logits；APEX 的 Q4_K/Q5_K/Q6_K 投影会量化激活到 q8_1，已改为按 `is_gguf(qtype)` 选择 `kGgufProjection`/`kRoutedChain`（输出头同样处理），并把 GGUF 融合 SwiGLU 与两个单投影的逐字节比较改为同数值判据（非 BF16 路径）。三 artifact 均 PASS。
- 2026-12-26 显存实测。`server_start.memory`：Mini 31,232 池 weights 10,749.1 MiB、KV 1,509.8 MiB (488 pages)、workspace 323.0 MiB、free 2,333 MiB；Compact 20,480 池 weights 13,387.9 MiB、KV 990.0 MiB (320 pages)、workspace 318.8 MiB、free 259 MiB。两者均回答一条短请求（`finish_reason: stop`）。Compact 24,576 也能加载但只剩 61 MiB，保持 20,480 为默认。
- 2026-12-26 静态审阅处置。审阅指出：新 compact 路径无设备门控、output head 仍用 BF16 判据、新 CUDA 测试无 GPU 时返回 0、文档旧状态。已修：测试无设备返回 77；oracle 输出头按 GGUF 判据；文档 31 cases→40、三 artifact 表述改为 converter accepts、compact 覆盖段与内存表更新。设备门控按现有 compact 约定保留 shape 门（与既有 IQ2_S/IQ3_S/Q4_K 一致）；独立子代理单文件编译矩阵 70/70 通过（sm_60/61/70/75 CUDA 12.8，sm_75/80/86/89/120a CUDA 13.3，0 spill，down 6144 B shared），但未在其他卡上运行（报告：[HY-MT3-APEX-compact核跨架构编译验证2026-12-26.md](../measurement/HY-MT3-APEX-compact核跨架构编译验证2026-12-26.md)）。

- 2026-12-27 内核归因（nsys 节点级）。`--trace=cuda --cuda-graph-trace=node` 包住 Compact 8 路回放：总内核时间 28,546 ms；decode MoE Q3_K gate/up 6,444 ms（22.6%，67.3 µs/次）、Q3_K down 3,395 ms（11.9%）、dense vec 投影 5,601 ms（19.6%）、attention 4,425 ms（15.5%）、prefill MMQ 4,080 ms（14.3%）、Q4_K gate/up 1,569 ms（5.5%）、router 1,219 ms（4.3%）、Q4_K down 841 ms（2.9%）。发现基线 exe 实际在跑 compact Q4_K gate/up，而 HEAD 源码不 dispatch（二进制/源码不一致），从 HEAD 重编会把 Q4_K gate/up 切回 generic。报告：[HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md](../measurement/HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md)。
- 2026-12-27 Q3_K 探针与 ncu。独立 nvcc 探针（`docs/hy-mt3/data/probe-20261227-q3k/`）全部变体逐位 0 diffs；ncu：Q3_K gate/up 90.4 µs、DRAM 58.7%、127 寄存器、4 blocks/SM、31.2% 活跃 warp、long_scoreboard 51.7%——**延迟/占用率受限**，不是带宽打满。只加 `__launch_bounds__(128,6)`（127→80 寄存器、0 spill、4→6 blocks）即 −10…−19%；流式重写无必要；down 核（72 寄存器、9 blocks）无不优于基线的变体，保持现状；R=1、min8（有 spill）、Once 变体均退化。
- 2026-12-27 产品改动与构建。`ggml_bridge_compact.cuh`：`compact_expert_kernel` 增加 `MinBlocks = 1` 模板形参，Q3_K gate/up 多 token 路径取 6；重编 `ninfer-serve`（`5823d26f…`，130,279,936 B）与 `ninfer_tests`。`ninfer_linear_gguf_compact_kq_test` / `_moe_compact_test` / `_vector_rows_test` 与 `NINFER_HYV3_ARTIFACT=…Compact.ninfer ninfer_hyv3_real_artifact_test` 全部通过（0 值差异 / PASS）。
- 2026-12-27 服务端 A/B（24 真实请求、8 路、temp 0、5 对交错；证据 `docs/hy-mt3/data/verify-20261227-q3k/`）。新核 vs 基线（同 20,480）：wall −1.92%（σ 0.31%，5/5）、decode −2.29%、聚合 573.0→584.2 tok/s；22,528 池 vs 20,480（同新 exe）：wall −1.09%（σ 0.41%，5/5）、TTFT p95 3.32→1.39 s、e2e p95 12.66→11.42 s；合并：wall −3.24%（σ 0.24%，5/5）、decode −3.69%、聚合 572.4→591.1、TTFT p95 3.43→1.39 s。每对 24/24 stop、零失败，completion 总量差 +0.05%。注：第一行是净效应（含 Q4_K gate/up 从 compact 切回 generic，探针在 ±7% 内且方向不一致，未单独测）。
- 2026-12-27 配置与启动脚本。`configs/hyv3-apex-compact.ini` 的 `kv-capacity` 改为 22528（加载后剩 161 MiB，20480 为 259 MiB，24576 为 61 MiB）；`start-ninfer-apex-i-compact.ps1` 原半成品 `--max-context 10240 --kv-capacity 22528` 与注释/打印/配置不一致，已改为 20480/22528 并把三项提为变量、打印与参数同源；`start-ninfer-apex-i-mini.ps1` 同类的 `--kv-capacity 32768` vs 配置 31232 已修。
- 2026-12-27 计划 P1 命令问题：`--source workload_20261210.jsonl --count 100` 不成立（该源 36 行，`bench_throughput.py` 在 `len(samples) < count` 时直接报错）；100 条的源是 `real_cand3_minbs5_workload.jsonl`（110 行），不是同一负载。本次 A/B 用 `--count 24` 与基线表一致。
- 2026-12-27 dense vec 投影探针（反例，已回退）。`docs/hy-mt3/data/probe-20261227-vec/`：基线实例化生产 `vec::kernel`，变体为同函数体加 `__launch_bounds__(128, MinBlocks)`。发现基线在 Q4_K T=7 上只用 96 寄存器且有 8 B 局部溢出，`min4`（128 寄存器）在孤立探针里快 10–67%（o_proj 34.0→13.2 µs、l0_down 42.2→24.8、T=8 o_proj 30.8→13.0），全部 0 diffs。接入 `launch_k` 并重编后逐位全过，但 5 对服务 A/B Δwall +0.11%（σ 0.31%，无收益）；nsys 复核（`profile-20261227-vec/`）按同形参逐实例比：图内 Q4_K T=8 dense 仅 10.5→9.9 µs（−5.7%）、Q6_K T=8 7.5→7.5 µs（0%），说明图内 o_proj 本来就只 10.5–12.9 µs（非探针的 30–34 µs），PDL 预取与相邻核重叠已把延迟盖住。已 `git checkout` 回退 `ggml_bridge_vec.cuh` 并重建（`c53067d7…`，无 `kernel_min` 符号；三逐位测试 + 真实 artifact 重跑全过；1 对复核对 `5823d26f` 为 +0.20%）。教训：nsys 内核时间占比不等于墙钟可回收量；探针必须在 GPU 时钟预热后测（空闲卡 195 MHz，同一核 24 vs 52 µs），且 22,528 池把主形状从 T=7 换成 T=8，跨池不能按同名内核对比。

## 5. 本机注意事项

- **构建树与 GPU 归属**：`build-hyv3-ab` 和 5070 Ti 只归主 agent；子任务另建 `<workspace>/probe-*` 和独立 nvcc 目标。改 `ggml_bridge_compact.cuh` 会触发 `ggml_bridge.cu` 全量重编（实测 26–45 分钟），不要在小改动上反复触发。后台构建要用 PowerShell `Start-Process -WindowStyle Hidden` 脱离工具会话，否则工具调用结束时 nvcc/cicc 会被一并终止（`.log` 只剩 nvcc 命令行）。
- **服务端 A/B 的 exe 必须同目录**：把基线副本放到 `docs/…` 会因缺 `av*.dll` 以 0xC0000135 启动失败；基线副本要放 `build-hyv3-ab/apps/Release/`（现有 `ninfer-serve-base-870cb2df.exe` 即 2026-12-27 基线）。
- **sidecar 路径在 WSL**：`<wsl-home>` 可直接按 Windows 路径读取；先复制到本地 temp 再传给 `--model`。不要用 `gguf_apex_mini_sidecar/config.json`（`enable_lm_head_fp32=false`）。
- **转换默认用 CPU**：当前 `.venv-hyv3` 的 torch 在该会话报告 CUDA 不可用；`--device cpu` 转换两 11–14 GB 文件各约 22–25 s，足够。
- **文档已按实测填表**：`docs/hy-mt3/product/hyv3.md` 的 APEX 内存表已填入 Mini/Compact 的 `server_start` 实测值；31,232/20,480 是已验证可加载的起点，但不等于已验证吞吐。
- **旧 handoff 已归档**：第八轮的完整交接在 `reports/implementation/HY-MT3-第八轮优化2026-12-26handoff.md`；第八轮的 P1/P4、修复与质量结论仍以该归档和 `reports/implementation/HY-MT3-第八轮优化与收口报告-2026-12-26.md` 为准，本轮不回退它们。
- 收口条件（`git diff --check`、真实 artifact/engine/frontend、weight oracle 和两个 artifact 的 `server_start` 实测）均已满足；2026-12-27 已补测 Compact/Mini 服务端吞吐（24 条真实负载，temperature 0；Compact 8 路 581.5 tok/s 聚合、Mini 12 路 706.1，见[产品文档](../../product/hyv3.md)），翻译质量仍未测；compact Op 的计时只代表 Op 层。
