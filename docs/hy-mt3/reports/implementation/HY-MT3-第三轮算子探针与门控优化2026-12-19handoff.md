# HY-MT3 第三轮算子探针与门控优化交接文档（已归档终版快照）

> 归档时间：2026-12-19 21:46 +08:00（原第三轮 `handoff.md` 终版，由第四轮 [交接归档](HY-MT3-第四轮优化与终止2026-12-19handoff.md) 接替）
> 原更新时间：2026-12-19 20:20 +08:00（**第三轮闭环收口 + 相关单测/sanitizer 通过 + 真实负载/翻译质量交付验证；全量 `ctest` 其余套件与跨架构运行未覆盖**）
> 用途：归档第三轮分批提交内容、单测编译验证结论与后续独立审阅要点。
> 历史归档：[第二轮归档](HY-MT3-第二轮算子极限优化2026-12-19handoff.md) | [第一轮归档](../measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md)
> 第三轮计划 / 报告：[第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md) | [第三轮优化报告](HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md)

## 1. 当前基线、环境与保留产物

- **分支 / 基线**：`hymt3`，本轮改动基于 `538cdf2b7` 分批提交（**禁止改动** `third_party/` 与 `src/ops/linear/gguf/ggml_bridge_vec.cuh`）。
- **硬件 / 工具链**：RTX 5070 Ti（16 GB, `sm_120a`, 70 SMs, 48 MB L2）、CUDA `v13.3.33`、VS2022、`ncu 2025.1.1`、`nsys 2026.1.3`。
- **模型 / 测试套件**：`models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`、`docs/hy-mt3/data/verify-20261219/tools/run_case.py`、`docs/hy-mt3/workload-suite/data/workload_20261210.jsonl`。
- **保留对照可执行文件（`build-hyv3-ab/apps/Release/`，严禁覆盖）**：
  - `ninfer-serve-4w-b2.exe`（HEAD `538cdf2b7` 干净基线，本轮 A/B 直接对照臂）
  - 其余历史存档臂：`ninfer-serve-054fa.exe`、`ninfer-serve-4w-b1.exe`、`ninfer-serve-d2ed.exe`

## 2. 本轮已完成工作

1. **前置核查与旧文档口径修正**：
   - 核实 `e4-ncu/*.ncu-rep` SASS：确认 `IQ2_S up (<22>)` 0 SMEM / 0 local / 64r、`Q4_K down (<12>)` 仍在 HEAD `538cdf2b7` 保留 8 B local stack 帧（`IADD R1, R1, -0x8; STL; LDL`），且 `bank_ld=148,510` 被 `long_sb=21.88` 掩盖。
   - 清理 [第二轮报告](HY-MT3-第二轮算子极限优化与审阅闭环报告-2026-12-19.md)、[第三轮计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md)、第二轮交接快照与第三轮报告口径：统一 12 路稳态 `graphId=71`（`3.5330 / 2.4886 / 1.9556 ms/step`）、`#3` 关闭（`0.1975 ms/step`）、`d2ed9738e` 干净 A/B（`-0.0582 / -0.0224 ms`）、`1 路 -6.93%` 为 4w 总收益而 `batch <= 2` 净据为 `2 路 -5.16%`。
2. **独立冷 L2 探针与 `ncu` 归因**（归档 `docs/hy-mt3/data/probe-20261219-r3/`，全部 `0 diffs`）：
   - **证伪 12 路通用 `IQ2_S up`**：SMEM LUT（4 KB / 2 KB / 8 KB / split）、`__constant__`、`__ldg`、`coop8`、`align_word`、`FastN2`、`W=2`、`exact grid`、`T=4` 全部未过 ≥5% 判停线，`v0_base`（`64r, 0 SMEM`）保持全局最优。
   - **挖出 3 项门控隔离小赢点**：`IQ2_S up` `chunk==1 && pairs<=8` 走 `R=4,T=1`（`lane1` `-10.39%`, `63r`）；`down 3w` 标量化 `pair0/pair1` 消 `local 8→0 B`（卫生修复，冷 L2 探针平）；`IQ3_S down` `pairs=96` 走 2 KB 原始 SMEM LUT（`r10_like` `-6.52%` vs `d0` / `-8.01%` vs `d1`，`ncu -5.29%`，`skewed_64 -2.89%`，`lane1/2/4` 退化 `+1.9% ~ +11.6%`）。
- **当前构建产物（`build-hyv3-ab/`）**：
  - `ninfer-serve.exe` 于 `15:12`（`task-323`）完成构建并通过 `task-348/375/419/429` 端到端/生产 `ncu` 验收（生产算子代码此后**无逻辑改动**，仅补注释）。
  - `ninfer_tests.exe` 已于 `17:29`（`task-511` 续作）完成重编链接，通过扩展版 `ninfer_linear_gguf_moe_compact_test`、`ninfer_linear_gguf_mmq_store_test`、`ninfer_softmax_attention_test --d128-only` 及 `initcheck`/`racecheck`/`memcheck`/`synccheck`。
- **本轮源码与测试改动（均已校验 LF / `CR=0`）**：
  - `src/ops/linear/gguf/ggml_bridge_compact.cuh`（`+46/-17`, LF）：`compact_expert_kernel<IQ2_S, 4, 1>`（保留 `p.pairs <= 8` 并补充单 token 防线注释，澄清 768 宽 down 用 lanes `0..23`、2048 宽 up 用全部 32 lanes）、`compact_expert_down_3w_kernel`（`pair0/pair1` 消 8 B local + `IQ3_S` `p.pairs >= 96` 2 KB SMEM LUT）。
  - `src/ops/softmax_attention/dense/causal_cache/d128_attention.cu`（`+6/-0`, LF）：`d128_attention_decode_4w` 补零 `wb` 行 `8..15`。
  - `tests/ops/linear/test_gguf_mmq_store.cu`（`+79/-16`, LF）：修复 P1-4 未对齐 `+8 B` 假通过并扩展 `k={2048,4096,8192}` 与 `k=2560` MoE 用例。
  - `tests/ops/linear/test_gguf_moe_compact.cu`（`+84/-29`, LF）：`down_case` 缓冲清零；重构 `routing_for` 按 `expert` 建 `bounds`（修复 `pair_ids` 单参数构造的 Most Vexing Parse），新增 `tokens=11`（`pairs=88`，紧邻 `>=96` 门控下沿）、`tokens=16`（`p.pairs==128`）、`experts=128, tokens=16`（`active_count=128` 满网格）、`SkewedOddTail` 与 `SingleExpert` 用例。

## 3. 已完成验收检查与剩余待办

- **已完成的独立审阅检查（1–4 项核心闭环，现行构建 `task-323` 重测通过）**：
  1. **[P0-R1] `s_grid` SMEM 与寄存器核验（已通过）**：`cuobjdump`（`ggml_bridge.obj`）确认 `<21, 1>` 为 `REG:56 STACK:0 SHARED:9216`（静态 `8,192 B`，`s_grid` 与 `s_red` 无覆盖）；`<12, 0>` 与 `<21, 0>` 均为 `REG:56 STACK:0 SHARED:7168`（成功消除 8 B local 栈帧）；`<22, 2, 2>` 为 `REG:64 STACK:0 SHARED:1024`。`<22, 4, 1>` 编译为 `REG:48 STACK:8 SHARED:1024`（单次 8 B 指针溢出，1 路端到端仍提速）。
  2. **[P1-4 & 卫生] `test_gguf_mmq_store.cu` 与 `test_gguf_moe_compact.cu` 修复及 LF 化（已完成）**。
  3. **[P1-2 & P0-R2] 全部相关单测与 `compute-sanitizer`（`task-341` 全通过，0 errors / 0 hazards）**：
     - `ninfer_linear_gguf_moe_compact_test`：`0` 差异通过（含 `vec_gate` 与 CPU scalar bit-exact 对照），`compute-sanitizer --tool initcheck` **`0 errors`**，`--tool racecheck` **`0 hazards (0 errors, 0 warnings)`**。
     - `ninfer_softmax_attention_test --d128-only` + `compute-sanitizer --tool initcheck`：通过（`0 errors`）。
     - `ninfer_linear_gguf_mmq_store_test`、`ninfer_kv_int8_d128_test.exe`、`ninfer_gguf_moe_geglu_test.exe`：全部通过。
  4. **[P1-1] `IQ3_S down` `pairs=64..96` 交叉探针与首轮端到端 A/B（已完成并收紧门控）**：
     - 独立冷 L2 探针 `probe_iq3s_xover.exe`（已归档 `docs/hy-mt3/data/probe-20261219-r3/probe_iq3s_xover.cu` 与 `stdout_xover.txt`, 25 轮交错, `0 diffs`）实证：`pairs=64..80` 高分散路由（`active=40..56`, avg `1.14..1.67`）最高退化 **`+4.22%`**（`p64_a48: 52.35→54.56 µs`）与 **`+1.75%`**（`p72_a56`），而 **`pairs=96`** 在 `active=20/52/64` 均获益（**`-6.78% / -1.10% / -1.64%`**）。据此已将门控收紧为 `p.pairs >= 96`。
     - 收紧前首版（`p.pairs>=64`, `task-275`, 归档 `docs/hy-mt3/data/verify-20261219-r3/`）交错 A/B：`l1 -0.94%`（`-0.0553 ms`）、`l2 -0.00%`、`r10 -1.55%`（`-0.1845 ms`）、`replay24 -1.49%`（`-0.1851 ms`）。
- **进行中 / 剩余收尾待办** -> **已全部闭环完成（见下方 5–6 项）**：
  5. **最终同工具链双二进制（`p.pairs >= 96`）端到端 A/B（已完成，`task-348`，归档 `docs/hy-mt3/data/verify-20261219-r3-p96/`）**：
     - **`l1`（1 路, `n=6/臂`）**：`5.8941 → 5.8186 ms/round`（med **`-1.28%`, `-0.0755 ms`**, mean `-1.28%`, wall `-0.17%`）；
     - **`l2`（2 路, `n=6/臂`）**：`6.5561 → 6.5370 ms/round`（med `-0.29%`；剔除 `cand-g2 r1` 两路合并 prefill 异常轮后同 133 轮中位 `6.5462`，`-0.15%` 持平）；
     - **`r10`（12 路, `n=6/臂`）**：`11.9655 → 11.8094 ms/round`（med **`-1.30%`, `-0.1561 ms`**, mean `-1.10%`, wall **`-1.83%`**；6 轮/臂非 token 配对：base `5×136/1561 + 1×135/1554`，cand `2×136/1561 + 3×135/1554 + 1×135/1558`，中位不是配对估计）；
     - **`replay24`（24 并发, `n=3/臂`）**：`12.3818 → 12.2945 ms/round`（med **`-0.71%`, `-0.0873 ms`**, mean `-1.14%`, wall `-0.25%`；同 `busy=9.47/rounds=1747` 的 `r1` 实降 `0.087 ms`，`cand-r3` 受 `avg_busy=9.09` 偏低贡献）；全部时钟/温度正常、`failed=0`。
  6. **生产 `ncu` 抽检与报告定稿（已完成，`task-375/419/429` + 文档收口）**：
     - `Q4_K <12, 0>`（`r10` 10 样本）：`regs=56, smem=6,144 B, occ=12/14, dur=36.35–46.94 µs, STL=0 / LDL=0 / IADD R1=0`；
     - `IQ3_S <21, 1>`（`r10` `--ncu-skip 3025`, 6 样本）：`regs=56, smem=8,192 B, occ=12/11, dur=40.67–45.09 µs, STL=0 / LDL=0 / IADD R1=0`；
     - `IQ2_S <22, 4, 1>`（`l1` 4 样本）：`regs=48, smem=0, occ=10/32, dur=16.13–17.31 µs`（SASS 含单处 `STL=8 / LDL=8`，但比旧 `<22, 2, 2>` 快且 1 路端到端提速 `-1.28%`）；
- **扩展单测与审阅 P2 收口（已完成，`task-511` 续作，归档 `docs/hy-mt3/data/verify-20261219-r3-p96/task511/`）**：
  7. **`task-511` 编译、边界单测实跑与 sanitizer（所列检查通过）**：
     - 定位并修复前次断联遗留的 `test_gguf_moe_compact.cu:112` Most Vexing Parse（`std::vector<int> pair_ids(std::size_t(pairs))` 被解析为函数声明导致 6 个编译错误），改为 `static_cast<std::size_t>(pairs)`；同时补齐审阅建议的 `tokens=11`（`pairs=88`）与 `experts=128, tokens=16`（`active_count=128`）用例，并澄清 `ggml_bridge_compact.cuh:9` 注释、在 `docs/hy-mt3/README.md` 补第一/二/三轮报告入口。
     - 功能实测（`17:29` 新 `ninfer_tests.exe`）：13 组路由配置 × 3 算子共 39 项比较全部 **`0 values differ`**，CPU scalar SWIGLU / weighted-rows `memcmp` 全过，退出码 `0`。
     - `compute-sanitizer`（新二进制重跑）：`initcheck` **`0 errors`**（40 s）、`racecheck` **`0 hazards (0 errors, 0 warnings)`**（80 s）、`memcheck` **`0 errors`**（40 s）、`synccheck` **`0 errors`**；同一 `17:29` `ninfer_tests.exe` 记录为复跑 `ninfer_linear_gguf_mmq_store_test` 与 `ninfer_softmax_attention_test --d128-only` 均退出码 `0`（`task511/` 原归档未保存原始 stdout；2026-12-19 交付已在 `docs/hy-mt3/data/delivery-20261219/tests/` 补齐）。
     - 证据边界：`task511/` 原归档未保存 `mmq_store`、`d128`、`kv_int8_d128` 的最终 stdout（交付复跑已补，见第 5 节）；`ncu-*/service.log` 均报应用退出码 `1`（`service.err` 显示请求完成，原因未解释）；MMQ 测试的 `run_route` 仍以 base 0 计算 `run.async`，未断言运行时 route ID。
     - `cuobjdump`（`17:25` `ggml_bridge.obj`）复核：`<12,0>` / `<21,0>` `REG:56 STACK:0 SHARED:7168`、`<21,1>` `REG:56 STACK:0 SHARED:9216`、`<22,2,2>` `REG:64 STACK:0`、`<22,4,1>` `REG:48 STACK:8`，与 `task-323` 完全一致。
     - 编译耗时备注：`ggml_bridge.cu` 在本机 CUDA 13.3 `sm_120a -compress-mode=size` 下单文件需约 26 分钟（`cicc` ~12 min + `ptxas` ~14 min），勿用短超时同步等待。
- **审阅质询 4 项核查结论（只读核查完毕）**：
  - **#1 `<22,4,1>` 8 B spill & `p.pairs<=8`**：生产 `vec_gate` 编译 `portable_silu`/`gelu_tanh` 双分支使寄存器选 `48`（溢出 1 对 64 位权重指针 `STL.64`/`LDL.LU.64`；注意 `local_ld=1,536` 并未见于原 `handoff` 或 `service.log`）；`p.pairs<=8` 因 `test_gguf_moe_compact.cu` 会传 `chunk=1, pairs=96` 而**不可删除**（已补注释）。
  - **#2 `4w` 分叉与 `l2-cand-g2 r1`（`259` vs `264` token）**：`4w` 与 `1w` 归约顺序差异属 HEAD 既有语义；但 `l2-cand-g2 r1` 未触发 `1w`（`l2` `batch<=2`），经 `requests.jsonl` 复核是由两路并发并入 `t=1544` 合并 prefill 所致，干净 HEAD 基线 `r10-base-g1 r2` 亦复现相同 `c7bfc170...` 分叉。
  - **#3 `replay24` 墙钟波动**：`--kv-capacity 31232`（`488` 页）第 1 波 12/13 请求临界准入双峰（`verify-20261219-r3` 的 `base-r1/r2` `3.7493 / 3.6850 s` 与 `cand-r1` `3.7365 s`，以及 `r3-p96` 的 `cand-r3` `3.7456 s` 为慢模态；`r3` `base-r3` 与 `r3-p96` `base-r1/r2/r3` 为快模态）+ `busy>=12`（`pairs>=96`）按 `requests.jsonl` `[ttft_s, e2e_s]` 区间重建仅占 `10.3%–28.4%`（`cand` 臂；`base` 臂 `10.8%–36.7%`），保守采信同 `busy` 口径 `r1` `-0.71%`，不宣称混合负载墙钟稳定提升。
  - **#4 单测缺口（已补代码并实跑通过）**：已补充 `p.pairs==128`（`tokens=16`）、`pairs=88`（`tokens=11`）、`active_count=128`（`experts=128`）、`SkewedOddTail` 与 `SingleExpert`，`initcheck`/`racecheck`/`memcheck`/`synccheck` 全绿。

## 4. 关键工作区文件（勿误动既有改动）

- **索引改动（与代码分开单独提交）**：`docs/README.md`、`docs/hy-mt3/README.md`；工具目录 `.codebase-memory/` 不入库
- **第三轮源码/测试**：`src/ops/linear/gguf/ggml_bridge_compact.cuh`、`src/ops/softmax_attention/dense/causal_cache/d128_attention.cu`、`tests/ops/linear/test_gguf_mmq_store.cu`、`tests/ops/linear/test_gguf_moe_compact.cu`
- **第三轮文档与数据**：`docs/hy-mt3/handoff.md`、`docs/hy-mt3/plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md`、`docs/hy-mt3/reports/implementation/HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md`、`docs/hy-mt3/reports/implementation/HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md`、`docs/hy-mt3/reports/implementation/HY-MT3-第二轮算子极限优化2026-12-19handoff.md`、`docs/hy-mt3/data/probe-20261219-r3/`、`docs/hy-mt3/data/verify-20261219-r3-p96/`（含 `task511/` 单测、sanitizer 与构建日志）

## 5. 2026-12-19 真实负载与盲测交付

- 生产候选 `ninfer-serve.exe`（SHA-256 `ef6407c4…`）与保存的 base `ninfer-serve-4w-b2.exe` 通过真实套件复测：24 条 0.7 两轮 wall `26.013→25.945 s`（-0.26%），24 条 0 两轮 `25.731→25.653 s`（-0.30%），100 条 0 两轮 `49.870→49.579 s`（-0.58%）；全部 `stop`、`failed=0`。24 条差异在噪声内，100 条为小幅一致提升。
- 翻译质量：24 条真实请求、temperature 0、两臂各一次；18/24 译文相同，6 条不同。两名干净子代理盲评、解盲后 cand 4.719 vs base 4.688（+0.031，5 分制），关键错误记录 7 vs 8；候选在 R07/R09/R22 更好，无更差条目。结论为“未发现质量回退，候选略优”，不宣称显著提升。
- 最终 `17:29` 测试归档补齐：compact 39 项 `0 diffs`、mmq/d128/kv/geglu 全部 exit 0，compact `initcheck 0 errors` / `racecheck 0 hazards`。
- 启动器 `start-ninfer-iq2.cmd` 按用户参数 `max-context 16384`、`kv-capacity 40960` 实测 `/health=200`，模型正常加载；并补 `default-max-tokens 1024` 以匹配原说明。
- 详细报告：[真实负载与盲测交付报告](../measurement/HY-MT3-第三轮真实负载与盲测交付报告-2026-12-19.md)。
- 未完成：`sm_86` 的 `ninfer_ggml_quants` 已编译成功（CUDA 12.8/VS2022），`d128_attention.obj` 也已生成，但完整 `ninfer_ops` 目标 2,400 s 超时未链接；没有 `sm_86` GPU 可运行；`sm_70/75/80/89` 与 Linux GCC 未编译/未运行；`pairs<=8`/`pairs>=96` 未做 `device_profile` 分卡门控；候选二进制与最终源码的构建溯源仍缺 `task-323` 日志。
