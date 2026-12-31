# HY-MT3 第五轮优化交接文档（已归档）

> 归档时间：2026-12-22 22:00 +08:00（v7 计划与本轮工作的终版交接，由[本轮交接](../../handoff.md)接替）。归档时的状态：D4b 候选集成未生效（链接到泛型 COMDAT）；用户随即批准补声明继续、并批准非逐位数值边界，目标由“100 条 wall ≥3%”改为“在不设硬门槛的前提下最大化端到端速度”。
> 更新时间：2026-12-20（**第五轮计划 v7；D4b 产品化验证发现单 TU 隔离在真实 `ggml_bridge.cu` 上不成立——`ggml_bridge.obj` 因包含 `ggml_bridge_compact.cuh -> ggml_bridge_vec.cuh` 而覆盖了 `ggml_vec_q8_0.obj` 的特化，导致 `ninfer-serve.exe` 仍运行旧 `jobs_kernel`；当前暂停并请用户裁定是否批准触发 `ggml_bridge.cu` 重编或按 v7 §2.4b/§5 止损收口**）
> 计划依据：[HY-MT3-30B-A3B 第五轮优化计划（2026-12-19 v7）](../../plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md)
> 上一轮归档：[第四轮优化与终止交接](HY-MT3-第四轮优化与终止2026-12-19handoff.md)
> 历史归档：[第三轮](HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md) | [第二轮](HY-MT3-第二轮算子极限优化2026-12-19handoff.md) | [第一轮](../measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md)

## 1. 基线、环境与保留产物

- **分支 / 基线**：`hymt3`（HEAD `1e4694534`）；`ninfer-serve-r3.exe` SHA-256 `EF6407C426A93952BE876A923AC2E771127EAA844A0C5EAA0B123CAA4382FC55`（已设只读属性 `+R` 保护，同 SHA 的 `ninfer-serve.exe` 亦未改动）。
- **模型 / 配置**：`models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer`（`13,088,435,200` 字节，SHA-256 `9A01A0A6406D8FAE5E7A51BDB80D439CD0C153A79CC29F437555332CD1546423`）；`docs\hy-mt3\workload-suite\configs\hyv3-real-12lane.ini`（`max-context=20480, max-concurrency=12, kv-capacity=31232, kv-dtype=int8, prefill-chunk=2048, decode-rounds-per-prefill=1, expert-residency=device`）。
- **硬件 / 工具链**：RTX 5070 Ti 16 GB（`sm_120a`, 70 SMs, 48 MB L2，Driver `621.47`，max 3090/14001 MHz，279 W）、CUDA `13.3 V13.3.33`、VS2022（`build-hyv3-ab`）、`ncu 2025.1.1.0`、`nsys 2026.1.3.243`、Python `3.11.18`（`.venv-hyv3`）。
- **保留可执行文件**：`build-hyv3-ab\apps\Release\ninfer-serve-r3.exe`（基线，禁止覆盖）；`ninfer-serve.exe` 与其同 SHA；`ninfer-serve-4w-b2.exe` 为独立 HEAD 对照。
- **审批边界状态（Phase 0 前登记）**：D1b（非逐位数值契约）与 `third_party/` 改动（P1 `IQ3_S async`、D2-mmq）当前均处于 **未获批（待用户明确批准）** 状态；Phase 0 对条件路线仅做只读或独立探针，绝不进入产品化，也不修改 `third_party/`。
- **真实负载基线（`hyv3-real-12lane.ini`，temp 0）**：
  - 历史两轮均值：24 条 wall `25.653 s`（`644.45 tok/s`）、100 条 wall `49.579 s`（`644.59 tok/s`、`cand-100-t0`/`-r2`）。
  - Phase 0 r3 复跑（`baseline-100-r1`，`ninfer-serve-r3.exe`）：100 条 wall `49.003 s`（`agg_decode=652.15 tok/s`，`stop=100, failed=0`，`prompt=99557, completion=31957`；counters: `prefill=12.367 s` 25.25% / `decode=36.619 s` 74.75%；GPU `sm=3067 MHz, mem=14301 MHz, 54°C`）。

## 2. 进度跟踪

- [x] **Phase 0（核心最小探针）**：已完成 r3/model/config/toolchain 与审批边界锁定、100 条基线复跑与 `nsys-r3-100` profile 重采（确认 `IQ3_S down` `UseSmemLut=true`）、D1a/D2/D3 最小探针（均 No-Go）及 D4b compile/link spike + `T=9..12` 性能探针（Go）。
- [x] **Phase 0 出口决策**：无条件核心项 D1a/D2/D3 全部 No-Go；**用户选定（2）仅落地 D4b**（`src/ops/linear/gguf/ggml_vec_q8_0.cu`），接受其局部壁钟预期仅约 `0.58–0.6%`（低于 `3.0%` 原目标）；D1b 与 `third_party/` P1 保持未获批、D4a/D5/P3/P2 均关闭。
- [ ] **候选产品化阶段（D4b — 触发隔离止损阻塞）**：已写入 `src/ops/linear/gguf/ggml_vec_q8_0.cu` 并编译 `ninfer-serve.exe`（SHA-256 `86299FC7609C7264BC55CD7704D7F829715257708FBD1C94D380A2910AA7AA2E`，仅单 vec TU 重编）；单测、HYV3 真权重/oracle、`compute-sanitizer` 四项及 100 条 5× ABAB 实测后通过 `nsys-d4b-24` 发现 **`q8_singlepass_k2048_kernel` 实际 0 次入图**（`ggml_bridge.obj` 仍保留并链接了泛型 `vec_launch<8>` COMDAT）。按 v7 §2.4b/§5 规则停止继续合入，待用户拍板是否批准重编 `ggml_bridge.cu` 或回滚收口。
- [ ] **最终验收（100 条 ABAB 配对）**：首轮 5× 交错 ABAB（`d4b-abab`，`ninfer-serve-r3.exe` vs 当前 `ninfer-serve.exe`，均 `stop=100, failed=0`）因 `q8_singlepass` 未被调度，中位 wall 差仅 `-0.053%`（decode counter `+0.001%`）。若重编 `ggml_bridge.cu` 获批则需重测验证；若不获批则回滚后直接收口。
- [ ] **测量口径**：旧 `nsys-exp2b-12lane` 仅作为历史筛选证据，不默认视作 r3 profile。两轮基线差 0.42% 是一次观察值，不定义噪声阈值。单项可用固定工作量 CUDA Event/Nsight 测量筛选（Nsight 只归因）；端到端仍以 100 条 ABAB 配对 wall 证明。

## 3. 关键发现与门控记录

### v7 修订要点（2026-12-20）

- **Profile 身份**：Phase 0 必须用 r3 重新采集并留二进制 SHA、配置和命令；确认 IQ3_S down 的 `UseSmemLut=true` 实际分派。短窗口/24 条需将 binary 构成证据与目标负载代表性分开论证；T 分布相似不证明 prefill 或 wall 构成等价。
- **D2 编译成本**：`ggml_bridge_mmq.cuh` 被 20 个 `ggml_mmq_*.cu` TU 包含。J=8 不触发 `ggml_bridge.cu` 不代表成本低；必须记录实际重编 TU 数与总耗时，并将 8+4 双 tile 的主核代价与 fixup 节省合并计净值。
- **D3 分桶边界**：先写明 active 列表分桶的数据结构、`count=3` 归属、调用/输出契约和触达文件；核验是否需改 `moe_sort_kernel`，不得预设。up/down 独立判定，pair 占比不当作时间占比。
- **D4b 隔离**：先在独立副本做 Q8_0 `vec_launch` 特化 compile/link spike；验证无共享头改动、无重复实例化、其他类型链接不变，再进入 kernel 性能探针。若隔离失败，再按共享头重编成本判断是否关闭。
- **审批与目标**：Phase 0 前登记 D1b 非逐位契约与可能 `third_party` 变更的审批边界。无条件候选不支持预先承诺 3%；若条件路线不可申请且 D1a/D3 实测不足，按实测收口，不做低收益/高成本空转。
- **噪声判定**：0.42% 仅为两次基线差值，不是统计噪声带。单项 kernel/step 可用交错固定工作量测量筛选；最终 wall 仍用 100 条 ABAB 配对分布，不能用 Nsight 结果替代。

### Phase 0 r3 Profile 实测发现（`nsys-r3-100`，2026-12-20）

- **Profile 身份确认**：直接基于 `ninfer-serve-r3.exe`（SHA-256 `EF6407C4...82FC55`）在 100 条目标负载（`real_cand3_minbs5_workload.jsonl`, temp 0, 12 路）采集，`wall=50.086 s`、`stop=100, failed=0`。不存在 24 条向 100 条的缩放猜测。
- **`IQ3_S` down `UseSmemLut=true` 实证**：在 `graphId=71`（`T=12`, `pairs=96`, 2,415 步, 总核时 `30,769.87 ms` = `12.74 ms/step`）中，`compact_expert_down_3w_kernel<(ggml_type)21, (bool)1>` 实际被调用 `57,960` 次（`2,877.04 ms` / `9.35%`）；`<21, false>` 仅出现在 `pairs < 96` 图（`all_graphs` 中 `382.61 ms` / `n=12,792`）。
- **目标 100 条真实账本（`graphId=71` vs 旧 24 条 `nsys-exp2b-12lane`）**：
  - `compact_expert` 合计 `45.85%`（up `27.22%`, IQ3_S down `9.35%`, Q4_K down `9.28%`）；`all_graphs` 中合计 `44.74%`。
  - `d128_attention + d128_reduce`：`10.88%`（`3,348.65 ms`），显著低于旧 24 条的 `15.1%`（因 100 条均值上下文更短）。
  - **D1 (`bf16_general_gemv*`)**：`graphId=71` 全池 `4,832.12 ms`（`15.70%`），其中 LM Head `1,486.78 ms`（`4.83%`），**可优化 D1（shared + Block0）=`3,345.34 ms`（`10.87%`；`all_graphs` 为 `3,871.80 ms` / `10.91%`）**。
  - **D2 (`Q6_K mmq + fixup`)**：`graphId=71` `2,951.48 + 420.06 = 3,371.54 ms`（`10.96%`），fixup 占比 `12.46%`（Q fixup `187.22 ms` / `0.61%`, O fixup `232.84 ms` / `0.76%`）；`all_graphs` 为 `3,647.95 ms`（`10.28%`）。
  - **D4b (`Q8_0 jobs_kernel`)**：`graphId=71` `921.80 ms`（`3.00%`）；`all_graphs` `1,070.25 ms`（`3.02%`）。
  - **D4a**：`rmsnorm` `915.33` + `prepare_qk` `567.73` + `route` `318.77` = `1,801.83 ms`（`5.86%`，`all_graphs` `6.20%`），`moe_sort` 单列 `459.29 ms`（`1.49%`）。
  - **Eager (Prefill)**：总 `12,508.21 ms`：`IQ2_S` `34.84%`、`IQ3_S` `11.61%`、`Q4_K` `8.06%`、`Q6_K` `15.10%`、`logits_tile` `5.43%`、`d128` `4.97%`、`weighted_rows` `4.23%`。

### Phase 0 候选最小探针结果（2026-12-20）

#### D1a：`bf16_general_gemv*` 逐位探针 → **No-Go（关闭 D1a，仅降级 D1）**
- **复现基线对齐**：去掉误加的 `--use_fast_math` 并改回单参数 `__launch_bounds__(256)` 后，`F8_W8_auto` 在 `sm_120a` 精确复现生产 `126 regs / local=0 / 2 CTA/SM (16 w/sm)`；25 轮冷 L2 交错下 LM Head `609.47 µs`（与 `nsys-r3-100` `615.6 µs` 一致）。全部变体输出 `0 diffs`（逐位等价）。
- **实测结果（`probe_d1a.exe`，25 轮冷 L2 中位数，按 `nsys-r3-100 graphId=71` 权重加权，不含 LM Head）**：
  - `F8_W8_auto`（基线 `126 regs, 2 CTA/SM`）：`shared_gate_up 21.15 µs`、`shared_down 15.01 µs`、`Block0_gate_up 96.96 µs`、`Block0_down 74.91 µs`、`LM_Head 609.47 µs`。
  - `F4_W8_C3`（`Flight=4, __launch_bounds__(256,3)`, `78/76 regs, STACK:0, 3 CTA/SM`）：加权池 **-5.81%**（`shared_gate_up 23.17 µs / +9.53%`, `shared_down 14.98 µs / -0.21%`, `Block0_gate_up 88.77 µs / -8.45%`, `Block0_down 94.78 µs / +26.53%`, `LM_Head 608.99 µs / -0.08%`）。
  - `F4_W8_auto`（`72 regs`）：加权池 **-34.90%**；`F4_W8_C4`（`64 regs, local=32`）：**-35.71%**；`F8_W8_C3`（`80 regs, local=184`）：**-57.26%**；`F8_W4_auto`（`144/140 regs`）：**-0.05%**（且 `LM_Head +7.28%` 退化）；`F4_W4_auto`：**-22.00%**。
- **`ncu` 归因（`shared_gate_up`）**：`F4_W8_C3` 虽将 `sm__warps_active` 从 `29.0–29.3%` 提至 `44.8%`，但把 8 向量一次性加载拆成两段导致 `long_scoreboard` 从 `62.4–65.0%` 升至 `76.5%`、`dram__throughput` 从 `29.1–30.2%` 降至 `27.5%`，1.37 波模型证伪，D1a 低于 4% 最低门，判定 **No-Go**。

#### D2：Dense Q `J=8` 与 `Q6_K` 宽向量探针 → **No-Go（关闭 D2，无未批准改动）**
- **编译影响（20 个 `ggml_mmq_*.cu` TU 实测）**：临时只对 `Q6_K` 启用 `J=8` 导致全部 20 个 `ggml_mmq_*.cu` TU 重编（未算 `test_gguf_mmq_store.cu`）；单 TU `ggml_mmq_q6_k.cu` 编译 `21.90 s`（10 路并行中 `28.20 s`），20 TU 10 路并行总 wall `112.23 s`（累计 TU 时 `907.92 s`）；`cuobjdump` 验证仅 `ggml_mmq_q6_k.obj` 新增 6 个 dense `J=8` 符号，其余 19 个 obj 与 `moe_mul_mat_q` 均无 `J=8`。测试后已 `git checkout --` 还原，源码与 `third_party/` 零残留改动。
- **性能与数值实测（`probe_d2.exe`，`sm_120a`, 25 轮冷 L2 交错，`3105/14501 MHz`, `35–36.5°C`）**：
  - **Dense Q（`rows=4096, K=2048, T=12, accum=false`）**：`MMQ_J16` 基线（`70 blks, fixup=1`）总耗时中位数 **`19.10 µs`**（main `15.01 µs`, implied fixup `4.10 µs`）；`MMQ_J8`（8+4 双 tile `64 blks, fixup=0`）总耗时 **`19.01 µs`（`-0.50%`）**（main `18.72 µs`），双读权重几乎完全抵消省下的 fixup（且真实 `nsys-r3-100` 中 `fixup_Q` 仅 `187.22 ms` 占 decode `0.61%`）；首选 `VEC_wide_nc`/`_co` 反慢 **`+34.67%` / `+34.84%`**（`25.73 / 25.76 µs`）。
  - **Dense O（`rows=2048, K=4096, T=12, accum=true`）**：`MMQ_J16` **`19.14 µs`**；`MMQ_J8`（仍需 fixup）**`22.88 µs`（`+19.57%`）**；`VEC_wide_nc`/`_co` **`29.54 / 31.39 µs`（`+54.35%` / `+64.05%`）**。
  - **FP64 独立 oracle 与契约**：`MMQ_J16`/`J8` vs FP64 `rel_l2=4.143e-3`、`<=1 ULP 71.56%`；`MMQ_J8` 与 `J=16` 在 Q 上有 `1/49152` 差（`max_ulp=2`），`VEC_wide` 有 `6174/49152` 差（`max_abs=16.0`），均非逐位。
- **结论**：`VEC_wide` 与 `MMQ_J8` 均无有效正净收益且均需变更数值契约、`MMQ_J8` 还带来 20 个 MMQ TU 112 s 重编，D2 判定 **No-Go**。

#### D3：`compact_expert` 热/冷专家异构分桶探针 → **No-Go（`up` 与 `down_3w` 均关闭，不改 `moe_sort_kernel`）**
- **前置分桶契约与文件边界**：
  - 数据结构与 `count=3` 归属：采用双定长输出列表（`cold_active/cold_count` 与 `hot_active/hot_count`，每项 128 个 `int32`）；`p=96` 下默认 `cold <= 3`（含 `count=3`，约 84.1% 活跃专家 / `grid.y=96`）与 `hot >= 4`（约 15.9% / `hot_max_active=24`），并附加 `thr=2`（`hot>=3`, `hot_max_active=32`）及 `c==1` 三分桶对照。`compact_up_kernel` 与 `compact_down_3w_kernel` 仅经 `p.active[blockIdx.y]` 与 `*p.active_count` 读取，不假定 `blockIdx.y` 与 `bounds` 顺序绑定。
  - `moe_sort_kernel`（`ggml_bridge.cu:223`）边界核验：独立后置 `partition_active_kernel<<<1, 128>>>` 即可实现分桶、无需预设修改多家族 `moe_sort_kernel`；只有产品化新模板或融合分桶才触发 `ggml_bridge.cu`（约 26 分钟重编）及 `ggml_bridge_compact.cuh`。
- **实测结果（`probe_d3.exe`，`sm_120a`，全部内核 `STACK:0`，25 轮 × 5 真实 100 条 `p96` trace step = 125 样本冷 L2 交错，`3075/14501 MHz`, `60.73°C`, `235.89 W`；全部变体 47/24/23 层逐位验证 `0 diffs`）**：
  - **Part A `IQ2_S up`（47 层/step）**：基线 `<2,2>` 中位 **`3,619.74 µs`**（与 `nsys-r3-100` 实测 `3,468.2 µs/step` 一致）；**即使零分桶开销的 host 预分桶也全面退化**：`nopart_thr3_r2t4` `3,697.34 µs`（**`+2.14%`**）、`nopart2s_thr3_r2t4` `3,674.50 µs`（**`+1.51%`**）；加 GPU 分桶后 `gpu1s_thr3_r2t4 +3.25%`、`gpu2s_thr3_r2t4 +1.40%`、`gpu1s_thr3_r1t4 +3.09%`、`gpu1s_thr3_r2t3 +5.17%`、`gpu1s_thr2_r2t4 +2.71%`、`gpu3way_c1_41_c4_24 +12.92%`、`global_r2t4 +5.03%`。Per-bin `bin_p96_a36..a56`（`w100 > 90%`）下 `nopart` 退化 `+4.00%`–`+6.42%`、`nopart2s` 退化 `+2.06%`–`+6.54%`，不满足 `≥5%` 且 `≤2%` 单分箱门。
  - **Part B `IQ3_S down_3w`（24 层/step，基线 `<G=8,T=2,UseSmem=true>`）**：基线 **`1,183.10 µs`**；`nopart_thr3_g4t4 +8.13%`、`gpu1s_thr3_g4t4 +10.71%`、`gpu2s_thr3_g4t4 +0.88%`、`gpu1s_thr3_g8t4 +13.29%`、`gpu1s_thr3_g4t3 +14.71%`、`gpu1s_thr3_g4t4_ns +10.21%`、`gpu1s_thr2_g4t4 +8.65%`；per-bin `a24..a60` 全部退化 `+6.36%`–`+21.01%`。
  - **Part C `Q4_K down_3w`（23 层/step，基线 `<G=8,T=2,false>`）**：基线 **`1,176.74 µs`**；`nopart_thr3_g4t4 +12.15%`、`gpu1s_thr3_g4t4 +14.46%`、`gpu2s_thr3_g4t4 +5.24%`、`gpu1s_thr3_g8t4 +14.63%`、`gpu1s_thr2_g4t4 +11.44%`；per-bin `a20..a60` 全部退化 `+7.32%`–`+24.01%`。
- **结论**：`IQ2_S up`、`IQ3_S down_3w`、`Q4_K down_3w` 即使零分桶开销也无正净收益且高权重分箱退化 2%–24%，无需修改 `moe_sort_kernel` 或重编 `ggml_bridge.cu`，D3 判定 **No-Go**。

#### D4b：`Q8_0` K/V 宽向量 `jobs_kernel` → **编译/链接隔离与单核探针均 Go（`T=9..12` 降 28–33%，但端到端池限约 0.58–0.6% wall）**
- **编译/链接隔离 spike（`scratch\d4b_spike\`，通过）**：
  - 按 `ninfer_ggml_quants` 真实编译参数、完全不改动共享头 `ggml_bridge_vec.cuh` / `ggml_bridge_vec_launch.cuh`：在 `ggml_vec_q8_0.cu` 副本的 `NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_Q8_0);` **之前** 定义 `template <> void vec_launch<GGML_TYPE_Q8_0>(...)`（`spike_q8_0_a1.cu`），仅重编单一 TU **`38.20 s`**（对比 `Q4_K` TU `201.26 s`）、0 警告，导出单一 `External ??$vec_launch@$07@...` 符号、无重复实例化；与 `spike_caller.obj` 和未改动的 `spike_q4_k.obj` 链接 `rc=0`，运行实证 `Q8_0` 命中特化实现而 `Q4_K` 等其余类型继续走通用 `ggml_bridge_vec.cuh`。注：特化置于宏之后（`a2`）按预期报 `warning #490-D` + `error C2908` 失败。依赖约束：全仓库仅 `ggml_bridge.cu` 调用 `vec_launch` 且该 TU 只见声明不见主模板定义，因此 MSVC/nvcc 链接稳定；若未来引入仅见声明以外的主模板可见调用点需保持谨慎（C++ `[temp.expl.spec]/7`）。
- **48 层冷 L2 性能、逐位与 `ncu` 实测（`probe_d4b.exe`，`2×512×2048`，25 轮交错，`3082/14501 MHz`, `37.8°C`, `68.5 W`）**：
  - 全部 `T=9, 10, 11, 12` 下**均达成 `0 diffs` 逐位一致**。`sp_R1_W4_Min8` 因在 `T=11/12` 出现 `8/16 B` register spill 已被淘汰；其余变体全部 `STACK:0, 0 spill`。
  - **`T=12`**（`nsys-r3-100` `921.80 ms`, `92.6%` Q8_0 宽向量时间）：`prod_vec_launch_T8`（`128 regs`, `sm__warps_active 15.18%`, `dram__throughput 20.27%`）48L 中位 **`363.14 µs`**（`7.57 µs/层`, `294.5 GB/s`）；**`sp_R1_W4_pref2`**（`71 regs`, `STACK:0`, `sm__warps_active 29.42%`, `dram__throughput 28.21%`）48L 中位 **`258.56 µs`**（`5.39 µs/层`, `413.7 GB/s`, **`-28.80%`**）；`sp_R1_W4_AlignQ8`（`69 regs`）`270.85 µs`（**`-25.41%`**）；不对齐退回 `u32_a2` 的 `sp_R1_W4_u32a2` 为 `330.40 µs`（`-8.95%`）。
  - **`T=11`**：`prod 361.12 µs` → `sp_R1_W4_pref2 259.39 µs`（`-28.17%`）/ `sp_R1_W4_AlignQ8 256.10 µs`（`-29.08%`, `417.6 GB/s`）。
  - **`T=10`**：`prod 354.98 µs` → `sp_R1_W4_pref2 236.22 µs`（`-33.45%`, `452.8 GB/s`）/ `sp_R1_W4_AlignQ8 279.20 µs`（`-21.35%`）。
  - **`T=9`**：`prod 350.85 µs` → `sp_R1_W4_pref2 233.70 µs`（`-33.39%`, `457.7 GB/s`）/ `sp_R1_W4_AlignQ8 250.53 µs`（`-28.59%`）。
- **结论**：D4b 是 Phase 0 **唯一过门候选**（满足单 TU 隔离、0 diffs、`STACK:0`、`≥20%` 单核门及 `9..12` 全覆盖）。按 `nsys-r3-100` 中 `T=9..12` 占全图 `995.19 ms` 计算，实测约 `-28.8%` 对应全 wall 仅约 **`0.58–0.6%`**。

#### 未启动探针、条件路线与 Phase 0 总结门控

| 方向 | 类别 | Phase 0 状态 | 关键证据 / 原因 |
|---|---|---|---|
| **D1a** (`bf16` 逐位 + LM Head 对照) | 无条件核心 | **No-Go** | `F4_W8_C3` -5.81%（`long_scoreboard 76.5%`）；`F8_W4_auto` -0.05% 且 LM Head +7.28% |
| **D2** (Dense Q `J=8` / 宽向量) | 无条件核心/需契约 | **No-Go** | 触发 20 MMQ TU 112.23 s 重编；Q 净 -0.50%、O +19.57%、wide vec +34.7%..+64.1%、均非逐位 |
| **D3** (`up` + `down_3w` 分立异构) | 无条件核心 | **No-Go** | 即使零分桶也全退化（`up +1.51%..+12.92%`, `down +0.88%..+24.01%`）；无需改 `moe_sort_kernel` |
| **D4b** (`Q8_0` K/V 宽向量 `jobs_kernel`) | 无条件扩展 | **Go（局部池）** | 单 TU `38.20 s` 隔离通过；`T=9..12` 实测 `-28.2%..-33.5%`、`0 diffs`；全 wall 上限约 **0.58–0.6%** |
| **D4a** (小核、`moe_sort` 单列) | 无条件只读 | **未启动（按 v7 门控止损）** | v7 第 3 节规定 D1a/D2/D3 核心门未过时不启动；全池仅 5.86% decode，不足填补 3.0% 缺口 |
| **D5 / P3** (`WDDM gap` / `d128 prefill`) | 只读/未验 | **未启动（未验证）** | 同按 v7 核心门止损未启动，折算估计之和亦远低于补齐 ≥3.0% 所需空间 |
| **P2** (`weighted_rows`) | 条件搭车 | **排除（不实施）** | 依赖已获准的 `ggml_bridge.cu` 改动搭车；D3/moe_sort 关闭后无桥接改动可搭 |
| **D1b** (`bf16` 非逐位 fused/split-K) | 条件待批 | **未获批（待审批，未探测）** | 需用户批准非逐位契约（decode 池 `10.87%`） |
| **P1** (`IQ3_S padded cp.async`) | 条件待批 | **未获批（待审批，未探测）** | 需用户批准 `third_party/` 修改（prefill 池 `11.61%`） |

**未解决风险与收口提示**：源码与 `third_party/` 在整个 Phase 0 保持零修改（`git diff --stat -- src/ third_party/` 为空），`ninfer-serve-r3.exe`（`+R`）完好无损。若审批方不批准 `D1b` 与 `P1`，则仅靠 `D4b`（约 `0.58–0.6%` wall）无法达到本轮 `≥3.0%` 目标，应按 v7 第 0 节规则及时收口；若仍希望落地局部可测收益或继续冲刺 `≥3.0%`，请明确指示选择：（1）只产品化 D4b 并做 100 条 ABAB 实测；（2）批准 `D1b` 及/或 `third_party/` P1 进入探针与产品化；或（3）结束第五轮。

## 4. 归档产物与续接动作

- `docs/hy-mt3/data/verify-20261219-r5/baseline-100-r1/`：r3 100 条基线复跑（`wall=49.003 s`, `bench.json`, `per_request.json`）。
- `docs/hy-mt3/data/verify-20261219-r5/nsys-r3-100/`：r3 100 条 `nsys` 2026.1.3 profile（`nsys.nsys-rep`, `nsys.sqlite`, `profile_summary.json`, `meta.json`, `bench.json`）。
- `docs/hy-mt3/data/verify-20261219-r5/d4b-abab/`：100 条 temp 0 的 5× 交错 ABAB（`a1..b5` 与 `summary.json`；A 中位 `49.321 s` vs B `49.357 s`，中位 `-0.053%`，decode counter `+0.001%`）。
- `docs/hy-mt3/data/verify-20261219-r5/nsys-d4b-24/`：`ninfer-serve.exe` 24 条 `nsys` 复核（实证 `q8_singlepass_k2048_kernel` 0 次调用、`graphId=71` 仍执行 `jobs_kernel<8,8,0,0,2,1>`）。
- 独立临时探针（均位于会话 artifact `scratch\` 目录，`src/` 与 `third_party/` 零改动）：`probe_d1a.cu`、`d2_compile_spike.py`、`probe_d2.cu`、`probe_d3.cu`（`probe_d3_stdout.txt`）、`d4b_spike\`、`probe_d4b.cu`（`probe_d4b_t9_12_stdout.txt`）。

### D4b 产品化实测与隔离失效根因（2026-12-20）

- **构建、单测与 Sanitizer**（构建产物 `ninfer-serve.exe` SHA-256 `86299FC7609C7264BC55CD7704D7F829715257708FBD1C94D380A2910AA7AA2E`，`ninfer-serve-r3.exe` 未被修改）：
  - 全套 9 项核心单测（含 `ninfer_linear_gguf_vector_rows_test` 34.14 s、`ninfer_linear_gguf_test` 70.12 s、`ninfer_hyv3_executor_test` 0.77 s、`ninfer_linear_gguf_moe_compact_test` 27.29 s、`ninfer_linear_gguf_mmq_store_test` 28.47 s、`ninfer_linear_bf16_a16_test` 14.65 s、`ninfer_softmax_attention_test --d128-only` 1.87 s、`ninfer_kv_int8_d128_test.exe` 0.16 s、`ninfer_gguf_moe_geglu_test.exe` 9.61 s）与 3 项 HYV3 真实权重门（`ninfer_hyv3_weight_oracle_test.exe` 10.41 s、`ninfer_hyv3_real_artifact_test.exe` 9.16 s、`ninfer_hyv3_engine_real_test.exe` 23.55 s）均 `RC=0`；4 个跨家族 `wide_decode_real_test.exe`（Flint / Gemma4 / Inkling2 / DeepSeek-V4.1）因未配置对应 `.ninfer` 环境变量返回 `SKIP (RC=77)`；`compute-sanitizer` 四项（`initcheck` 55.47 s / `racecheck` 128.37 s / `memcheck` 57.08 s / `synccheck` 53.61 s）在 `ninfer_linear_gguf_vector_rows_test` 均 0 errors / 0 hazards（**注：受下行链接根因影响，上述运行期均未真正触发新核**）。
- **5× 交错 100 条 temp 0 ABAB（`d4b-abab`，`a1..b5`，全 `stop=100, failed=0`）**：
  - 配对 wall：P1 `49.302→49.271 (-0.063%)`、P2 `49.276→49.366 (+0.183%)`、P3 `49.340→49.357 (+0.034%)`、P4 `49.321→49.295 (-0.053%)`、P5 `49.415→49.362 (-0.107%)`；A 中位 `49.321 s`、B 中位 `49.357 s`，配对 wall 差中位 **`-0.053%`**，decode counter（`llamacpp:tokens_predicted_seconds_total`）中位 **`+0.001%`**（`36.693→36.693 s`）。
- **根因实证（`nsys-d4b-24` + `dumpbin`）**：
  - `nsys-d4b-24\nsys.sqlite` 证实 `q8_singlepass_k2048_kernel` 调用 **0 次**，`graphId=71` 仍执行 `jobs_kernel<(ggml_type)8, 8, 0, 0, 2, 1>`（`21,024` 次 / `167.7 ms`）。
  - Phase 0 `d4b_spike` 的 `spike_caller.cu` 仅包含了声明头 `ggml_bridge_vec_launch.cuh`，但真实仓库的 `src/ops/linear/gguf/ggml_bridge.cu:5` 包含 `ggml_bridge_compact.cuh:3 -> ggml_bridge_vec.cuh`（**主模板 `vec_launch<type>` 定义可见**），而 `ggml_bridge_vec_launch.cuh:127-128` 只前置声明了 `vec_launch<GGML_TYPE_PTQ1_0>` 特化、未声明 `GGML_TYPE_Q8_0`。因此 `ggml_bridge.obj` 自身以 COMDAT 节 `SECT2C43`（`0x16F` B）隐式实例化了泛型 `vec_launch<8>`，且 `sources.cmake:9` 中 `ggml_bridge.cu` 排在 `line 31 ggml_vec_q8_0.cu` 之前，链接器在合并 `ninfer_ggml_quants.lib` 时保留 `ggml_bridge.obj` 的泛型 `SECT2C43` 并静默丢弃 `ggml_vec_q8_0.obj` 的特化 `SECT393`（`0x245` B，违反 C++ `[temp.expl.spec]/7`）。
- **可选出路与 v7 止损触发**：
  - 要在真实产物中使 `Q8_0` 特化生效，**无法仅改 `ggml_vec_q8_0.cu` 单 TU**，必须在可见处补上 `template <> void vec_launch<GGML_TYPE_Q8_0>(...);` 前置声明：
    - 方案 A（与 `PTQ1_0` 对称）：改 `ggml_bridge_vec_launch.cuh`，会触发重编 `ggml_bridge.cu` + 全部 21 个 `ggml_vec_*.cu` TU + 2 个测试 `.cu`；
    - 方案 B（最小重编）：仅在 `ggml_bridge.cu`（`vector_launch` 前）补前置声明，仅重编 `ggml_bridge.cu`（单 CU 仍较重，v7 全多架构估算约 26 分钟），其余 21 个 `ggml_vec_*.cu` 不重编。
  - 按 v7 §2.4b / §5 明文规则：*“若特化不能干净隔离，转为评估共享头方案的重编成本，只有已有其他 Go 的桥接改动且总成本获接受才继续，否则关闭 D4b 产品化。”* 当前无其他 Go 的桥接改动且 D4b 理论收益仅约 `0.58–0.6%` wall；下一步待用户明确裁定是 **(A/B) 批准触发 `ggml_bridge.cu` 重编继续完成 D4b**，还是 **(C) 回滚 `ggml_vec_q8_0.cu` 关闭 D4b 与第五轮**。
