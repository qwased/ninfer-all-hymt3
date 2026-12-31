# HY-MT3-30B-A3B：D128 解码注意力与预填充矩阵专家优化分析

- 分析对象：HYV3 / HY-MT3-30B-A3B，NInfer 当前代码与已归档性能数据
- 代码基线：仓库 `6817827ae7a0e6ac5bd80507e2355e2c48872768`
- 主要测量点：RTX 5070 Ti 16 GB、Windows 11、CUDA 13.3、`sm_120a`
- 服务负载：12 路、最大上下文 20,480、INT8-G64 KV、31,232-token 固定池、设备常驻专家、CUDA Graph、24 条回放
- 范围：只分析 D128 解码注意力和预填充 GGUF 矩阵专家，不修改实现、不执行 GPU 测量

## 1. 执行摘要

### 1.1 核心判断

1. **D128 解码注意力：发现了一个清晰、值得优先验证的结构性过度发射。**
   - 每条解码请求在 D128 Op 中的 query 宽度是 1，12 条请求以 batch=12 传入。
   - 当前 CUDA Graph 对所有超过 256-token 的上下文都复用以 20,480 为上界捕获的图。
   - D128 按 256 个 key 切一个 split，因此该图固定有 80 个 splits。12 路时每层每步主核启动 3,840 个 CTA；真实请求长度远低于 20K 时，大部分 split CTA 会在核内很早返回。
   - 这是**源码和负载长度能够证明的 CTA 数量浪费**，但不是已经证明的时间占比。必须用 NCU/实测区分：提前返回 CTA 的调度成本是否显著，还是主成本仍在有效 query-key / probability-value 运算、访存或寄存器压力。
   - 最直观的修正是增加一个中间上下文 Graph 档。但 12 路多一档约需 96 MiB；历史计划估算这会把池的余量压到约 5 页。因此资源条件可能使简单方案不可接受。

2. **预填充矩阵专家：是预填充侧最大开销，但现在还没有证据能指出应改哪一层。**
   - 已有 Nsight Systems 剖面中，MoE 矩阵专家约占预填充 GPU 核时 51.59%。最重的是 IQ2_S 的 `J=128` MMQ。
   - 这是“热点”证据，不是“带宽受限/计算受限/J=128 选错”证据。现有报告没有针对 MMQ 的 NCU 管线、occupancy、stall 或真实 prefill `tile_count` 数据。
   - 代码已有按设备和精确几何覆盖 MMQ 列 tile 的 route hook；当前 `device_profiles.json` 未见 `gguf_moe_tile` 覆盖，实际主要由平均列数启发式选择 J。可以用真实路由对比 J=64/128，再决定是否添加 5070 Ti 专属测量路由。
   - 另有一个较低风险、收益较小的融合点：将 SwiGLU 中间值直接写成 down 矩阵量化激活，避免 BF16 中间张量的写回/重读；通用 GGUF MoE 已有字节等价的 `quantize_moe_glu_activation()` 实现可复用。

### 1.2 建议排序

| 顺序 | 工作 | 理由 | 进入产品改动的条件 |
|---|---|---|---|
| 1 | D128 实际上下文与 split CTA 计数；评估中间 Graph 档的显存成本 | 有明确的代码级过度发射，D128 占解码核时较大 | 实测确认空 CTA 成本足以影响延迟/吞吐，并满足 KV/显存保护条件 |
| 2 | 预填充 MMQ NCU + 路由 tile 计数 | MMQ 是预填充最大项，但资源瓶颈未知 | 得到真实路由、tile 数、硬件 stall 与可复现的 J 候选收益 |
| 3 | SwiGLU→down activation 量化融合 | 已有通用实现模式，可省中间写回和一层 scratch | activation bytes 与现行 BF16 中间路径一致，预填充端到端有可测收益或资源价值 |

对当前 12 路总吞吐而言，我会先验证 D128 的 split-grid 浪费；如果当前目标改成长 prompt 的 TTFT，MMQ 路径可以提前。

---

## 2. D128 解码注意力

### 2.1 当前执行路径

相关实现：

- `<workspace>\ninfer-all\src\models\hyv3\program.cpp`
- `<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp`
- `<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\d128_attention.h`
- `<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\d128_attention.cu`

HYV3 的 12 路紧凑解码把 Q/K/V 整理为每条序列一步一个 token。调用 attention 时 Q 视图为 `[128, 32, 1, 12]`：D128 Op 的 `width=q.ne[2]` 是 **1**，`batch=q.ne[3]` 是 **12**。因此即使服务端正在处理 12 条序列，该 Op 仍走 `width <= 16` 的窄路由。

`d128_attention.cu` 对 Int8Group64 的窄路由使用 `d128_attention<true,16,1>`。每个 CTA 是一个 warp，处理一个 KV head、一个 256-key split，以及该 KV head 对应的 query-head group。KV 按 16 行 tile 分块；长上下文通过多个 split 暴露并行度，再由 `d128_reduce` 合并部分 softmax 结果。

报告中的运行剖面数据：

| 指标 | 已有结果 | 口径 |
|---|---:|---|
| D128 主 attention kernel | 1.853 ms/解码步 | 48 层合计，Nsight Systems 归因数据 |
| 占解码 GPU 核时 | 14.73% | 主 attention kernel，不含单独的 reduce/append 核 |
| `d128_reduce` | 0.104 ms/步 | 单独统计 |
| INT8 D128 KV append | 0.103 ms/步 | 单独统计 |
| 主核寄存器 | 146 | ptxas 静态数据；该报告没有 NCU occupancy/stall 数据 |

整个 CUDA Graph 解码步约 15.2 ms 墙钟，GPU Graph 执行约 14.85 ms。这里的核时剖面来自带探针/剖析的运行，仅用于归因，不可当作 A/B 性能结果；剖析批次 throughput 比无探针运行低约 4%。

### 2.2 Graph 上界导致的 split 数过宽

HYV3 `Program::prepare_graphs()` 当前为每个 active batch width 捕获两档：

- 短档：`bound=min(max_context,256)`；
- 长档：`bound=max_context`，本运行点是 20,480。

运行时只以 `visible > 256` 区分短图和长图；任意 257 到 20,480 的上下文都会使用同一张长图。`D128Plan::resolve()` 对窄宽度使用 256-key segment，因此长图计划为：

```text
splits = ceil(20,480 / 256) = 80
```

12 路图的 D128 主核 grid：

```text
x = ceil(width / (2 * Warps)) = ceil(1 / 2) = 1
y = kv_heads * splits = 4 * 80 = 320
z = batch = 12
CTA 总数 = 1 * 320 * 12 = 3,840 / layer / decode step
```

每个 CTA 会检查对应序列的 `visible`，当 `split*256 >= visible` 时提前返回。对于真实请求中只有约 1–3K 可见 token 的常见情形，每条序列只需要约 4–12 个活跃 split，却按 80 个 split 发射。

用独立真实负载页观测作数量级估算：在 `active_kv_tokens=21,980`、12 条请求同时活跃的样本中，如果每条序列长度为 `n_i`，其有效 split 数为 `ceil(n_i/256)`，则：

```text
Σ ceil(n_i/256) ≤ ceil(Σn_i/256) + 11
                      = ceil(21,980/256) + 11
                      = 97
```

4 个 KV heads 下，最多约 388 个 split CTA 实际处理数据，对比长图发射的 3,840 个，**数量上至少约 89.9% 会提前返回**。在 `active_kv_tokens=23,346` 的峰值上界估算中，空 split CTA 仍约 89%。

重要限定：该推导使用历史真实负载的 active KV 总数，不是 Nsight 内核剖析同一批运行的逐序列 positions。它证明调度上界明显宽于典型上下文；不能据此说 90% 的 D128 核时间可回收。早退 CTA 仍占用调度与执行资源，但其成本大小必须测。

### 2.3 可行优化选项

#### A. 增加中间上下文 Graph 档——优先探针，但有显存障碍

例如增加 `256 < visible <= 4096` 的 Graph，使用 4,096-token envelope：

```text
splits = ceil(4,096/256) = 16
```

比现有 80 splits 少 80% 的 split 网格；超过 4K 的请求仍用 20K 长图。当前 `Program::run()` 已经计算 batch 的最大 `visible`，只需将图选择从二值分档扩展为按上下文档位选择。

若固定 256-key segment，并保证每个 Graph envelope 覆盖其中所有实际 positions，实际有效 split 的 key 区间、每个活跃 split 的在线 softmax 运算和 reduce 的有效 split 顺序均可保持不变；新增档位原则上只消除空 CTA，不应改变模型语义。仍需以 oracle 和 Graph/eager 检查确认。

资源代价不可忽略：`Program::graph_allowance_bytes()` 按每个 sequence/Graph range 计 8 MiB；12 路多一个档约需 **96 MiB**。已有下一轮计划将该项列为暂缓，并估算增加中档图后池余量只剩约 5 页。在固定 KV 池、显存余量和 OOM/池缩减保护条件下，必须先实测/复核这个预算；不能为了更快而减少 KV pool 或默认最大上下文。

#### B. 若 Graph 档显存成本无法接受

可研究不增加完整 Graph 集合的实现，例如更新可重放的 kernel node launch 参数，或固定较小 split grid 并由每个 CTA 在长上下文上循环处理多个 256-key segment。但这会改变调度方式；后者还会减少长上下文并行度，并改变部分规约的分组，潜在影响 FP32 数值。它们比增加中间 Graph 档更复杂，不建议先写产品实现。

### 2.4 D128 的下一步实验与验收

**诊断阶段（不改产品行为）**

1. 用当前封存二进制和 12 路 replay 捕获 D128 的 `grid.y`、实际 positions/visible 和每条序列有效 split 数；在 NCU 中检查实际活跃 CTA、early-exit 比例、寄存器/共享内存 occupancy、DRAM bytes 和 stall 原因。
2. 分别取短上下文、1–4K、长上下文样本。不能只用同一 prompt 复制 12 路的路由/长度分布代替真实混合请求。
3. 保留 profile 测量和无探针 A/B 的区分；不要用 profiler 运行的 wall/tok/s 作性能结论。

**候选阶段（若诊断确认有收益且内存能容纳）**

- 用现有 full graph 为 A、增加 4K 中间档的图为 B；不同时改 kernel 算术。
- 首先验证 context envelope 在 256/257、4096/4097、20,480 边界正确；测试 batch 1/8/12、不同长度混合的 lanes、INT8-G64 与 BF16 KV。
- 要求同一有效 split 计算结果符合现有独立 D128 attention FP64 oracle；运行 HYV3 real-artifact Graph/eager tests。改变 kernel 本体或同步/共享内存时再跑对应 sanitizer。
- 性能需回到无探针 12 路 24 请求回放，遵循 A/A 与 AB/BA 配对；保护 1/8/12 路吞吐、TTFT/E2E、完成率、KV pages、VRAM、OOM/recovery/lease-cut。

**停止条件**：NCU 未显示空 CTA/occupancy 对主核有实质影响；或新增档的显存成本导致 KV/内存保护失守；或在 A/B 中的端到端收益落入 A/A 噪声。任一条件满足即停，不因为“空 CTA 比例很高”而强行落地。

---

## 3. 预填充矩阵专家（GGUF MMQ）

### 3.1 目前测到的开销与适用范围

数据来源：`<workspace>\hyv3-tuning-20261215\run\reports\next-p0-profile.md`。Nsight Systems 运行合计追踪 27.415 秒核时，其中预填充侧 4.874 秒（17.78%），解码侧 22.541 秒（82.22%）。预填充矩阵专家合计约占预填充核时 51.59%，是预填充侧主开销。

其中报告列出的主要核时项包括：

| 核 | 预填充侧占比 | 说明 |
|---|---:|---|
| `moe_mul_mat_q<IQ2_S,128>` | 34.62% | 最大单项 |
| `moe_mul_mat_q<IQ3_S,128>` | 7.68% | down/专家投影中的 IQ3_S 项 |
| `moe_mul_mat_q<Q4_K,128>` | 6.12% | Q4_K down 项 |
| `moe_mul_mat_q<IQ2_S,64>` | 2.29% | 较窄平均列数对应的 J=64 项 |

具体调用链在 `src/models/hyv3/experts.cpp`：

- `tokens <= 16` 时走 vector/compact 路径；
- `tokens > 16` 且格式支持矩阵时，`pairs=tokens*8`，排序路由，量化 input activation；
- gate/up 做 GGUF MMQ，输出 FP32 rows；
- SwiGLU 产生 BF16 middle；将 middle 量化成 down 的矩阵 activation；
- down 再做 MMQ，最后按路由权重定点加权。

所以这条优化针对的是 **prefill / 宽调用**，当前紧凑的 12-token 解码仍走 vector/compact 专家核；它不会直接降低 D128 解码成本。

### 3.2 当前能确认和不能确认的事

能确认：

- MMQ 是本次 HYV3 预填充剖面的主要成本。
- 12 路、24 条请求剖面有 22 个预填充分片。
- IQ2_S `J=128` 是最大的单个预填充 kernel group。
- Matrix path 的 expert activation 为 GGUF MMQ 使用的 Q8_1 activation plane；weight bytes 保持 GGUF 原存储表示。

还不能确认：

- MMQ 是否 DRAM 带宽受限、量化解码/指令受限或被寄存器/共享内存限制。
- 现有 J=128 是否优于 J=64；权重重用与每 SM 可驻 CTA 数的取舍未知。
- 预填充各专家的实际 pair 分布、hot expert 长尾和 MMQ 的有效 tile 数。
- 当前 51.59% 的预填充核时是否能按同样比例转化为用户看到的 TTFT/总吞吐改善。

因此现在不能从“51.59%”直接推出“MMQ 核能快 51.59%”或“J=64 更快”。它只是一个占比。

### 3.3 J tile 和 tile launch 的调度细节

`src/ops/linear/gguf/ggml_bridge_mmq.cuh` 中，`select_moe_launch()` 的输入列数约为：

```text
columns = ceil(pairs / max_active)
max_active = min(pairs, 128)
```

没有 per-device override 时，它按可用列 tile `{16,32,64,128}` 选择覆盖平均列数的最小 J。因此：

- `tokens=2048` 时，`pairs=16,384`，平均 128 pair/active expert，自动选 J=128；
- `tokens≈805` 时，`pairs=6,440`，平均约 50.3 pair/expert，自动选 J=64。

`profile_column_tile()` 已支持通过 `gguf_moe_tile/<GGUF type>/<rows>x<K>/<active experts>` 设置设备分带；当前检查的 `src/runtime/engine/device_profiles.json` 没有 `gguf_moe_tile` 条目。也就是说 J 可调、但当前 HYV3 的具体 IQ2_S/IQ3_S/Q4_K expert 几何没有已登记的 J 测量覆盖。

另外，`moe_sort_kernel` 已经在 GPU 上生成 J=16/32/64/128 每档的精确 `tile_count`；MMQ launch 的 grid-y 则用安全上界：

```text
listed = ceil(pairs / J) + max_active
```

核内对 `blockIdx.y >= tile_count` 的 CTA 提前返回。以 2048 tokens、J=128 为例，y 上界为 `128+128=256`，实际 tile 数为 `Σ_e ceil(count_e/128)`。真实分布可能靠近 128，也可能因热点专家分出更多 tile；当前 prefill route 没有计数，因此不要假设空 y 的比例。该计数已经存在，可在诊断运行中只读采集。

`next-p0-routes.md` 的 200 次 route trace 是 decode width 12 的混合路由，不能直接代表几千个 prefill pair 的分布；目前没有 prefill 路由直方图。

### 3.4 可能优化方向

#### A. 真实路由下测 J=64/128（主要方向）

对当前真实 gate/up/down 矩阵几何分别固定实际输入、权重、路由、activation bytes，直接比较可用的 J=64/128（窄宽度另含 J=32）。至少记录：

- 每次 prefill 的 token 数、pairs、活跃专家数、`tile_count[J]`、最大/分位专家 pair 数；
- 每种 J 的精确 grid/空 y 上界、每个 block 的 MMQ 行 tile 数；
- NCU 的 DRAM throughput、MMA/整数管线活跃度、寄存器和动态共享内存 occupancy、主要 stall；
- gate/up 与 down 分开计时，避免不同格式和矩阵行数混成一个结论。

从现实路由开始，不以均匀合成路由替代。若只在 RTX 5070 Ti `sm_120a` 上 J=64 胜出，就通过现有 device-route profile 对受影响的 type/geometry/列宽登记测量结果；不要改成全设备常量。改变共享 `ggml_bridge_mmq` 时，需覆盖其他调用该 GGUF MoE 矩阵路径的模型与平台，而不是只验 HYV3。

**初步期望上限**：矩阵专家占预填充核时 51.59%，预填充占总 GPU 核时 17.78%。即使 MMQ 整体快 10%，按本次核时比例只约减少 0.92% 的总 GPU 核时；这不是端到端承诺，TTFT 的改善可能相对更明显，须由对应 workload 量测。

#### B. 量化/解码融合，优先评估是否能降低数据往返

HYV3 当前的 `expert_swiglu()` 单独写 `BF16 middle`，之后 `quantize_moe_matrix_activation()` 再读回此 middle。`matrix_activation.cuh` 已提供 `quantize_moe_glu_activation()`，其 contract 明确：若 functor 每个 middle 值先按相同 BF16 规则舍入，它产出的矩阵 activation bytes 与“先 materialize BF16 middle、再量化”逐字节一致；`moe_experts_gguf.cu` 等共享 GGUF MoE 路径已有先例。

HYV3 的最大 prefill chunk 是 2,048 token：`pairs=16,384`，BF16 middle `[pairs,768]` 的容量约 24 MiB。融合可尝试避免这块中间存储的写回/重读和独立 SwiGLU launch，并降低 workspace 需求。报告里的独立 `swiglu_kernel` 约占预填充侧 2.13%，仅消掉它的理论核时贡献就较小；优势可能还来自往返流量和可用 workspace，不应预设会带来几个百分点端到端收益。

数值约束：融合 functor 必须保持 HYV3 当前 `gate / (1 + expf(-gate)) * up` 的运算语义，并显式得到与当前相同的 BF16 round-to-nearest 结果，再按现行 GGUF MMQ schedule 写出量化字节。不可只把 helper 示例里的其他模型 SiLU 实现直接复制过来。验证应逐字节比较融合与旧路径的 down activation plane，再验证下游 down MMQ 的生产 route。

#### C. 不建议预先尝试

- 不在缺 NCU 数据时假设“矩阵乘就是显存带宽受限”；
- 不只根据 J=128 的 kernel 名称就换成 J=64；这可能增加权重重复读取并降低/改变 CTA occupancy；
- 不把 decode route trace 当作 prefill route trace；
- 不把有损 FP4/低精度 activation 或权重改动混进这轮 lossless 优化；
- 不把 Nsight Systems 带探针的 tok/s 当成候选性能结果。

### 3.5 预填充 MMQ 的下一步实验与验收

1. **只读诊断**：在一轮真实 replay 的 prefill 中记录 `tokens/pairs`、路由 bounds 和每档 `tile_count`。这能判断 J=128 的实际专家分块和 grid 空 CTA，不必先更改产品行为。
2. **NCU 核剖析**：对真实 IQ2_S gate/up、IQ3_S/Q4_K down，选一两个实际宽度分别看 J=64、J=128 的 memory、compute、occupancy 和 stall；GPU 独占、与系统级 replay profile 分开运行。
3. **直接候选测试**：用生产保存的 GGUF weight、实际 route 和 activation，kernel-only 配对比较。每个 J 用独立的 FP32/FP64 数学 oracle，activation 需按 stored format 和 scales 独立解码；核实所有 pair/所有 row，不仅看输出是否“像模型结果”。
4. **模型级确认**：仅将胜出的独立变化回到 24 请求真实回放；prefill 方向同时报告 TTFT p95、总 wall / completion tok/s、完成率、显存、workspace。吞吐收益需超过 A/A 波动并通过现行配对确认协议。
5. **跨产品面**：共享 MMQ 或 GGUF activation helper 的改动，按实际调用 family 选择覆盖，包括每个受影响模型族和相关 GPU/profile；若只增加 HYV3 Program 内的调度选择，应说明它只影响 HYV3。

**停止条件**：NCU 显示当前 J128 已经在设备可持续效率附近，候选 J/量化融合无可重复 kernel 收益；或 kernel 有改善但 TTFT/整轮指标不变且资源成本不值；或 A/B 落入噪声。此时保留现有 route，不累加其他变化。

---

## 4. 对两条路线的综合取舍

### 4.1 D128：适合作为第一个“原因明确性”实验

其优势是上界过宽非常具体：Graph 为 20K contexts 配置 80 splits，而一批真实请求远短于该界限。已有测量也显示 D128 主核在解码侧占比大。其不确定性在于早退 CTA 的实际时间成本，以及增加 Graph 档对显存和 KV headroom 的影响。

因此下一步不应是“马上改 attention math”，而应先拿到 **当前12路下有效 split vs 发射 split、每层 D128 NCU 的实际瓶颈**。若成立，再以一个 4K 中间档做单一候选；如果 96 MiB 不满足资源预算则停止该 Graph 方案，另行评估不增加 Graph 数量的调度设计。

### 4.2 MMQ：更大的 prefill CPU/GPU time share，但归因尚未完成

它是值得测的 prefill 热点，但测量还不能区分“J tile 配置可以调”和“当前 J128 正在有效地复用重权重”。下一步先用已有 route tile_count 和 NCU 指标回答这个问题，再决定是否加 profile route。Fused GLU quantization 可作为独立的低风险辅助实验，预期主要是减少数据往返/workspace，不应包装成解决 MMQ 主核的方案。

### 4.3 哪一个可能更改善当前目标

| 优化目标 | 优先研究 |
|---|---|
| 12 路生成的整轮 wall / completion tok/s | 先验证 D128 空 split CTA，因其在每一步、每层都执行 |
| 长 prompt 首字延迟 / prefill 速率 | 优先 NCU 和真实路由下的预填充 MMQ tile；D128 decode 对 TTFT 不是直接路径 |
| 16 GB 显存余量 / 可用 KV headroom | MMQ 路径的 scratch/middle 融合可能有资源收益；D128 新 Graph 档会增加约 96 MiB，不应先假设有利 |

---

## 5. 数据、假设和未完成项

### 已有证据

- `<workspace>\hyv3-tuning-20261215\run\reports\next-p0-profile.md`：当前构建的核时间分侧和占比；Nsys 记录 27.415 秒核时，decode 82.22%、prefill 17.78%；D128 主核 14.73% decode；预填充矩阵专家 51.59% prefill。
- `<workspace>\hyv3-tuning-20261215\run\reports\next-p0-live-kv.md`：真实负载 KV 长度总量、并发和队列观测；用于估算上下文相对 20K Graph bound 的短小程度，不是 Nsys replay 的同一运行。
- `<workspace>\hyv3-tuning-20261215\run\reports\next-p0-routes.md`：12 路 decode 混合路由；不是 prefill route histogram。
- `<workspace>\hyv3-tuning-20261215\run\reports\next-round-final.md`：P0/P1 总结以及“D128 中档图增加约 96 MiB、余量不足”的历史资源判定。
- `<workspace>\hyv3-tuning-20261215\run\reports\next-p1b-probes.md`：此前 down-T 和共享专家探针已判停；与本文两项分开。

### 本次未执行

- 未启动 `ninfer-serve`，未调用 GPU，未运行 NCU/Nsight 或 A/B。
- 没有新的 D128 活跃 split 计数或 prefill route/tile-count 采样。
- 没有验证 D128 Graph 加档是否能在 16 GB 上保留 488 KV pages 和既定余量。
- 没有验证 J=64/128 在 HYV3 真实路由上的相对速度，也没有实现/验证 GLU 量化融合。

因此，本报告把以下内容严格分开：**代码中可直接确认的调度事实、既有 profile 的耗时证据、由真实长度推导的 CTA 数估算、以及尚需 GPU 数据证明的性能归因**。不把任何一个潜在方向称作已经实现的优化。

## 6. 源码索引

- D128 HYV3 Graph 与 context 选择：`<workspace>\ninfer-all\src\models\hyv3\program.cpp`
- D128 split plan：`<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\d128_attention.h`
- D128 主核、split early-exit、reduce 和 launch grid：`<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\d128_attention.cu`
- D128 Op route：`<workspace>\ninfer-all\src\ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp`
- D128 FP64 attention oracle 和边界用例：`<workspace>\ninfer-all\tests\ops\softmax_attention\d128_int8.cpp`
- HYV3 expert 选择及 vector/matrix 执行：`<workspace>\ninfer-all\src\models\hyv3\experts.cpp`
- GGUF MoE matrix J 选择、upper-bound grid 和 `moe_mul_mat_q`：`<workspace>\ninfer-all\src\ops\linear\gguf\ggml_bridge_mmq.cuh`
- MoE routes/tile_count 生成：`<workspace>\ninfer-all\src\ops\linear\gguf\ggml_bridge.cu`
- 已有 MoE GLU 直接量化 helper：`<workspace>\ninfer-all\src\ops\linear\gguf\matrix_activation.cuh`
- 当前 device route profile：`<workspace>\ninfer-all\src\runtime\engine\device_profiles.json`
- 数值和性能资格规则：`<workspace>\ninfer-all\docs\maintainer\op-development.md`

发布方面仍须遵守 HYV3 已有语义质量验收门槛；本文分析不构成质量通过结论，也不改变已记录的翻译质量缺陷。
