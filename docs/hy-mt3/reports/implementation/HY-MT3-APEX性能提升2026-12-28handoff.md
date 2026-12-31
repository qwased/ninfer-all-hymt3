# HY-MT3 APEX 性能提升交接（2026-12-28 起）

**（已归档，2026-12-30 复核；后续工作见 [handoff.md](../../handoff.md) 与 [HY-MT3-APEX性能提升2026-12-29handoff.md](HY-MT3-APEX性能提升2026-12-29handoff.md)）**

**本轮目标：在 RTX 5070 Ti 16 GB 上继续提升 NInfer 运行 HY-MT3-30B-A3B APEX artifact 的端到端效率（8 路服务吞吐与单路延迟），不 requantize、不改 GGUF blocks 存储语义、不降低翻译质量；任何核改动必须逐位一致或通过独立 oracle，并做同机配对测量。** 上一轮（APEX 接入与 2026-12-27 首轮性能改动）已[归档](HY-MT3-APEX接入2026-12-27handoff.md)；性能计划背景见 [APEX 性能提升计划](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md)，本页是该计划的在行执行账本，记录计划、原型设计、任务分派与进度。

**当前工作树**：本轮开始前已有改动分别提交为 `254d0e230`（D128 Q 预量化）、`57be9929f`（P3 Q3_K gate/up）、`16da2beee`（route-sort）、`294911f7f`（上轮文档）。两份 route-sort 长负载封存二进制的 SHA-256 已与原始报告核对；未覆盖。

### 候选 6：prepare_qk + INT8-G64 KV append

**判停，已撤回产品接线。** 两种制品共用 D128；40 次独立 Graph 回放通过，热/冷 L2 的 1/2/4/7/8 路各 31 对全部更快，7/8 路热中位省 1.003/0.996 µs。但 RTX 5070 Ti 八路各 5 对 × 100 条服务回放，IQ2 墙钟/解码 ms/token 配对中位 +0.199%/+0.311%，Compact +0.144%/+0.314%，两种制品每 token 解码均 0/5 更快。TTFT p95 两臂中位相同，最差对分别 +30.23%/+20.00%，原因未定。保留既有 route-sort、P3、D128 Q 预量化及 prefill；未主张或测量单路服务收益。见[候选报告](../measurement/HY-MT3-candidate6-qk-append-2026-12-28.md)、[IQ2 原始汇总](../../workload-suite/runs/qk-append-iq2-lanes8/summary.md)、[Compact 原始汇总](../../workload-suite/runs/qk-append-apex-compact-lanes8/summary.md)和[探针计时](../../data/probe-20261228-qk-append/timing.csv)。

## 1. 当前状态（2026-12-28 起点）

### 本次续接：IQ2 与 Compact 同机对照

**2026-12-28 route-sort 长负载复验。** A 仅在 HYV3 融合路由中恢复矩阵 tile 生成，B 跳过；两臂均保留 P3 和 D128 Q 预量化。Release、CUDA 13.3.33、`sm_120a`、Windows、RTX 5070 Ti（驱动 621.47）。A/B 分别为 `build-hyv3-ab/apps/Release/ninfer-serve-routesort-long-a.exe`（`fe08e6a44dab`）与 `build-hyv3-ab/apps/Release/ninfer-serve-routesort-long-b.exe`（`6999644f386a`）；构建记录、单变量源码差异、哈希、启动命令在 [实验记录](../../data/route-sort-long-20261228/arm-a.diff) 同目录。未使用旧对照或覆盖封存二进制；实验 A 的唯一源码改动已逐字节恢复。

两种制品使用各自既有 8 路 INI（IQ2 `configs/hyv3-iq2.ini`，Compact `configs/hyv3-apex-compact.ini`）、INT8-G64、温度 0、top-k 64、上限 1,024 token，使用 `workload-suite/data/real_cand3_minbs5_workload.jsonl` 的 100 条有效 `stop`，各 5 对 AB/BA。以 `B/A−1` 计算配对差；负数表示缩短。预设服务门槛见[候选调研 §1](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)：配对墙钟中位为负且绝对值 ≥2σ，每臂 500/500 `stop`、输出 token 数差 ≤1%。

IQ2：[原始汇总](../../workload-suite/runs/route-sort-long-iq2-lanes8/summary.md)。墙钟各臂中位 54.938→54.684 s；配对 −0.360%（−0.827% 至 −0.268%，5/5 更快，无退化，σ=0.228%，未达 2σ=0.457%）。decode 各臂 1.33241→1.32349 ms/输出 token；配对 −0.639%（−0.682% 至 −0.386%，5/5 更快，无退化）。TTFT p95 各臂中位均 0.34 s，但第 2、3 对均 0.34→0.56 s；prefill 配对中位 +0.330%（−1.169% 至 +0.832%），四对变慢。每臂 500/500 完成且 `stop`、无失败，输出 159,640→159,579（−61、−0.038%）；Graphs 10/10，KV 池 24,576 token、峰值 280/384 页、结束时 active token / 页均为 0，无 lease 回收扩展/截断/挂起。峰值显存均 14,629 MiB，加载后均空闲 975 MiB；平均 GPU 功率 254.56→255.62 W，单轮最高读数 277.6→278.0 W。

APEX-I-Compact：[原始汇总](../../workload-suite/runs/route-sort-long-apex-compact-lanes8/summary.md)。墙钟各臂中位 55.069→54.647 s；配对 −0.715%（−0.819% 至 −0.619%，5/5 更快，无退化，σ=0.083%，超过 2σ=0.166%）。decode 各臂 1.25466→1.24395 ms/输出 token；配对 −0.759%（−1.040% 至 −0.707%，5/5 更快，无退化）。TTFT p95 各臂中位均 0.39 s，第 1 对 0.39→0.40 s、第 3 对 0.39→0.64 s；prefill 配对中位 −0.604%（−0.783% 至 +0.413%），一对变慢。每臂 500/500 完成且 `stop`、无失败，输出 158,609→158,597（−12、−0.008%）；Graphs 10/10，KV 池 22,528 token、峰值 280/352 页、结束时 active token / 页均为 0，无 lease 回收扩展/截断/挂起。峰值显存均 15,379 MiB，加载后均空闲 161 MiB；平均 GPU 功率 257.30→258.80 W，单轮最高读数 271.4→268.4 W。

**决策：保留共享 route-sort 优化，Compact 长负载 Go，IQ2 长负载未通过原墙钟门槛。** 两种制品逐对 decode 都更快；IQ2 墙钟方向一致但不足以按既定门槛确认，且两种制品都有 TTFT 尾部反例，不能判明是否由路由改动导致。不为 IQ2 单独增加未验证的制品分派，也不回退 Compact 已验证的收益。T=13–32 的分派未修改，服务长回放只覆盖八路，未新增该区间计时；复用原有 route-sort 探针和 executor 验证。未验证翻译质量、跨平台或更高并发。完整遥测和实际命令逐轮存于上述报告目录的 `bench.json`、`run.json`、`after.metrics`、`service.err`；复核输出见 [verified-metrics.txt](../../data/route-sort-long-20261228/verified-metrics.txt)。

**历史短负载对照**：RTX 5070 Ti、CUDA 13.3 `120a`，以各自相同 artifact/INI、INT8 KV、温度 0、24 条请求做 5 对 AB/BA。IQ2 wall 中位 −0.45%（−0.92% 至 −0.34%），decode ms/token −0.62%；Compact wall 中位 −0.97%（−1.08% 至 −0.65%），decode ms/token −0.97%。两者均 5/5 降低 wall；每臂 120/120 `stop`，图模式开启，峰值 334 页，结束时 active KV 为 0。IQ2 / Compact 平均 GPU 功率分别 240.84→243.60 W / 249.64→253.36 W；峰值显存各臂相同。每臂 TTFT p95 的中位分别 1.22→1.21 s / 1.37→1.38 s，最差配对 prefill 分别 +0.49%/+1.18%。原始结果在 `workload-suite/runs/route-sort-{iq2,apex-compact}-lanes8/`。

候选已经构建；`ninfer_hyv3_executor_test` 构建目标本身是库，实际需构建 `ninfer_tests`，再从 `build-hyv3-ab/tests/Release` 执行 `ninfer_tests.exe ninfer_hyv3_executor_test`（已通过）。首次单路回放因 8 路 INI 的显式 KV 池超出单路容量曲线而启动失败；两臂同用 `--max-concurrency 1 --kv-capacity 20480` 后通过。

修正后的单路测试沿用相同硬件与量化权重，每臂 8 请求，5 对 AB/BA。IQ2 wall 中位 −1.19%（−1.59% 至 −1.14%）、decode ms/token −1.22%；Compact wall 中位 −1.62%（−1.79% 至 −1.39%）、decode ms/token −1.59%。均为 5/5 wall 改善、40/40 `stop`、CUDA Graphs 开启、峰值占用 39 页、结束后 active KV 为 0；两臂输出总数分别都为 28,520 和 28,155。TTFT p95 的各臂中位分别为 0.21→0.21 s 和 0.24→0.24 s，峰值显存分别为 14,359 和 15,209 MiB（两臂相同）；平均 GPU 功率分别为 184.00→186.16 W、187.98→189.62 W，最差配对 prefill 为 +0.35%/+0.04%。原始结果在 `workload-suite/runs/route-sort-{iq2,apex-compact}-lanes1-kv20480/`。

保留此优化：两种权重、两种并发均实测降低端到端墙钟。没有重新量化或改变 GGUF block/算术；服务回放没有评估翻译质量，也未验证其他 CUDA 架构或 Linux，不能外推。

当前 HEAD 为 `2bb50cb26`（相对 `031898606` 仅文档变更）。使用同一 `ninfer-serve.exe`、RTX 5070 Ti、两份 `validated` artifact 各自的 8 路 INI、INT8 KV、温度 0，对 `workload_20261210.jsonl` 前 24 条做一次 A/A：

| 权重 | wall（s） | 客户端输出 tok/s | TTFT p95（s） | 服务端 decode tok/s | completion tokens |
|---|---:|---:|---:|---:|---:|
| IQ2 | 28.932 / 29.012 | 572.76 / 570.96 | 1.20 / 1.21 | 660.09 / 658.35 | 16,571 / 16,565 |
| APEX-I-Compact | 28.173 / 28.254 | 590.71 / 586.99 | 1.37 / 1.38 | 704.45 / 699.72 | 16,642 / 16,585 |

四次均 24/24 `stop`，确认 CUDA Graphs 开、prompt chunk 2048、峰值 334 页、结束时 `active_kv_tokens=0`；两者加载后空闲分别约 975 / 161 MiB。A/A 墙钟差约 +0.28%，且同一二进制也会因动态批次得到不同输出长度，单对不能估计方差或作逐位判定。原始目录：`workload-suite/runs/abab-20261228-155350/`（IQ2）和 `workload-suite/runs/abab-20261228-155504/`（Compact）。

候选代码保留 `tokens > 16` 矩阵执行的完整排序，只让 `tokens <= 12` 融合路由省去矩阵 tile。独立探针 72 case / 1,440 项通过。对照为 `build-hyv3-ab/apps/Release/ninfer-serve-routesort-control.exe`；候选为同目录的 `ninfer-serve.exe`。构建日志在 `docs/hy-mt3/data/probe-20261228-routesort/`。

IQ2 8 路 Nsight Systems 实测：用已封存的对照二进制、同一 24 条负载与 IQ2 INI，以 CUDA Graph 节点级跟踪捕获；24/24 `stop`，34,499 prompt / 16,576 completion，结束时 active KV 为 0。跟踪时 wall 29.752 s，不能与未跟踪 A/A 作速度对比。累计 kernel 时间 28.553 s，含预热与运行期间的 CUDA kernel，并非串行墙钟。证据在 `docs/hy-mt3/data/profile-20261228-iq2-8/` 的 `report.nsys-rep`、`kern_cuda_gpu_kern_sum.csv` 与 `bench.log`。

| IQ2 实际执行的 kernel | 累计时间 | 占比 | 备注 |
|---|---:|---:|---|
| IQ2_S compact gate/up，R2/T2 | 6.348 s | 22.2% | 109,792 次，均值 57.82 μs，中位 61.79 μs |
| D128 INT8 attention 主实例 | 2.735 s | 9.6% | 单一模板实例，不含其他 attention kernel |
| 3-warp IQ3_S / Q4_K down | 2.187 / 2.022 s | 7.7% / 7.1% | 格式分开评估 |
| IQ2_S prefill 专家矩阵主实例 | 1.236 s | 4.3% | J=128 |
| 融合 route+sort | 0.618 s | 2.2% | 127,558 次，均值 4.84 μs，中位 4.83 μs |
| IQ2_S compact gate/up，R4/T1 | 0.226 s | 0.8% | 17,813 次，均值 12.66 μs；8 路回放中落入单 token 的调用，不是专门的 1 路服务测量 |

在 IQ2 上，融合路由仍各有可量化成本，但 2.2% 只是它在累计 kernel 时间中的份额。更大的下一目标是 IQ2_S 多 token gate/up；单 token 探针必须拿 IQ2 的现行 compact R4/T1 作基线，Compact 则按各自实际 Q3_K/Q4_K dispatch 分别测试。历史 IQ2 大块/高寄存器方案已有退化，不把 Compact 的占用率参数直接搬过来。

### 续接检查点

**2026-12-28 D128 Q 预量化。** 保留原 P3/route-sort 工作树改动。原 P3 B 封存为 `ninfer-serve-d128-q-control.exe`（`2e024a83dfb8`）；P3 A 是 `ninfer-serve-q8-control.exe`（`58a4b2c4...e16e52`），旧 route-sort 对照 `ninfer-serve-routesort-control.exe`（`c53067d7...002ee`）不能作为只差 route-sort 的新对照。

生产 dispatch 在 `d128_attention.cu:733-770`：INT8-G64、单 token、batch≤2 走 `d128_attention_decode_4w<16,4>`；其余单 token 走 `d128_attention<true,16,1,true>`；更宽 decode batch 走 `d128_attention<true,32,4>`。Compact 八路 nsys 确认首条路径；IQ2 八路 P3/route-sort 原始请求 completion 884–2721，超过 `NarrowTokens=16`，应命中第二条（batch 1–2 独有的 4w 路径不会触发）。Compact 单路 completion 903，4w 生产核反复为每个 KV split 的 CTA 重做 8 个 query head 的 normalized Hadamard、两组 warp max、FP16 scale RNE、以该表示 scale 的 reciprocal 做 RN-even INT8 clamp；之后每个 key tile 又按 query scale × 存储 K FP16 scale 缩放 INT8 MMA dot。累计的是 FP32 logits/softmax，概率转 FP16 进入 PV MMA，最终 BF16 输出。八路只有单 token tail 才属于上述路线；整体服务平均数不可等同于此核收益。

`data/probe-20261228-d128-q/` 第一版计时已作废。原失败的 897 条非法读来自非 4w 单 token A 臂错误实例化 packed 模板；约 1.03 的大误差来自 B 臂 packed 分配漏掉紧随量化 Q 的两个 FP32 scale。现按指针选模板、按统一布局分配，并在 1-warp 的 16 行 scratch 内补零未读入的 scale；4w 的每 warp scale 区只容纳 8 行。`valid=0` 的 producer 写零且不读 Q。

RTX 5070 Ti / CUDA 13.3 `sm_120a`：两个复现场景 `(1,63)`、`(7,1)` A/B 逐位相同，memcheck 0 错；68/68 场景两臂均通过独立 FP64 oracle 且逐位相同。冷 L2、25 对交错、含 B 臂预量化的 Graph 计时，batch 1/2/7/8 的各场景配对中位数范围分别为 −36.80% 至 −13.65%、−36.13% 至 −10.72%、−37.54% 至 −4.80%、−37.54% 至 −4.27%；68/68 场景中位改善，单对最差 +7.50%。原始数据 `verify-fixed.csv`、`timing-fixed.csv` 在探针目录。这是 Op 结果。

保留 Blackwell tier 的单 token INT8-G64 预量化路径；同一 Program workspace 在原 split scratch 后增加每个 query head 136 B，按调用流先写后读。产品 D128 FP64 oracle、4w/1-warp 掩码、变更 Q 与 `valid` 的 Graph replay 都通过；68 场景全量探针 memcheck 0 错。B 为 `ninfer-serve.exe`（`6999644f386a`），A 为原 P3 B。相同制品与 INI、温度 0，`workload_20261210.jsonl` 单路 8 请求（KV 池 20,480）、8 路 24 请求，各 5 对 AB/BA：

| 制品 / 并发 | 配对墙钟中位及范围 | 更快对数 | decode ms/token 中位 | GPU 均功率 A→B |
|---|---:|---:|---:|---:|
| IQ2 / 1 | −1.843%（−2.025% 至 −1.716%） | 5/5 | −1.978% | 187.84→190.04 W |
| IQ2 / 8 | −1.273%（−1.620% 至 +2.030%） | 4/5 | −1.536% | 243.66→244.52 W |
| Compact / 1 | −2.003%（−2.252% 至 −1.730%） | 5/5 | −2.181% | 190.40→192.74 W |
| Compact / 8 | −1.501%（−1.914% 至 −0.869%） | 5/5 | −1.651% | 252.84→255.60 W |

每臂全部 `stop`，单路分别 40/40、八路 120/120；输出总量差单路为 0、八路 −0.047% / −0.154%。各组峰值显存两臂相同，最差 prefill +1.296%。IQ2 八路墙钟 σ=1.523%，不主张稳定改善；其他 Blackwell GPU、Linux 和翻译质量未验证。原始报告 `workload-suite/runs/d128-q-{iq2,apex-compact}-lanes{1,8}/summary.md`。下一步：另建只恢复矩阵 tile 生成、P3 和 attention 相同的 route-sort A 臂，再做两制品 5×100；旧封存对照不可替代。

**Q8 当前实现不采用，已撤出产品源码。** 实验补丁 `data/q8-reuse-candidate.patch`，候选 exe `build-hyv3-ab/apps/Release/ninfer-serve-q8-candidate.exe`。RTX 5070 Ti、INT8 KV、温度 0、各 24 请求 × 5 对。Compact 8 路 wall 中位 −0.770%（−2.541% 至 −0.309%，5/5，σ 0.869%，未达约 2σ），decode ms/token −0.871%；IQ2 wall +0.145%（−0.388% 至 +1.321%），decode ms/token +0.227%。IQ2 共享 gate/up 为 BF16，未走复用分支，但仍预留最多 18 KiB scratch；变慢原因未证实。每臂 120/120 stop、CUDA Graphs 开、峰 334 页、结束 active KV 为 0。候选 executor 及两制品 BF16/INT8-G64 eager/Graph 测试通过；未做跨二进制逐位、guard 专项、单路与跨平台验证。原始证据：`workload-suite/runs/q8-reuse-{apex-compact,iq2}/` 和 `data/q8-real-*.log`。

**IQ2 gate/up 第一轮筛选（2026-12-28）：当前两种实现判停，产品路径不变。** RTX 5070 Ti、CUDA 13.3 `sm_120a`，复用旧独立 CUDA 探针的路由快照（实际专家 run 长度、重建的 pair 顺序）和合成 IQ2_S 权重；每个场景 25 轮随机交错，计时前读取 256 MiB 清 L2。126 场景 × 9 变体输出均与探针对照逐位相同；P64 对照另通过独立 CPU 标量解码。P16–P64 的同网格双 launch（按每专家 pair 数分给 T2/T4）中位全慢 8.23%–24.14%，P64 由 73.18 到 80.54 µs（+10.06%）；强制 10 blocks/SM 的 T2 对照在 P64 为 77.28 µs（+5.60%），P16–P64 范围 −0.71% 至 +8.26%。后者编译为 48 regs、80 B 栈、148/220 B spill store/load；探针基线 128 regs，无 spill，和历史生产 NCU 的 64 regs 不同。因此这是实现级负向筛选，不能把绝对耗时外推至生产，也不能否定将专家列表直接并入排序的设计。原始证据：`data/probe-20261228-iq2-split/{probe.cu,build.log,timing.csv,timing.log}`。


1. 用户目标是尽可能提升 NInfer 跑 HY-MT3 的端到端表现，**同时覆盖 IQ2 与 Compact**；文档、代码和落盘数据都要与真实执行交叉核对。保留原 GGUF blocks 和数值/翻译语义。Windows 工作目录为字面路径 `<workspace>\ninfer-all`，反斜杠后面的 `n` 不是转义。
2. 先查 `git status --short`、进程和运行目录，只补缺失测试。Windows Release 构建目标为 `ninfer-serve` 和 `ninfer_tests`。
3. route-sort 四组短回放覆盖两种权重与两种并发；短回放 IQ2 8 路 −0.452% 小于约 2σ＝0.504%，单次 A/A 差约 +0.28%。短回放按各 run 的 `Σ(平均 GPU W × wall) / Σ输出 token` 粗估，IQ2/Compact 8 路分别 +0.57%/+0.63%，单路 −0.14%/−0.74%；不代表整机能耗。5×100 结果和保留决定见页首。
4. §3.2 的 P3 已通过逐位核对和 Compact 单路 decode 验收；八路无稳定差异。仅 RTX 5070 Ti 的默认 profile 在 `120a` 后端选用 Q3_K 单 token 特化；IQ2_S 和 Q4_K 不接入。
5. 待补证据：Compact 22,528 池的长 prompt 与低显存边界、P4 翻译质量。22,528 暂保留依据是 24 请求的 TTFT 收益；100 请求 soak 未触及 20,480 池上限，加载后空闲显存由 259 降至 161 MiB。

### 1.1 已落地的运行点与吞吐

| 项 | 现状 |
|---|---|
| Compact artifact | `models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`，14,047,939,584 B；8 路 / 22,528 INT8 池 / `max-context 20480` / `decode-rounds-per-prefill 1` / `--no-thinking` |
| Compact 实测 | 24 条真实负载、temp 0、5 对交错：聚合 591.1 tok/s，wall 28.09 s，TTFT p95 1.39 s，e2e p95 11.42 s；合并改动相对 12 月 26 日基线 wall −3.24%（σ 0.24%，5/5） |
| Compact 内存 | 加载后 weights 13,387.9 MiB、KV 1,089.0 MiB（352 页）、workspace 318.8 MiB、free 161 MiB、prompt chunk 2048、CUDA Graphs 开 |
| Mini artifact | `models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer`，11,280,649,216 B；12 路 / 31,232 池实测聚合 706.1 tok/s、wall 23.32 s、TTFT p95 1.91 s、free 2,333 MiB |
| 质量 | 两个 APEX artifact 都没有翻译质量评测（人工/COMET-QE）；Compact 保持默认，Mini 不设为默认 |
| 配置与脚本 | `configs/hyv3-apex-compact.ini`（22,528）、`configs/hyv3-apex-mini.ini`（31,232）与 `docs/hy-mt3/reference/launch/start-ninfer-apex-i-{compact,mini}.ps1/.cmd` 参数已同源 |

### 1.2 已知瓶颈（2026-12-27 nsys/ncu）

Compact 8 路 24 请求捕获（总内核时间 28,546 ms）：decode MoE Q3_K gate/up 22.6%（67.3 µs/次，已用 occupancy floor 改善 10–19%）、dense BF16 vector 投影 19.6%（已证明被 PDL 重叠，不可回收墙钟）、attention 15.5%、prefill MMQ 14.3%、Q3_K down 11.9%、Q4_K gate/up 5.5%（仍走 generic）、router 4.3%、Q4_K down 2.9%。

- Compact 47 个 MoE 层中 9 层（1–4、43–47）的 gate/up 是 Q4_K，仍走 generic `moe_vector_swiglu`（源 GGUF 元数据确认；此前文档误记为 10 层）。
- 在这次 2026-12-27 捕获中，单 token（`chunk==1, pairs==8`）的 Q3_K 与 Q4_K gate/up 都走 generic；单路服务端解码 222.7 tok/s。当前 Q4_K 仍走 generic，Q3_K 在 RTX 5070 Ti 的默认 profile 与 `120a` 后端上选用 §3.2 的特化。
- 8 路吞吐平台约 690 tok/s 服务端 / 580 tok/s 客户端；9 路以上无收益，host/disk 专家、前缀缓存、T=3/4、热冷分桶、LUT 搬 SMEM 均已判停，不重开。

## 2. 本轮计划

| 顺序 | 工作项 | 目标 | 状态 |
|---|---|---|---|
| P1 | 22,528 池 soak 与默认化确认 | 用 100 条真实集做 5×100 配对，确认 22,528 相对 20,480 的 Go 条件在长负载下仍成立 | **完成（2026-12-28）**：100 请求 5 对 wall +0.013%（σ 0.51%）、TTFT p95 两臂均 0.39 s、峰值 280 页、安全条件全过；Go 条件 3 未满足（差异未证实、非回归）。**决定：维持 22,528 默认**——24 请求主负载 5 对 wall −1.09%（5/5）、TTFT p95 3.32→1.39 s；100 请求负载峰值 280/320 页，20,480 从不触顶，回退不会带来收益。报告：[22528 soak](../measurement/HY-MT3-APEX-Compact-22528-soak-2026-12-28.md) |
| P2 | Q4_K gate/up 专用核探针 | 为 9 层 Q4_K gate/up 做新结构 small-T 核；Go 则接入 dispatch 并做 5×100 服务 ABAB | **完成（2026-12-28）**：No-Go——最佳 `stream-R2-plain-min6` p64 真实加权 −2.32%（p90<0 4/10）、p96 −3.97%，未达 ≥3%；T=1 全部退化、低 active 边界退化。维持 generic。报告：[P2 探针](../measurement/HY-MT3-APEX-P2-Q4K-gate-up探针-2026-12-28.md) |
| P3 | 单 token gate/up 核探针 | 逐位正确；同机配对确认实际收益，不设最低幅度 | 完成：Q3_K 单路 decode Go；八路无稳定差异；IQ2_S/Q4_K No-Go |
| P4 | Mini 质量对照 | 50 条长文语义评审；未通过前 Mini 不得设为默认 | 挂起（需产品/人工评审） |
| P5 | attention / prefill MMQ / router 等串行链候选调研 | 只做代码与历史证据调研，产出可证伪的候选清单；不直接改产品 | **完成（2026-12-28）**：报告 [串行链候选调研](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)；候选 1 route+sort 跳过 tile 列表（0.7–0.8% 估计）、2 q8 激活复用/融合（0.65–0.9%）、3 Q3_K prefill MMQ padded cp.async（0.9–1.35%，需 third_party 授权）、4 D128 Q 预量化、5 Q3_K down G=4/T=2、6 prepare_qk+KV append 融合、7 router tile8、8 residual+rmsnorm 融合 |

**完成定义**：P1 给出确认或回退决定并同步配置/文档；P2、P3 各自有 Go/No-Go 与逐位/服务证据；P5 给出候选清单（每个候选注明形状、当前路径、历史是否已判停、探针设计）；文档与当前行为一致；`git diff --check` 通过。任何 No-Go 保留反例，不以新名字重开。

## 3. 原型设计（供子代理执行）

### 3.1 P2 · Q4_K gate/up 专用核

- **形状**：K=2048（8 个 256 值 Q4_K 块），N=768（gate/up 各 768 行），128 experts，top-8，chunk=1/2（pairs=8 / 64–96）；输出 BF16，SwiGLU 融合，每 (pair,row) 必须保持现有 64 个 32-value slice 求和顺序与字节。
- **为什么现有 compact Q4_K gate/up 慢**：现模板 `<Q4_K, Up=true, R=2, T=2>` 比 generic 慢 0.7–9%；而 Q4_K down 比 generic 快 10–22%，说明不是格式本身，而是 up 的 pair 归约/块级开销占主导。
- **可试方向**（独立探针，先不改产品）：① 参考 down 的 32 行/3 warp 布局或每 warp 更多行；② 把 gate/up 两表拆成更少同步点/分别加载；③ 每 pair 归约改更短线程组（warp shuffle 或 16/32 线程组）；④ 复用 down 的 R/T 组合在 up 上的行映射；⑤ 单独调 `MinBlocks`/寄存器上限。每个变体报告 regs/local/shared/occupancy。
- **探针目录**：`docs/hy-mt3/data/probe-20261228-q4k-up/`（gitignored）；独立 `.cu` 复制现有 `compact_expert_*` 与 decoder/LUT，**不要**改 `ggml_bridge_compact.cuh`，避免触发 `ggml_bridge.cu` 26 分钟重编。
- **正确性**：与 generic `moe_vector_swiglu` 及 `gguf_expert_cpu` 标量 oracle 逐字节比较（0 diffs，含 ±0）；真实 Q4_K blocks 与真实路由分布（128 专家、8 active、含乱序 active 列表与部分 T-pair）。若接入产品：`ninfer_linear_gguf_moe_compact_test`、`ninfer_linear_gguf_vector_rows_test`、`tests/ops/linear/test_gguf_compact_kq.cu` 0 diffs，`ninfer_hyv3_real_artifact_test` 的 eager/Graph 与 1/8/12 路 logits 不变，`compute-sanitizer` memcheck/racecheck/synccheck。
- **性能**：25 个有效 AB/BA 轮次、冷 L2（256 MiB 只读流，计时窗外），报 median/p10/p90、最差点、全部退化、regs/local/shared/occupancy、`dram__bytes_read`、`sm__throughput`、主要 stall。Go：8 路真实路由的 9 层加权 Op 中位 <0 且 p90<0、≥3%；接入后 5×100 服务 ABAB wall 中位 <0 且 ≥2σ；无 batch 8 以外退化。No-Go：8 路加权 <3%，或只有 chunk=1 有收益而 chunk=2 退化。

### 3.2 P3 · 单 token gate/up 核

- **形状**：t=1、top-8，共 8 个 token–expert pair；K=2048、N=768、128 experts。Compact 的 Q3_K（38 层）与 Q4_K（9 层）分别报告，IQ2 的 IQ2_S 对照另报；SwiGLU 融合输出 BF16，要求字节级一致。现成探针只有 Compact 真实权重 bank，IQ2 需另提取权重并核对路由。
- **问题**：现有 `<R=4,T=1>` 形态仍按 pair 循环；单 token 无跨 token 复用，归约与行分配可以更直接。
- **可试方向**：每 warp 负责更多行、4–8 warp 一块、去掉 pair 循环通用尾部、gate 与 up 同 slice 解码复用、针对 pairs=8 特化（去掉 active pair 边界分支）；若只对 Q3_K 或 Q4_K 有效，只接线该格式。
- **探针目录**：`docs/hy-mt3/data/probe-20261228-t1-up/`（gitignored）；独立 `.cu`，不改产品头。
- **正确性**：同 P2 的逐字节 oracle 与测试；真实 artifact 1 路 eager/Graph logits 不变。
- **性能**：先做独立探针，25 轮冷 L2，t=1、pairs=8，各格式分别报。数值过关且探针有收益再接入候选构建：单路 150-token、温度 0，记录 decode ms/token；八路记录服务墙钟；两者各做 5 对同机同制品 AB/BA。用户已取消原 `≥5%` / `≤+0.5%` 硬线；任何可复现的实测收益都计入，编译耗时不作为取舍依据。配对方向不稳定或差异无法与运行波动区分时标为未证实；若并发间有取舍，分别报告，不把局部收益写成全面改善。

**2026-12-28 探针决策。** Windows、RTX 5070 Ti、CUDA 13.3 `sm_120a`、PDL 关。当前无服务占卡。现用 `ninfer-serve.exe` 与保留的 `ninfer-serve-q8-control.exe` 哈希一致，且与 route-sort 短回放 B 臂原始摘要一致。两种 Compact 单 token 的生产对照均为通用标量加载向量核；IQ2_S 对照为生产 R4/T1。复用 Compact layer 1（Q4_K）/20（Q3_K）的真实 bank，同时从本机 IQ2 GGUF 拷贝 layer 1/20 的原始 IQ2_S 块。每个 bank 使用现有文件中 11 个满足 8 个不同专家的路由；不符合单 token top-8 不重复约束的样本不参与。IQ2 与 Q3_K 的专家列表来自 Compact 样本重放，非逐层、逐制品捕获；激活为合成 Q8_1。独立标量解码、按语义边界取整及 BF16 与四个候选和生产核比较，合计 1,351,680 项，0 差异。

每个路由及候选 25 对 AB/BA，256 MiB 只读清 L2，CUDA event 计时；下表负数为缩短。括号为逐路由配对中位数的最小至最大，覆盖所有变体的退化点；变体编号为每块 warp 数 × 每 warp 行数。

| 格式 | 1：4×2 | 2：4×4 | 3：8×2 | 4：4×1 | 决定 |
|---|---:|---:|---:|---:|---|
| IQ2_S | −8.20%（−11.16 至 −4.75） | −6.68%（−9.56 至 −2.46） | −8.38%（−11.33 至 −3.85） | −3.13%（−6.20 至 +1.83；2/22 退化） | 探针 Go：优先 4×2，最差路由较好 |
| Compact Q3_K | −6.31%（−9.00 至 −3.73） | −7.98%（−9.64 至 −5.08） | −8.04%（−9.09 至 −4.05） | −14.56%（−16.67 至 −10.61） | 探针 Go：4×1 |
| Compact Q4_K | +0.12%（−1.39 至 +2.56；4/11 退化） | +0.24%（−1.00 至 +2.39；6/11 退化） | −0.13%（−1.49 至 +1.03；3/11 退化） | 0.00%（−1.85 至 +3.30；2/11 退化） | No-Go：无稳定收益 |

原始证据：`data/probe-20261228-t1-up/{build-prototype.log,verify-compact.log,verify-iq2.log,timing-compact.csv,timing-iq2.csv}`。独立原型 Q3_K 56 regs、IQ2_S 40 regs，均无 spill；相应对照为 56 / 79 regs。IQ2_S 4×4 有 4 B spill load/store 与 8 B 栈。

**接线复测。** 对实验接线的实际 kernel 入口做独立复测；编译时探针、产品的同名模板触发 ADL 歧义，改名后通过。第一版的 active-count 防护与重复专家循环数值逐位一致，但 IQ2_S 4×2 中位 **+8.51%**（逐路由 +3.87% 至 +13.42%），Q3_K 4×1 **−1.49%**（−8.21% 至 +3.35%）。取消第一版服务构建。第二版将常见单 pair 与重复专家的后备路径分离，两个制品各 22 case 无差异；IQ2_S 仍慢 **+4.97%**（+1.09% 至 +8.91%，22/22 退化），判 No-Go，恢复生产 R4/T1；Q3_K **−8.70%**（−11.54% 至 −4.41%，11/11 改善），只有它进服务候选。重复专家后备、真制品 logits、跨平台结果未由本探针验证。各版原始数据：`data/probe-20261228-t1-up/{verify-product-*-v1.log,timing-product-*-v1.csv,verify-product-*-v2.log,timing-product-*-v2.csv}`。

**执行结果。** Q3_K Release 构建完成（`data/probe-20261228-t1-up/candidate-build-v2.log`，链接器警告 LNK4199 未阻断）。Compact 真制品 BF16 / INT8-G64 的候选内部 eager/Graph logits 逐位通过（`candidate-real-artifact.log`）；未做跨二进制全模型 logits 比较。温度 0、INT8 KV、并发 1、KV 池 20,480、同一请求 150 输出 token，5 对 AB/BA：decode 中位 4.292→4.215 ms/token，配对 **−1.788%**（−2.033% 至 −1.478%，5/5）；墙钟配对中位 −0.639%（−3.050% 至 +0.387%），有一对退化，墙钟收益尚不稳。输出 token 数两臂一致，无失败。原始结果 `workload-suite/runs/p3-apex-compact-lanes1/`。

八路 24 请求 × 5 对 AB/BA、KV 池 22,528：配对墙钟中位 **+0.111%**（−0.474% 至 +0.360%，2/5 更快，配对标准差 0.340%），decode ms/token **−0.108%**（−0.510% 至 +0.239%），均无稳定差异。最差 prefill +1.141%。两臂各 120/120 `stop`、无失败，输出 token 82,977→83,015（+0.046%）；GPU 平均功率 250.84→251.58 W，峰值显存 15,379→15,383 MiB（遥测观测，未单独归因）。原始结果 `workload-suite/runs/p3-apex-compact-lanes8/`。**Q3_K Go：保留候选接线，已确认的收益限于本机 Compact 单路 decode；不声称八路收益。IQ2_S/Q4_K No-Go，保留生产路径。** 其他平台未验证，route-sort 原 5×100 仍待补。

### 3.3 P5 · 串行链候选调研（只读）

- 目标：在已判停项之外找新的、可证伪的串行链优化候选，重点是 attention（decode D128 INT8 15.5%）、prefill MMQ（14.3%）、router/route+moe_sort（4.3%）、Q3_K down（11.9%）与单 token MoE（0.6%）。
- 要求：每个候选给出涉及文件/函数（`file:line`）、当前 kernel 路由与形状、2026-12-19 至 2026-12-27 历史报告是否已判停及证据、建议探针设计（正确性 oracle、性能对照、Go/No-Go 门槛）；不要提出已判停的 T=3/4、热冷分桶、LUT 搬 SMEM、host/disk 换吞吐、前缀缓存默认开、9–12 路 / 24,576 等。
- 交付：`docs/hy-mt3/reports/analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md`（只写分析与候选，不改代码）。

### 3.4 P5 调研结论与本轮后续顺序

报告：[HY-MT3-APEX-串行链候选调研-2026-12-28.md](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)。P2/P3 之外的候选（均为估计上界）：

| 排名 | 候选 | 估计墙钟 | 备注 |
|---:|---|---:|---|
| 1 | 融合 route+sort 跳过未使用的 tile 列表（decode ≤12） | 0.7–0.8% | 改动小；`moe_sort_body.cuh` 在 ≤12 不写 tiles，需同步 `test_executor.cpp` 的数组契约 |
| 2 | q8 向量激活复用/融合（shared+routed 共用一次；d2048 norm 写 q8） | 0.65–0.9% | 可逐位；跨 op 复用 |
| 3 | Q3_K prefill MMQ padded `cp.async` | 0.9–1.35% | **需 `third_party` 修改授权（待用户批准）** + 30–45 min 重编 |
| 4 | D128 attention Q 预量化 | 8 路 0.2–0.6% / 单请求 1–2% | 未判停；与 P3 单请求方向一致 |
| 5 | Q3_K down compact G=4/T=2 网格粒度 | 0.35–0.85% | 紧邻已终止 compact 线，门槛从严 |
| 6 | prepare_qk 融合 INT8-G64 KV append | 0.3–0.6% | 单请求约 1% |
| 7 | router logits tile8 / prefill L2 复用 | 0.3–0.6% | tile4 已 Go，tile8 未试 |
| 8 | residual + 下一层 input rmsnorm 融合 | 0.33% | 未试 |

**候选 5（Q3_K down G4/T2）：Op No-Go。** 本机历史生产 profile 中 Q3_K down 占 11.9%，优先试每 CTA 32→16 行、网格 x 64→128，保留 T=2、解码、归约和固定点求和。独立探针使用 Compact GGUF layer 20 原始 Q3_K 块、合成 Q8_1 激活、12 个路由场景（既有重放分布与合成偏斜），G8/G4 对按块解码和语义舍入的独立 CPU 标量 oracle 共 270,336 个固定点输出零差异；memcheck、initcheck、racecheck、synccheck 均零错误。探针首次复制漏掉函数结尾及命名空间，已修正；sanitizer 通过 CUDA 13.3 的 `.bat` 入口运行。独立探针不启用图 PDL。

每场景 25 对 AB/BA，256 MiB 清 L2。T=7/8 八个场景的配对中位全慢 **+0.93% 至 +4.95%**，p90 **+6.19% 至 +10.95%**；T=1/2 普通形状中位 **+1.14%/+1.25%**，合成偏斜中位 **−13.14%/−9.80%** 但 p90 **+25.03%/+9.89%**。G4 静态共享内存 6,144→3,072 B，但两臂均为 72 regs、9 blocks/SM，无 local memory；CTA 数翻倍且未增加驻留块数。未达主场景 −3% 和尾部门槛，不接入，不跑两制品服务对照，不外推到 IQ2。证据：`data/probe-20261228-q3k-down-g4/{probe.cu,build.log,verify.log,timing.csv,memcheck.log,initcheck.log,racecheck.log,synccheck.log}`。

P2 已判停，P3 和 D128 已完成，候选 1 长负载结果见页首；候选 2 的 shared/routed Q8 复用已撤回，候选 5 已判停。不重复跑已判停实现。候选 3 在获得用户对 `third_party` 修改的明确授权前不启动；其余候选从 prepare_qk + KV append 融合起。D128 split cap 12–16 暂不重开（除非后续候选收益不足且用户接受 >3,072 上下文退化）。

## 4. 任务分派与进度

| 子代理 | 工作项 | 范围与交付 | 状态 |
|---|---|---|---|
| A | P1 soak | `abab.py` 5 对 × 100 请求，22,528 vs 20,480；证据目录 `docs/hy-mt3/data/verify-20261228-p1/`；核对 Graphs/free/stop/pages/completion 差；更新 handoff 进度（或交回结论由主 agent 记账） | 完成：报告 `reports/measurement/HY-MT3-APEX-Compact-22528-soak-2026-12-28.md`；Go 条件 3 未满足，安全条件全过 |
| B | P2 Q4_K gate/up 探针 | 独立 probe 目录 `docs/hy-mt3/data/probe-20261228-q4k-up/`、逐位 oracle、Op 计时、Go/No-Go 报告；不改产品头 | 完成（No-Go）：675/675 逐位、44/44 oracle；最佳 p64 −2.32%、未达 ≥3%；报告 `reports/measurement/HY-MT3-APEX-P2-Q4K-gate-up探针-2026-12-28.md` |
| C | P5 串行链调研 | 只读代码与历史报告，输出候选报告 | 完成：报告 `reports/analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md` |
| D | P3 单 token 探针 | 独立 probe、逐位 oracle、单请求/8 路配对 | 完成：Q3_K 单路 decode Go；八路无稳定差异；Q4_K、IQ2_S No-Go，见 §3.2 |
| E | 候选 1 route+sort 跳过 tile 列表探针 | 独立 probe 目录 `docs/hy-mt3/data/probe-20261228-routesort/`；先编写并编译（不占 GPU），GPU 空出后跑正确性与计时 | 探针已完成（verify 72 case/0 fail；25 轮冷 L2 中位约 −1~−2 µs，wins 18–24/25）；已接入，长回放未验收 |

## 5. 进度日志

- 2026-12-28 开轮。确认基线 `031898606` 已提交（含 2026-12-27 Q3_K occupancy、22,528 池、计划与报告）；旧 handoff 归档到 [HY-MT3-APEX接入2026-12-27handoff.md](HY-MT3-APEX接入2026-12-27handoff.md)。本页建立，开始分派 P1/P5。
- 2026-12-28 数据源更正：计划 §2.2 的 `--source workload_20261210.jsonl --count 100` 不成立（该文件 36 行、24 条有效，`bench_throughput.py` 在样本数不足时直接报错）；100 条真实集用 `docs/hy-mt3/workload-suite/data/real_cand3_minbs5_workload.jsonl`（110 行、100 条有效 `stop`）。P1 的 100 请求 ABAB 用该源。
- 2026-12-28 P1 soak 完成（子代理 A）。5 对 × 100 请求，A=22,528、B=20,480：两臂各 500/500 `stop`、failed=0，completion 差 +0.013%，10/10 Graphs 开，free 161/259 MiB，峰值页 280/280（≤352），`active_kv_tokens=0`。wall 中位 22,528 相对 20,480 +0.013%（σ 0.51%），TTFT p95 两臂均 0.39 s，聚合 567.7 tok/s、服务端 779 tok/s；该负载平均 prompt 995.6、completion 317.2 token，峰值 280 页 < 20,480 池 320 页，故 20,480 未触顶、无 TTFT 差异。按计划 Go 条件 3 未满足（差异未证实、非回归）。决定维持 22,528 默认（依据 24 请求主负载 5 对 wall −1.09%/5/5、TTFT 3.32→1.39 s，且 100 请求无回归）；报告：[22528 soak](../measurement/HY-MT3-APEX-Compact-22528-soak-2026-12-28.md)。
- 2026-12-28 P5 串行链调研完成（子代理 C）。报告列出 8 个候选与已判停清单；排序：route+sort 跳过 tile 列表（616 ms/2.16%，估计 0.7–0.8% wall）、q8 激活复用/融合（590 ms/2.07%，0.65–0.9%）、Q3_K prefill MMQ padded cp.async（2.26 s/7.9%，0.9–1.35%，需 third_party 授权）、D128 Q 预量化、Q3_K down G=4/T=2、prepare_qk+KV append 融合、router tile8、residual+rmsnorm 融合。开始分派 P2 探针与候选 1 探针。
- 2026-12-28 P2 Q4_K gate/up 探针完成（子代理 B）。源 GGUF 元数据确认 Q4_K gate/up 为 9 层（1–4、43–47）、Q3_K 为 38 层（5–42），同步更正 handoff/计划中的“10 层”与“24 slice”笔误。探针 `docs/hy-mt3/data/probe-20261228-q4k-up/`：`--verify --scenarios=all` 675/675 `diffs=0`，`--oracle --verify --scenarios=all` 44/44 `diffs=0`（独立 CPU 标量 oracle）；25 轮冷 L2 AB/BA 共 19 个 T=2 变体 + 9 个 T=1 变体。**No-Go**：最佳 `stream-R2-plain-min6`（R=2、T=2、MinBlocks=6、plain 加载）真实 p64 加权 −2.32%（9 层 medoid −2.56%，p90<0 4/10）、p96 −3.97%，未达“中位 <0 且 p90<0、≥3%”；T=1 全部慢 2.4–21.7%，低 active 边界（a=2）慢 10–15%；`Warps=8` 因 112 B stack/312 B spill 慢 36–52%；显式权重复用变体（v17/v18）不敌 plain（编译器已 CSE）。决定维持 generic `moe_vector_swiglu`，不改产品头、不触发重编。报告：[P2 探针](../measurement/HY-MT3-APEX-P2-Q4K-gate-up探针-2026-12-28.md)。
- 2026-12-28 route-sort 探针 72 case / 1,440 项通过；冷 L2 中位约省 1–2 µs/次，skewed T=1 仅 −0.6%，T=9 有尾部离群；产品实测见页首。

## 6. 本机注意事项（沿用）

- **构建树与 GPU 归属**：`build-hyv3-ab` 与 5070 Ti 由主 agent 统筹；同一时刻只允许一个子代理占用 GPU 做计时/回放。子代理用独立 `<workspace>/probe-*` 或 `docs/hy-mt3/data/probe-*` 与独立 nvcc 目标；探针编译不占 GPU，可与服务端测量并行。
- **重编代价**：改 `src/ops/linear/gguf/ggml_bridge_compact.cuh` 会触发 `ggml_bridge.cu` 全量重编（实测 26–45 分钟）；探针阶段绝不改产品头。后台构建用 PowerShell `Start-Process -WindowStyle Hidden` 脱离工具会话。
- **服务端 A/B 的 exe 必须同目录**：基线/候选副本放 `build-hyv3-ab/apps/Release/`，否则缺 `av*.dll` 报 `0xC0000135`。
- **运行时目录**：从 `build-hyv3-ab\apps\Release\` 或 `tests\Release\` 启动以解析同目录 DLL。
- **Python**：`<repo>/.venv-hyv3/Scripts/python.exe`（3.11）；命令用 `-B -X utf8`。
- **GPU 空闲确认**：测量前确认无残留 `ninfer-serve.exe` / 探针进程；空闲卡 GPU 时钟会降到 195 MHz，探针必须先预热再计时。
- **运行时日志**：每个采用点必须从 `service.err` 核对 `HYV3: ... CUDA Graphs`（不能只看显存）；加载后 free、峰值页、`active_kv_tokens=0` 记录进证据。
- **数据目录**：`docs/hy-mt3/data/` 与 `docs/hy-mt3/workload-suite/runs/` 被 `.gitignore` 排除，证据写在那里，不提交；报告/计划/交接提交到 `docs/hy-mt3/`。
- **提交**：本轮不自动 commit；用户要求提交时按仓库规范提交已接受的代码/配置/文档，不提交探针与临时 ini。

## 7. 参考入口

- 上一轮归档：[HY-MT3-APEX接入2026-12-27handoff.md](HY-MT3-APEX接入2026-12-27handoff.md)
- 计划：[HY-MT3-APEX性能提升计划-2026-12-27.md](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md)
- 产品文档：[product/hyv3.md](../../product/hyv3.md)
- 2026-12-27 归因与 occupancy 报告：[HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md](../measurement/HY-MT3-APEX-Compact解码内核归因与Q3_K-occupancy-2026-12-27.md)
- 已完成/未完成清单：[已完成](HY-MT3-APEX接入已完成2026-12-26.md) · [未完成与风险](HY-MT3-APEX接入未完成与风险2026-12-26.md)
