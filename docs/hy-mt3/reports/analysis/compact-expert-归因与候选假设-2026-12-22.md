# compact expert 两核归因分析与候选假设（2026-12-22）

> **验收方裁决（2026-12-23，覆盖 §1.3 与 §7.1 的待定项）**：归档 NCU 的 `dram__bytes_read`（8.1 MB / 19.22 MB）是 replay 未刷 L2 的假象，不能用来定性；按物理量与冷 L2 探针采信分核 `59–84%`（`3.68 GB/轮 ÷ 5.84 ms ≈ 630 GB/s`，且冷 L2 的 a44 探针 74.3 µs 与生产 73.8 µs 等同）。
> 因此 **§7.1 中“up 解码项 3.42 ms ≈ 现 3.47 ⇒ 可回收仅 −0.05 ms”不成立**（它来自与字节项共变的 α 拟合）；up 的可重叠空间应按字节底 `2.32 ms` 计（约 `1.15 ms/轮`），H1 的预期收益因此**大于**正文的 `−0.63 ms/轮`。
> 其余结论未变：行/专家映射、`⌈c_e/2⌉` 解码冗余、`s_red` 冲突 ≤1.7%、空 CTA ≤1%、LUT 上界已封、D3/T=4 与 B2b 不得重开。当前在行依据见 [handoff.md](../../handoff.md)。

> **文档性质：这是一份「归因分析 + 探针设计」，不是已实现、未经批准的产品改动。**
> 本文不修改任何源码，不含已落地结论；第 5、6 节的假设都带有**否证条件**，任何一条被否证都应直接关闭，不得换名重开。
> 本文所有收益数字都是**单项上限**，**不可相加**；第 7 节给出为什么 profile 份额（26.49% / 18.25%）不能当作可回收时间。
>
> 目标 workload（沿用验收方已核对的口径）：HY-MT3-30B-A3B IQ2 artifact（HYV3 族，48 层，第 0 层 dense，1–47 层 128 路由专家 + Top-8，`moe_intermediate_size=768`，hidden 2048），12 路并发、INT8 KV、每轮一次 decode、device experts，100 条 temp 0 回放。基线 wall 49.003 s（prefill 12.367 s / decode 36.619 s，n_decode 2891）。

---

## 0. 结论摘要（先读这段）

1. **两个核不是同一类瓶颈，而且剩余空间不对称（具体权重受第 1.3 节那条待测口径影响）。** 若按探针拟合的 `α=1.12 µs/pair-iteration` 与生产 `Siter≈65`，up 的解码项 ≈ 72.8 µs ≈ 实测 73.8 µs（**可重叠空间只剩 ~1 µs**）；而 `compact_expert_down_3w_kernel`（down）的字节项是 33.2 µs、实测 52.5 µs，**有 ~19 µs（36%）暴露在「两次 barrier + 首触延迟」上**。Q4_K（解码便宜、字节更多）DRAM 达 75.29%、SM 仅 21.08%，就是后者的“对照组”。
2. **已知两条判停路线（全局 T=3/4、热冷分桶 D3）失败的原因可以互相印证，且都不必重开**：T>2 用「-50% 解码量」换「-37% 占用率」净亏；而分桶**根本无法降低 per-expert 的 `⌈c/2⌉` 冗余**（第 3.1 节），把一次发射切碎又降并发、加尾部（第 3.5 节）。
3. **本轮提出 2 个与已判停路线本质不同的假设，且分别对应两个不同的项**：H1（down 的 19 µs 暴露时间 → 去屏障/双缓冲 + 占用率；up 只留 ≤8%）、H2（up 的解码项：48–56 条符号/索引指令 → SIMD 比较形态，构造上逐位等价）。二者的否证条件在第 5.3 / 6.3 节，且**主目标不重叠**（H1 主攻 down，H2 主攻 up），所以它们的否证实验互不污染。
4. **整条 compact 方向的收益账本（第 7 节，均不可相加）**：理想（每核都到 max）−0.63 ms/round ⇒ wall 49.0 → 47.5 s；若再叠加 H2（up 解码项 −12%）⇒ 46.5 s；现实预期 −0.36 ~ −0.78 ms/round ⇒ wall 47.1 s ~ 46.1 s。**这远低于 profile 份额暗示的 32.4%**，差额来自：首触字节有硬低限（3.68 GB/round ⇒ 4.11 ms@峰值）、up 在现有拟合下已接近解码项、down 两核的理想上限就是字节项、LUT 成本上界已被实测钉死（27%）且 T>2 已判停。
5. **建议验收方下一步先做一件事：一次零改码的 NCU 口径核对**（两个核各采 8 个计数，见第 8 节）。因为现在仓库内对「12 路下单次 up 发射到底读了多少 DRAM 字节」存在 19 MB vs 40–44 MB 的矛盾（第 1.3 节），而这个数字决定 H1/H2 的排序与上限。

---

## 1. 口径与已核实的事实

### 1.1 直接复用（验收方已核对，本文不重测）

| 事实 | 值 | 出处 |
|---|---|---|
| 基线 wall / prefill / decode / n_decode | 49.003 s / 12.367 s / 36.619 s / 2891 | 任务给定 |
| 入图 kernel 总计（100 条回放全量） | 35,496.957 ms | `docs/hy-mt3/data/verify-20261219-r5/nsys-r3-100/profile_summary.json` → `all_graphs` |
| `compact_expert`（up, IQ2_S） | 9,402.64 ms / 138,603 calls（26.49%） | 同上 |
| `compact_down_IQ3_S_smemlut` + `compact_down_Q4_K` | 2,877.752 ms（57,984 calls）+ 3,219.545 ms（67,827 calls） | 同上；合计 6,097.3 ms = 17.18% |
| 12 路稳态图 `graphId_71_steady12` | 30,769.869 ms；up 8,375.749 ms / 113,505 = 47 层 × 2,415 步；IQ3_S 57,960 = **24 层** × 2,415；Q4_K 55,545 = **23 层** × 2,415 | 同上 → `graphId_71_steady12` |
| 真实路由（12 路 = 96 pairs）活跃专家数 | 均值 **43.6**（replay100）/ 44.2（replay24），单专家 pair 数 1/2/3/4/5+ = 53.1%/20.7%/9.9%/5.6%/10.7% | `docs/hy-mt3/data/probe-20261219-r4/route_stats_summary.json` → `by_pairs["96"]` |
| 已判停：全局 T=4 / T=3 | 真实 E=128 下 IQ2_S up 退化 10.7–10.9%、IQ3_S down −3.3%、Q4_K −6.1% | 任务给定；逐分箱数据见 `docs/hy-mt3/data/probe-20261219-r4/probe_r4_results.csv` |
| 已判停：热/冷分桶 D3 | 即使零分桶开销 up 仍 +1.51~+2.14%，down 多数 +5~24%，per-bin 全退化 | `docs/hy-mt3/reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md:70-78,97` |
| 已判停：IQ2_S LUT 搬 SMEM | 表成本上界 **−27%**（不可达实现），SMEM 形态 **+12%** | `docs/hy-mt3/reports/measurement/HY-MT3-B2b-IQ2S查表成本上界-2026-12-17.md:5-20` |
| 已判停：IQ3_S SMEM LUT | −0.2%（中性），"无表" 上界 −20% | `docs/hy-mt3/reports/measurement/HY-MT3-B2-IQ3S-SMEM-LUT-判停-2026-12-17.md:20-50` |
| 已判停：`s_red` 转置/padding | `bank_ld ≈ 148K`，`short_scoreboard 0.25`、`mio_throttle 0.05`、`long_scoreboard 21.88` → 不追 | `docs/hy-mt3/reports/implementation/HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md:28` |

### 1.2 我在仓库内复算/核对得到的数字（本文新增，均可由归档数据复现）

**(a) 每 call 的矩阵字节（源码可证，与 NCU 字节计数逐位吻合）**

| 核 | 每专家矩阵字节 | 计算 | 核对 |
|---|---|---|---|
| up（IQ2_S，gate+up 各 768×2048） | **1,007,616 B** | 2 × 768 行 × 8 块 × 82 B | 1 路冷 L2 NCU 实测 `dram__bytes_read = 8,106,240` = 8 专家 × 1,007,616 ✔（`docs/hy-mt3/data/baseline-20261219/ncu-compact-3w/metrics_1lane_cold.stdout.txt`） |
| down IQ3_S（2048×768） | **675,840 B** | 2048 × 3 块 × 110 B | 同上实测 `5,459,712` = 8 × 675,840 ✔ |
| down Q4_K（2048×768） | **884,736 B** | 2048 × 3 块 × 144 B | 同上实测 `7,120,384` = 8 × 884,736 ✔ |

**(b) 每次发射的「pair-iteration」数**：核的循环单位是 `for (start = bounds[e]; start < last; start += 2)`，所以一个专家的解码次数是 `⌈c_e/2⌉`，一次 call 总计 `Siter = Σ_e ⌈c_e/2⌉`。按 96 pairs / 43.6 专家的实测分布估算 `Siter ≈ 52–65`（下界 48 = 96/2）。**我把它作为解释 up 核时间的第一自变量**（见 3.1）。

**(c) 稳态图内每次 call 的实测耗时（由 profile_summary 除出来）**

| 核 | ms / calls | 每次 call |
|---|---|---|
| up IQ2_S | 8,375.749 / 113,505 | **73.8 µs** |
| down IQ3_S（smem LUT） | 2,877.042 / 57,960 | **49.6 µs** |
| down Q4_K | 2,854.761 / 55,545 | **51.4 µs** |

**(d) 每轮（12.74 ms/round = 30,769.869 ms / 2,415）的构成**：up 47 × 73.8 = **3.47 ms**；down 24 × 49.6 + 23 × 51.4 = **2.37 ms**；两核合计 **5.84 ms = 45.8% of round**。

**(e) 12 路分箱（同形状、pairs=96、冷 L2 探针）时间对活跃专家数几乎不敏感**：a20 70.0 µs、a24 68.7、a28 68.6、a32 72.2、a36 71.0、a40 74.1、**a44 74.3**、a48 78.3、a52 86.7、a56 85.7、a60 89.1 µs（`probe_r4_results.csv`，`iq2s_up` + `bin_p96_a*`，`up_r2_t2_base`）。字节从 20.2 MB（a20）到 60.5 MB（a60）涨 3× 而时间只涨 27% → **这一区间里 up 不是字节受限**，是被 `Siter`（20→56、44→52、60→60）与固定开销混住的。生产实测 73.8 µs 落在 a44（74.3 µs）附近，说明生产路由的活跃专家数与 trace 一致（≈44），而不是 19。

### 1.3 两处必须解决的**口径冲突**（本文不能替你裁决，但会给出判据）

| 冲突 | 一侧证据 | 另一侧证据 | 影响 |
|---|---|---|---|
| 12 路下 up 单次发射的 DRAM 首触字节 | trace 推断：44 专家 × 1.008 MB ≈ **44 MB**；生产 73.8 µs ⇒ 596 GB/s ≈ 67% 峰值 | `up-12lane/ncu.ncu-rep` 记录 `dram__bytes_read = 19.22 MB`（第三轮报告 §1.1 引用），`ncu-12lane-steady` 记录 **8.1 MB / dram 21.9%**（grid 96×40，L2 可能跨 replay 驻留） | 决定 up 是「字节项主导」还是「指令项主导」，直接决定 H1/H2 排序 |
| 12 路下两核的 DRAM 占比 | 分核 NCU：1 路冷 L2 up 49.72%、down IQ3_S 47.82%、down Q4_K 61.09%；12 路 a44 探针 up 59.06%、down IQ3_S 62.78%、down Q4_K **75.29%** | 验收方归因汇总「DRAM 10.5–15.3%」 | 若 10–15% 是「全部 kernel 平均」，则它不能用来给这两个核定性；本文按分核数据写作，并把这一条列为探针第 1 项 |

**判据（一次 NCU 采集即可定案）**：对 `compact_expert_kernel<22>` 与 `compact_expert_down_3w_kernel<21>` 在 12 路稳态图上采 `dram__bytes_read.sum`、`launch__grid_size`、`smsp__inst_executed.sum`、`gpu__time_duration.sum`，用 `bytes_read / (active × 1,007,616)` 反推真实活跃专家数，并与路由 trace 的 43.6 对照。若 bytes/专家 ≈ 1.0 ⇒ 字节项主导；若 ≈ 0.4–0.5 ⇒ L2 跨层复用在起作用，指令项主导。

---

## 2. 源码结构（file:line）

### 2.1 发射路径与分派条件

一个 HYV3 层的 MoE 在 12 路 decode 时走**向量路径**（不是矩阵路径，也不是 `moe_decode_*` 路径），每层恰好 1 次 up 发射 + 1 次 down 发射：

- `src/models/hyv3/experts.cpp:229` `const bool matrix = tokens > 16 && p.matrix;` —— 12 token 时 `matrix=false`，走 `else` 分支（`:253-279`）。
- `src/models/hyv3/experts.cpp:230` `pairs = tokens * kTopK`、`active = min(pairs, kExperts)`。12 路 ⇒ **pairs=96、active=96**（`active` 只是 grid.y 的上限，不是真实活跃专家数）。
- `src/models/hyv3/experts.cpp:262` `const int chunk = tokens <= 1 ? 1 : 2;` ⇒ 12 路时 **chunk=2**；单请求 decode 时 chunk=1。
- `src/models/hyv3/experts.cpp:264-270`：`moe_vector_swiglu(...)` → `quantize_vector_activation(middle)` → `moe_vector_product(down, ...)`。device experts 时 `delivery_ == nullptr`，只 `project(routing)` 一次（`:287`）。
- `src/ops/linear/gguf/ggml_bridge.cu:1120`（`moe_vector_swiglu` 内）与 `:1132`（`moe_vector_product` 内）：先试 `detail::compact_expert_product(type, args, max_active, chunk, stream)`，返回 false 才回退通用向量 MoE 内核。
- `src/ops/linear/gguf/ggml_bridge.cu:1074-1100`（`moe_args`）：`args.pairs = columns * column_group`，12 token × 8 = 96；`args.qs/ds` 指向 `quantize_vector_activation` 的输出 `[columns][k]`。
- `src/ops/linear/gguf/ggml_bridge_compact.cuh:184-222`（`compact_expert_product`）的门控：
  - `:186` `p.pairs > 16*8 (=128)`、`active ∈ [1,128]`、`chunk ∈ {1,2}` 否则不接管；12 路 96 ≤ 128 ✔。
  - `:189-191` up 要求 `second != null && k==2048 && rows==768 && column_group==8 && type==IQ2_S`，并校验 `row_bytes`。
  - `:196-202`：`chunk==1 && pairs<=8` 发射 `<IQ2_S,4,1>`（grid `rows/16`）；否则发射 **`<IQ2_S,2,2>`（grid `(96, active)`、128 线程）** —— 12 路走这一支。
  - `:213-220` down 要求 `weighted != null && gate==nullptr && k==768 && rows==2048 && per_token==8 && column_group==1`；`:215-218` IQ3_S 再按 `pairs >= 96` 选 `UseSmemLut=true`（12 路 96 ⇒ **走 SMEM LUT**）；`:219` Q4_K 无开关。
  - `:206-212` down 发射：`dim3(p.rows/32, active)`、**96 线程**、smem 由内核静态声明。
- `src/ops/linear/gguf/ggml_bridge.cu:223-300`（`moe_sort_kernel`，`__launch_bounds__(kSortThreads=1024)`、动态 smem `2·experts·int`，`:905` 发射）产出 `bounds / sorted / active / active_count`。compact 核只读 `p.bounds[e] / bounds[e+1] / p.sorted / p.active[blockIdx.y] / *p.active_count`，**不依赖 tile 列表**；因此 compact 核的算术改动不需要动排序。

### 2.2 up：`compact_expert_kernel<GGML_TYPE_IQ2_S, 2, 2>`（`ggml_bridge_compact.cuh:11-95`）

| 结构 | 值 | 位置 |
|---|---|---|
| 模板参数 | `R=2`（一个 warp 管 2 个 gate 行 + 2 个 up 行）、`T=2`（一次处理 2 个 pair = 2 个 token 列） | `:11`；`static_assert` `:16-17` |
| 线程/块 | `__launch_bounds__(128)`，**4 warp/块** | `:12` |
| 形状常量 | `W=4`、`K=2048`、`N=768`、`RB=(K/256)·82=656 B`（整行权重）、`S=K/32=64`（每行 64 个 32 值 slice）、`H=2`（gate/up 两表） | `:18-20` |
| 早退 | `if (blockIdx.y >= *active_count) return;`；grid.y 固定 = `active` = 96，真实活跃 ≈44 ⇒ 约一半 y-块空转退出 | `:21` |
| 活跃专家 | `expert = p.active[blockIdx.y]` | `:23` |
| 专家→块映射 | **`row = (blockIdx.x*4 + warp_id) * R`**：x 维 96 块覆盖 768 行（每块 8 行），y 维 = 活跃专家；即「(行块, 专家) = 1 CTA」，同行不同专家并行 | `:24` |
| 权重指针 | `first = p.first[expert] + row·RB`（gate）、`second = p.second[expert] + row·RB`（up） | `:25-26` |
| pair 展开 | `for (start = bounds[e]; start < last; start += T)`，`n = min(T, last-start)`；`pair[j] = sorted[start + min(j, n-1)]`（越界时取重复元素地址，但 `if (j>=n) break` 跳过）；up 的激活列 `col[j] = pair[j]/8` ⇒ **`pair/8` 就是 token 下标** | `:27-34` |
| 局部状态 | `sums[R*H][T]` = `float[4][2]`（8 个 FP32 累加器）；`a[T][8]` = 16 个 int（q8_1 两个 int4 = 32 B/列）；`ds[T]` 2 个 `float2`（q8_1 的 d、sum）；`vec::Slice sl`（8 int + 6 float + 8 int，`ggml_bridge_vec.cuh:131-136`） | `:36`、`:44-58`、`:155` |
| s 循环 | `for (it = 0; it < (S+31)/32; it++)` ⇒ **2 次**；`s = lane + 32·it`、`if (s < S)`；**每个 lane 负责 1 个 slice** | `:37-40` |
| 解码 | `for r = 0; r < R*H (=4); r++`：`D::decode(((r%H)?second:first) + r/H·RB + (s/8)·82, s%8, grid, sl)` —— 一次迭代解 **4 个 slice**（gate 行 r、up 行 r、gate 行 r+1、up 行 r+1）；`s/8` 选 256 值块，`s%8` 选块内 32 值 sub-block | `:59-63` |
| 乘加 | `for j < T`：`sums[r][j] += D::dot(sl, a[j], ds[j].x, ds[j].y)` ⇒ 每个 (pair, 4 行)：1 次解码、1 次 dot（dot 内 2×`dot4` = 8 条 dp4a，`ggml_bridge_vec.cuh:837-840`） | `:64-69` |
| 归约 | s 循环结束后 `for o ∈ {16,8,4,2,1}` × `for r < 4`：`sums[r][j] += __shfl_xor_sync(0xffffffff, …, o)` ⇒ **每 pair 20 条 shfl + 20 条 add**（32 lane 五步蝶形，顺序不可换） | `:72-80` |
| 写出 | lane 0：`out_bf16[pair[j]·768 + row + r] = bf16(vec_gate(sums[2r][j], act) · sums[2r+1][j])`（SiLU(gate)·up，`vec_gate` 见 `ggml_bridge_vec_launch.cuh:144-146`），`r=0,1` ⇒ 2 行 | `:81-86` |
| 共享内存 | **0 B**（实测 `shared_mem_per_block_static=0`、SASS 0 `LDS/STS`） | — |
| 寄存器 | **64/线程**，`occupancy_limit_registers = 8` 块 ⇒ **32 warp/SM = 50% 占用率上限** | `ncu-12lane-steady/12lane_compact_expert.raw.txt` |

每 call 的解码量（源码可算）：`Siter × 96 块 × 32 warp-pass`（每块每次 pair-iteration：4 warp × 2 次 s × 4 个 r）。a20 探针的 `Siter = 56`（20 专家、16 个 5-pair + 4 个 4-pair）⇒ 172K warp-pass，实测 `inst_executed = 27,494,400` ⇒ **≈160 条指令/warp-pass**（含每 pass 的 2-pair dot）；生产 `Siter≈65` 时同比例。

### 2.3 down：`compact_expert_down_3w_kernel<type, UseSmemLut>`（`ggml_bridge_compact.cuh:97-182`）

| 结构 | 值 | 位置 |
|---|---|---|
| 模板参数 | `type ∈ {IQ3_S, Q4_K}`、`UseSmemLut`（生产 12 路 IQ3_S = **true**，因 `pairs=96 ≥ 96`）；`T=2`、`G=8`、`Rows=4·G=32` 是 constexpr | `:103,107-109` |
| 线程/块 | `__launch_bounds__(96)`，**3 warp**；`r_loc = tid/24 ∈ 0..3`、`s = tid%24` ⇒ **96 线程零空转**（24 slice × 4 行/组） | `:104,120` |
| 形状常量 | `K=768`、`N=2048`、`RB = 3·kBlockBytes`（IQ3_S 330 B / Q4_K 432 B）、`S=24` | `:110` |
| SMEM LUT | `__shared__ unsigned s_grid[512]`（**2 KiB** iq3s_grid 原样 staging）、96 线程拷入、**一次 `__syncthreads()`**，之后 `grid = s_grid` | `:114-119` |
| 专家→块映射 | y 维 = 活跃专家（grid.y=96，真实 ≈44）；**x 维 64 块 × 32 行 = 2048 行**，`row_base = blockIdx.x·32`；`first = p.first[expert] + (row_base + r_loc)·RB`（每线程只碰它那 4 行） | `:111,121-123` |
| 局部状态 | `s_red[T][Rows][S]` = `float[2][32][24]` = **6,144 B**（+2,048 B LUT = 8 KiB）；`pair0/pair1` 标量化（`:101` 注释：避免 `pair[2]` 溢出到 local）；`a[T][8]`、`ds[T]` 同 up | `:124,127-150` |
| pair 展开 | 同 up（`start += T`、`n = min(T, last-start)`）；down 的激活列 = `pair`（`per_token==8` 时 `pair` 即 middle 的列号） | `:125-138` |
| 解码/乘加 | **`for g = 0; g < G (=8)`**：`D::decode(first + (g·4)·RB + (s/8)·kBlockBytes, s%8, grid, sl)`，然后 `s_red[j][g·4 + r_loc][s] = D::dot(sl, a[j], ds[j])` ⇒ **每线程每 pair-iteration 解 8 个 slice + 8 次 smem 写** | `:152-161` |
| 屏障 1 | `__syncthreads()`（等 96 线程写完 32 行 × 24 slice 的部分和） | `:162` |
| 归约 | `for idx = tid; idx < Rows·n (=64 或 32); idx += 96` ⇒ **只有 64（n=2）或 32（n=1）个线程干活**；读 `s_red[j][r][i]`（**行 stride = 24 float**），先 `v[i] = (s[i]+s[i+16]) + s[i+8]`（i<8，等价把 lane 24..31 视为 0 的蝶形第一步），再 4/2/1 合并；最后 `atomicAdd(weighted + pj/8·2048 + row_base + r, fixed_product(v[0], weights[pj]))` | `:163-179` |
| 屏障 2 | `__syncthreads()`（下一个 pair-iteration 要覆盖 `s_red`） | `:180` |
| 寄存器/smem | **56/线程**；`occupancy_limit_registers = 12`、`shared_mem = 14`（6,144 B）/ `11`（8,192 B）⇒ **12 块 × 3 warp = 36 warp = 56% 占用率上限** | `ncu_p0_summary.txt`（`dn_g8_t2_*`） |

**结构上的关键不对称（第 3 节归因的支点）**：down 每 pair-iteration 有 **2 个 `__syncthreads()`**，up **一个都没有**；down 在屏障前必须把 `G=8` 的解码与 dot 全部发完，块内没有第二段可交叠的工作。

### 2.4 定点累加（2^-32）与后续 kernel 的衔接

- **唯一写入点**：down 的 `atomicAdd(unsigned long long*)`（`ggml_bridge_compact.cuh:176-178`），值为 `fixed_product(v[0], p.weights[pj])`。
- `fixed_product`（`src/ops/common/fixed_point.cuh:19-58`）：`value·weight·2^32` 按 round-to-nearest-ties-even 变 int64、饱和到 ±`kFixedClamp=4e18`；纯整数实现，逐位等价于文件头注释里的 `__double2ll_rn(fmin(fmax(double(value)*double(weight)*2^32, -4e18), 4e18))`。**整数和与顺序无关** ⇒ `atomicAdd` 到达顺序不影响结果；任何「换线程分配/拆归约」的改动只要保持每个 `(pair,row)` 内部那 24 个 slice 的加法顺序，就仍然逐位相同。
- `p.weighted` 布局 = `[token][2048]`（`pj/8` = token、`row_base + r` = hidden），由 `src/models/hyv3/experts.cpp:256-257` 先 `cudaMemsetAsync` 清零。
- 回读：`src/models/hyv3/moe_ops.cu:146` `routed = float((long long)fixed[i]) * 0x1p-32F`，再 `residual = bf16(residual + (routed + shared[i]))`（`:143-148`）。
- 与 `weighted_rows` 的分工：`weighted_rows_kernel`（`ggml_bridge.cu:983-998`）只服务**矩阵路径**（`tokens > 16`），把每 token 的 8 个 pair 的 FP32 middle 逐一 `fixed_product` 后求和；向量路径里每个 `(pair,row)` 的定点项由 compact down 核直接 `atomicAdd` 到同一个 `fixed`，两条路径共用同一套 2^-32 语义。up 的 BF16 中间值同样要求逐位：`__float2bfloat16(vec_gate(gate)·up)`（`ggml_bridge_compact.cuh:85-86`）与通用内核 `ggml_bridge_vec.cuh:1538` 同式。
- 验收口径：`tests/ops/linear/test_gguf_moe_compact.cu`（文件头注释）要求 compact 核与通用向量核、以及 `gguf_expert_cpu` 标量 oracle **逐字节相同**，并覆盖 partial T-visit、专家乱序两种边界。任何动解码/归约的探针都必须跑它。

### 2.5 改动与「重编范围」的耦合（很贵，先看清楚）

| 改动落在 | 触发重编 | 代价 |
|---|---|---|
| `ggml_bridge_compact.cuh` 任何一行（内核/模板/门控/发射） | **`ggml_bridge.cu` 这一个 TU**（唯一 include 它的编译单元，`ggml_bridge.cu:5`；源列表 `sources.cmake:9`） | 已实测约 **26 分钟**（`HY-MT3-第五轮优化2026-12-20handoff.md:73`）；该 TU 在 Windows 上已因 compact 内核把 section 数推过默认上限而必须 `-Xcompiler=/bigobj`（`sources.cmake:67-71`），说明已接近工具链极限 |
| 新增模板实例（如 `<IQ2_S,4,2>`）或新的 `run_down` 分支 | 同上，且**增大**该 TU | 同上 |
| 只改 `ggml_bridge_vec.cuh`（解码器本体，如 `negate_bytes`/索引写法） | `ggml_bridge.cu` **加上所有 `ggml_vec_*.cu` / `ggml_mmq_*.cu`**（同头多 TU，`sources.cmake:9-52`） | 明显更贵，且改到全部家族/全部格式的解码 |
| 只改 `ggml_bridge.cu` 的排序/分派 | 该 TU | 26 分钟 |
| **不改产品源码**：把内核复制进独立探针（先例 `docs/hy-mt3/data/probe-20261219-r4/probe_r4_compact_e128.cu`，自带 decoder/LUT 副本，链 `probe_grids_lut.cuh` + `fixed_point.cuh`） | 0 | 分钟级，且能与产品二进制交错 A/B |

**结论：本轮两次探针都先走「独立探针」路线（零产品重编）；只有胜出的那一臂才落 `ggml_bridge_compact.cuh` 并付一次 26 分钟重编。**

---

## 3. 这两个核到底在等什么（逐项可检验）

先把仓库里可直接引用的分核计数摆出来（全部是 12 路 / a44 或 1 路形状的实测，非估算）：

| 计数 | up IQ2_S（a44 探针） | down IQ3_S smem（a44 探针） | down Q4_K（a44 探针） | 出处 |
|---|---|---|---|---|
| `gpu__time_duration` | 84.70 µs | 52.54 µs | 57.70 µs | `probe-20261219-r4/ncu_p0_summary.txt` |
| `sm__throughput` | 56.09% | 48.02% | **21.08%** | 同上 |
| `l1tex__throughput` | 75.09%（a20，`probe-20261219-r3/ncu_summary.txt`） | 61.77%（a20） | — | 同上 |
| `dram__throughput` | 59.06% | 62.78% | **75.29%** | 同上 |
| `lts__throughput` | 26.95% | 29.76% | — | 同上 |
| `smsp__inst_executed.sum` | 27,494,400（a20） | 12,502,272（a20） | 963,072（1 路 8 pairs）→ 约 1,100 万@96 pairs | `probe-20261219-r3/ncu_summary.txt`、`baseline-20261219/ncu-compact-3w/metrics_1lane_cold.stdout.txt` |
| `warps_active` | 62.97% | 64.91% | 69.45% | `probe-20261219-r4` |
| `regs / occ_limit` | 64 / 8 块 | 56 / 12 块（smem 14） | 56 / 12 块 | 同上 |
| 主要 stall（per issued inst） | `long_scoreboard 5.12`、`wait 1.99`、`not_selected 1.29`、`mio 0.72`、`short_sb 0.51`（12 路稳态 40 专家） | `long_scoreboard 19.9`（a20）/`21.9`（Q4_K 1 路）/`45.7`（IQ3_S 1 路）、`short_sb 0.2`、`mio 0.03` | 同 IQ3_S | `ncu-12lane-steady/12lane_compact_expert.raw.txt`、`ncu-compact-3w/*`、第三轮报告 §1.1 |

> **口径声明**：上表 `dram__throughput` 是分核值（59–75%），**与验收方汇总的「DRAM 10.5–15.3%」不一致**（见 1.3）。下面的归因按分核值写；凡结论依赖该口径的地方，都已单独标为「待定」。

### 3.1 项 A：解码指令量（**源码可证；因果性待定**）

- **源码可证**：每个专家的解码次数 = `⌈c_e/2⌉`（`ggml_bridge_compact.cuh:27`、`:125`），一次 call 为 `Siter = Σ_e ⌈c_e/2⌉`。按 96 pairs / 43.6 专家、实测分布（1/2/3/4/5+ = 53.1/20.7/9.9/5.6/10.7%）算得 `Siter ≈ 52–65`，而下界（完美配对）是 48 ⇒ **解码量天然多 1.1–1.35 倍**。按每次 slice 解码 ~160 条指令，这就是 2.7–3.4 × 10⁷ 条/ call（a20 实测 27,494,400，与 Siter=56 完全对得上）。
- **实测（25 个 p96 分箱，冷 L2 探针）**：a20/24/28/32/36/40/44/48/52/56/60 依次 70.0/68.7/68.6/72.2/71.0/74.1/**74.3**/78.3/86.7/85.7/89.1 µs（`probe_r4_results.csv`）。**但分箱同时改变 Σceil 与字节**，所以两种模型都能拟合：
  - `T = α·Siter + β·MB`：α ≈ 1.12 µs/pair-iteration、β ≈ 0.365 µs/MB（a20/a44/a60 回代 ≤0.1 µs）；
  - `T = γ·MB + δ`：γ ≈ 0.47 µs/MB、δ ≈ 60.4 µs（a20/a60 回代 ≤0.1 µs，a44 偏 +7 µs）。
  ⇒ **该探针不能区分「解码项」与「字节项」**；不能因为它拟合得好就断言解码主导。
- **能定因果的两个独立证据**：（i）B2b 的「无表」臂把「gather + 索引 + 符号」全部删掉 ⇒ **−27%**，证明解码里确实有一块 ~1/4 的时间（但不可达）；（ii）T=3/T=4 臂在固定 pairs/固定 active 下把 `Siter` 减半，时间只 −3%（a24：68.7 → 66.5 µs）或不降（a28：68.6 → 68.6 µs），同时 `regs 64→96`、`occupancy 62.97%→39.47%` ⇒ **「减 Siter」本身没有可见收益，而且它伴随的占用率下降在生产路由上变成 +5.2~+18.6% 的退化**。因此 T=4 只能用来判停「减 Siter」这条路，**不能**用来证明 Siter 是主项。
- **一致性检查（推断）**：一个 pair-iteration 的理想发射量 = `96 块 × 32 pass × 160 条 ÷ 700 G-issue/s（70 SM × 4 sched × 2.5 GHz）≈ 0.70 µs`；若它在生产上真是 1.12 µs，则该核只跑到 62% 发射效率（与 `sm__throughput 56%` 同量级）。这一条只能当参考，不能当结论。
- **结论口径**：解码项与字节项的权重是 **待定**（第 1.3 / 8 节）；两者在现有分箱数据里共变，必须用分核计数（`inst_executed` 与 `dram__bytes_read`）拆开。

### 3.2 项 B：每次发射的专家首触字节（**实测 + 待定**）

- **源码可证**且已被 1 路冷 L2 实测逐位验证：up 1,007,616 B/专家、down IQ3_S 675,840 B、Q4_K 884,736 B（1.2 节 (a)）。
- 12 路下活跃专家 ≈43.6（trace）⇒ 一次 up call 的物理下限 = **44.3 MB**；73.8 µs ⇒ **≈596 GB/s ≈ 67% 峰值**。down IQ3_S：29.7 MB/49.6 µs = 599 GB/s（67%）；down Q4_K：38.9 MB/51.4 µs = **757 GB/s（84%，已接近 roofline）**。
- **这是 Q4_K 与 IQ3_S 几乎同速的唯一合理解释**：Q4_K 每 slice 只有约 45 条指令（无表、8 次 `(v>>shift)&0x0F0F0F0F`）而 IQ3_S 约 100 条，但 Q4_K 每次 call 多读 31% 字节（884,736 vs 675,840 B/专家）⇒ 时间按字节走，不按指令走。**实测（两个分核 NCU 行）**，不是推断。
- 「Q4_K 84% vs IQ3_S 63% vs IQ2_S up 59%」与「每字节指令条数 2.5 vs 6.2 vs 8.3」完全单调 ⇒ 多出来的指令正在**推迟下一条权重请求的发出**，而不是在抢算力（`sm__throughput` 分别 21% / 48% / 56%）。这一条是**推断**，但有三个核的同形状对照支撑，强度高于普通推断。

### 3.3 项 C：LUT gather 的 L1/sector 通量（**实测上界，已封**）

- IQ2_S 一个 32 值 slice 要 4 次 **8 B 随机 gather**（`ggml_bridge_vec.cuh:829-834`，10 bit 索引 → 1,024 项 = 8 KiB 表）；IQ3_S 要 **8 次 4 B**（`:880-883`，512 项 = 2 KiB）。一个 warp 32 lane 各取一个 ⇒ 每条 gather 指令触及约 28–32 个 32 B sector，而 L1 是 4 sector/cycle ⇒ **单条 gather ≈8 cycle**（B2b 报告 §2 实测口径）。
- **实测封顶**：把表换成常量（非法实现）IQ2_S −27%、IQ3_S −20%；把表搬 SMEM：IQ2_S **+12%**、IQ3_S −0.2%。⇒ 「查表成本」在该格式下是硬底，任何「换存储层/合并 gather/缩小表」的提法都已被否证。
- **剩余可动的一点**：那 27% 里还包含 **8 次的符号应用**（`negate_bytes`，`ggml_bridge_vec.cuh:150-157`，每次约 6 条整数运算 ⇒ **每 slice 48–56 条**）与索引构造（约 20–40 条）。B2b 的上界实验把「gather + 索引 + 符号」一起删掉了，**所以「只删符号」的成本占比从未被单独测过** —— 这正是 H2 的切入点（第 6 节），且它**不碰表、不碰 T、不碰分桶**。

### 3.4 项 D：每 pair 的固定开销（barrier + smem 往返 + 归约）（**实测，非杠杆**）

- **实测 bank 冲突**：12 路 a20 探针 `bank_conflicts_pipe_lsu_mem_shared_op_ld = 147,939` / `shared_ld = 36,864`（4.01 条冲突/指令，来自 `s_red[2][32][24]` 的 stride-24 读）；1 路冷 L2 `12,288 / 12,288`（1.0 条/指令）。折算时间：148K 额外 wavefront / 70 SM ≈ 2.1K cycle ≈ **0.85 µs**，占该核 49.6 µs 的 **≤1.7%**。**⇒ s_red 转置/padding 不可能带来可观收益**，与第三轮「不追」的结论一致（且第三轮只用 stall 计数、本文补上时间折算）。
- **实测 stall 结构**：down 的 `long_scoreboard` 19.9–45.7 / issued inst，而 `short_scoreboard` 0.2–0.4、`mio_throttle` 0.03–0.05 ⇒ **等的是全局/DRAM 返回，不是 smem 往返**。
- **但 barrier 本身仍未量化**：`smsp__average_warps_issue_stalled_barrier` 在已有采集里要么未采（r4 摘要 `n/a`），要么只采了 up（=0，符合源码）。down 每 pair-iteration 2 个 `__syncthreads()`（`ggml_bridge_compact.cuh:162,180`）会把 3 个 warp 同时钉住 ⇒ 迭代边界上必然出现「无人在飞」的空窗。**这一点是推断，必须由 H1 的探针补测。**

### 3.5 项 E：活跃 lane / 空 CTA / 波次尾部（**实测近似排除**）

- **活跃 lane**：up 的 lane 全部对应 `s`（S=64，两轮各 32 lane），只有 s<64 的保护（`:40`），**无空转**；down 的 `96 = 4 行 × 24 slice` 也是零空转（`:120`）。⇒「活跃 lane 利用率」不是杠杆（源码可证）。
- **空 CTA**：grid.y 固定 = `active` = 96，而真实活跃 ≈44 ⇒ 52/96 的 y-块立即 return（`:21`/`:111`）。但生产 up call 73.8 µs ≈ 探针 a44（74.3 µs，grid.y=44）⇒ **空 CTA 的代价 <1%**（实测对比，不是推断）。
- **波次尾部**：up 每次 call 9,216 CTA /（8 块/SM × 70 SM）≈ 16.4 个块轮次；down 6,144 /（12 × 70）≈ 7.3 轮次 ⇒ 尾波占比 ≤7%，且与 3.4 的「≤2%」同量级，**不是主项**（推断）。
- **反向证据**：T=4 臂把每 CTA 的解码量减半（`Siter` −50%），时间只 −3%（a24：68.7 → 66.5 µs），同时 `occupancy 62.97% → 39.47%`。⇒ 它**不能**用来判定 Siter 的因果性（占用率与解码量同时变），只能用来说明「用解码量换占用率」净亏（a44 上 +13.7%）。

### 3.6 判定表（结论分类）

| # | 待检验的说法 | 结论 | 类别 | 是否杠杆 |
|---|---|---|---|---|
| 1 | up 的时间随 active 增长，且「α·Siter」与「γ·MB」两模型都能拟合 | 两者在分箱上共变，**不能判定因果** | **实测（拟合）+ 推断分界** | 需分核计数拆开 |
| 2 | down 的字节项是主项（Q4_K 84% DRAM、SM 21%） | 成立 | **实测**（分核 NCU） | 是（受格式限制） |
| 3 | 12 路 up 的真实首触字节是 19 MB 还是 44 MB | **未定** | **待定**（1.3） | 决定 1 与 2 的排序 |
| 4 | LUT gather + 索引 + 符号合计 ≤27%（IQ2_S） | 成立且不可达 SMEM 形态 | **实测** | 否（H2 只能吃其中一部分） |
| 5 | `s_red` 冲突是时间项 | 否（≤1.7%） | **实测**（bank 计数 + 折算） | 否 |
| 6 | 空 CTA / 尾部 / 活跃 lane 是时间项 | 否（≤1% / ≤7% / 0） | **实测 + 源码可证** | 否 |
| 7 | down 每 pair-iteration 两个 barrier 造成全局空窗 | 未量化，方向合理 | **推断** | H1 的探针会量化 |
| 8 | 每字节指令条数越高，DRAM 利用率越低（2.5/6.2/8.3 ↔ 84/63/59%） | 三核单调关系 | **推断**（强，但混淆了块宽 82/110/144 B） | 是（H1/H2 的共同基础） |
| 9 | 若把 α 当解码项：生产 up 的 73.8 µs 与 `α·Siter≈72.8 µs`（Siter≈65）几乎相等 ⇒ 暴露的访存时间只剩 ~1 µs；若 Siter 实为 ~52 则解码项只有 58 µs、暴露 16 µs | 由 1+3 推得，**取决于 1.3 的待定口径** | **推断（待口径核对称定）** | H1 的主目标因此在 down（52.5 vs 33.2 → 暴露 19 µs） |

### 3.7 一句话总结「在等什么」

- **up**：要么在等「**每个 32 值 slice 的那 ~160 条指令（含 2-pair dot）把下一条权重请求往后推**」，要么在等首触字节（59–75% DRAM 不够高）——两者在现有分箱数据里共变，**必须用计数拆开**（第 8 节）。
- **down**：主要在等「**首次触碰那 29.7 MB 权重**」——字节项（29.7 MB @896 GB/s ≈ 33.2 µs）已经接近实测 52.5 µs 的 2/3，剩下的 19 µs 是「三次 warp 一起被两个 barrier 钉住 + smem 往返」的暴露时间。Q4_K 因为没有 LUT/符号开销，已经把 DRAM 推到 84%，证明**同一个骨架在 IQ3_S 上还有 ~34% 空间（Q4_K 自己只剩 ~15%）**。

---

## 4. 已判停 / 不得换名重开的清单（含为什么不像）

| # | 路线 | 已测结论 | 为什么它不能以别的名字重开 |
|---|---|---|---|
| R1 | 全局 `T=3` / `T=4` | 真实路由 +5.2~+18.6%；a20 才 −10.7%（`probe_r4_results.csv`） | 机理已被量化：`regs 64→80/96`、`occupancy 62.97%→39.47%`、DRAM 59.06%→51.59%。**「>-50% 解码量」换「-37% 并发」**，净亏。任何以「减少迭代次数」为目的的改动都是它的变体 |
| R2 | 热/冷分桶 D3（含零开销 host 预分桶、count=3 归属、双核/单核分支） | up +1.51~+12.92%，down +0.88~+24.01%，per-bin 全退化（`HY-MT3-第五轮优化2026-12-20handoff.md:70-78,97`） | 分桶无法减少 `⌈c/2⌉`（同一专家的 pair 必须同一次迭代内），只能改「谁和谁同一批」；而把一次发射切小会降低每次发射的 CTA 数 ⇒ 并发下降 + 尾部变差（3.1/3.5）。且所有正收益臂都搭在 T=4 上 |
| R3 | LUT 换存储层（IQ2_S→SMEM） | +12%（且 4 KB/2 KB 压缩形态也全部退化） | 成本是「每 lane 随机 gather 的 sector/指令槽」，不是「表在哪个层」（B2b §2）。换存储层不减少指令数 |
| R4 | IQ3_S SMEM LUT | −0.2%（中性） | 同上；生产已选用（smemlut 形态），不要再改回去当作「优化」 |
| R5 | `s_red` 转置 / padding | `bank_ld 148K`，但折算 ≤1.7% 时间，且 `long_sb ≫ short_sb` | 量级不够（本文 3.4 新增的时间折算，比第三轮只有 stall 计数更硬） |
| R6 | 「pair 数少的专家走另一条更窄的路径，但同一次发射内分支」 | 未单独实测，但可先证伪：`⌈c/2⌉` 不变 ⇒ 解码量不变；只改变行/线程分配；且在热循环里加分支（divergence + 可能永不得 unroll） | 它唯一的收益场景已经被 R1/R2 实测否掉（低 count 分箱单独跑也不快） |
| R7 | 「避开每个活跃专家重复读同一段激活」 | **源码可证的位置不存在**：一个 token 的 Top-8 是 8 个不同专家 ⇒ 同一专家的 pair 列表里每个 pair 必来自不同 token（`experts.cpp:230`、`pair/8` 为 token）；且激活总量仅 12 × 2 KB = 24 KB（L1 驻留） | 无重复可去；剩下的只是 q8_1 的两次 int4 载入（`ggml_bridge_compact.cuh:48-57`），已在寄存器复用 |
| R8 | 把 `3w` 的 smem staging 换成寄存器 / `stmatrix` | `stmatrix` 是 fp16 矩阵 store（MMA 路径），不适用于 fp32 部分和布局；寄存器路线就是编译器现在做的（每行 24 float = 6 × `LDS.128`），且成本 ≤1.7% | 机制错配 + 量级不够 |
| R9 | grid.y 改成真实 `active_count`（去掉空 CTA） | 生产 73.8 µs ≈ 探针 a44（74.3 µs，grid.y=44）⇒ 空 CTA <1% | 已实测近似排除（3.5） |
| R10 | 给两核加 PDL `launch_dependents`（让下一个 kernel 顶上来填尾波） | 代码注释已实测：streaming 权重核里这条指令即使不执行也会让专家内核**慢约 15%**（`src/core/pdl_arch.cuh:35-40`） | 已实测负收益 |

> 任何与 R1–R10 **同构**的新提案（例如把 T=4 叫「动态 batch」、把分桶叫「专家分组发射」），默认沿用上表结论，不接受重开，除非能给出**与上表不同的机制**并附否证条件。

---

## 5. 假设 H1：两段时间项几乎没有重叠（down 的屏障骨架 + 两核的请求并发）

### 5.1 机制陈述

**现在为什么慢**：两核的时间更接近「解码项 + 字节项之和」而不是「两者取最大」，但**两个核的剩余量差很多**：

- **up 的余量取决于口径（重要）**：若把探针拟合的 `α = 1.12 µs/pair-iteration` 当解码项，生产路由 `Siter ≈ 65` ⇒ 解码项 `1.12 × 65 ≈ 72.8 µs`，与实测 73.8 µs 几乎相等，H1 在 up 上只能拿到 ≤8%；若生产真实 `Siter ≈ 52`（即 1-pair 专家占多数），解码项只有 ~58 µs，则 up 还有 ~16 µs（~22%）可拿。这一个分支**完全取决于第 1.3 / 8 节的字节口径核对**，本文不预设。
- **down 的余量很大**：字节项 33.2 µs（实测 29.7 MB、DRAM 62.78%），实测 52.5 µs，指令项即使按 62% 发射效率也只有 ~29 µs ⇒ **约 19 µs（36%！）的暴露时间**落在「每 pair-iteration 两个 barrier 把 3 个 warp 同时钉住 + 首触延迟」上。
- **Q4_K 是同一个骨架的「对照组」**：字节更多（38.9 MB）但解码很便宜，DRAM 已达 75.29%、SM 仅 21.08%、时间 57.7 µs（字节项 43.4 µs）⇒ 暴露仅 14 µs。**同一个骨架、更少的指令 ⇒ 更高的 DRAM 利用率**，这是 H1 的“机制证词”。
- 占用率被寄存器钉死：up `64 regs → 8 块 = 32 warp = 50%`（`:12` 只有 `__launch_bounds__(128)`，没有最小块数），down `56 regs → 12 块 = 36 warp = 56%`。按 Little 定律粗算：32 warp × 约 1.5 条在飞的 4-sector 载入 ≈ 6 KB/SM ⇒ `6 KB ÷ 700 ns × 70 SM ≈ 600 GB/s`，与实测 up 596 GB/s 同量级 ⇒ **想要靠 850 GB/s 就必须把在飞字节翻倍**（down 的 3 warp/块 + 屏障边界更差）。

**为什么改法会快**：不动算术、不动 T、不动发射次数，只动「请求发出的节奏」与「同时可用的 warp 数」，把 down 的 19 µs 暴露时间吃回去，并给 up 留出 ≤8% 的余量。

> 自洽性声明：本节把**主目标放在 down**，因为 up 在 decode-heavy 场景下已经接近 max。若 §1.3 的口径核对发现 up 的 `Siter` 真实只有 ~52（即活专家对 1-pair 占比更高），则 up 的余量会回到 ~20%，那时 A1/A2 在 up 上才有意义；两个分支的否证条件互不干扰。

### 5.2 为什么不会重蹈 T=4 / D3

| 维度 | T=4 / D3 | H1 |
|---|---|---|
| `Siter`（解码量） | **减半** | **不变** |
| 寄存器 | 64 → 96（+50%） | 64 → ≤42（**−35%**）或不变 |
| 占用率 | 62.97% → 39.47%（**降**） | 50% → 75%（**升**）或不变 |
| 发射次数 | D3 切多份 | **仍 1 次/层** |
| 逐位一致性 | 靠 T 内顺序不变 | **算术完全不动，天然逐位相同** |

即：T=4 用「解码量」换「并发」，H1 是把「并发」当自变量。二者方向相反，**不是同一个实验换名**。

### 5.3 最小探针

**只改**：`src/ops/linear/gguf/ggml_bridge_compact.cuh`（两处 `__launch_bounds__` 加最小块数；以及 up 的 `it` 循环 / down 的 `g` 循环做 2 深度预取）；**探针阶段建议先不改源码**，而是在 `docs/hy-mt3/data/probe-20261219-r4/probe_r4_compact_e128.cu` 的副本上加两个新变体（零产品重编）。

三个臂（每臂都跑 a20 + a44 + 一个真实层分箱 `L44_p96_a42`，路由用 `trace_replay100.bin` 的真实 count 分布）：

| 臂 | 改法 | 目标证据 |
|---|---|---|
| A0 | 现行 `<2,2>` / `<IQ3_S,true>` | 基线（已实测：74.3 / 52.5 µs） |
| A1 | `__launch_bounds__(128, 12)`（up）/ `(96, 16)`（down），**要求 `local==0` 且 regs ≤42** | up 8→12 块（32→48 warp）、down 12→16 块（36→48 warp） |
| A2 | A1 之上再做 2 深度预取（下一轮迭代的 4 个（up）/ 8 个（down）权重载入在当前 dot 链前发出） | 每 warp 在飞字节 ×2，不依赖 occupancy |

**指标**（一次 ncu 就够，分核）：`gpu__time_duration`、`dram__throughput`、`dram__bytes_read`、`l1tex__throughput`、`sm__throughput`、`smsp__inst_executed`、`smsp__average_warps_issue_stalled_{long_scoreboard,barrier,not_selected,wait}`、`launch__registers_per_thread`、`smsp__sass_inst_executed_op_local_ld/st`（必须为 0）、`sm__warps_active`。

**否证条件（任一成立即关闭 H1）**：

1. A1 把 warp 占用率从 50% 提到 ≥70%、`inst_executed` 不变、但 `dram__throughput` 上升 <5 个百分点且时间改善 <3% ⇒ 「并发不足」不是限制；
2. A2 把在飞字节翻倍后时间改善 <5% ⇒ 内存延迟已被隐藏，问题不在 MLP；
3. 降寄存器导致 `local_ld/st > 0` 且时间变差 ⇒ 回到 T=4 的老陷阱；
4. 只在 a20（解码项主导）改善、a44 **不改善** ⇒ 拿到的是指令侧收益，不是内存侧，H1 应退回到唯一候选「H2」。

**工程量 / 重编**：探针 0.5–1 天（零产品重编）；若胜出，落码只动 `ggml_bridge_compact.cuh` 的 5–15 行 ⇒ **一次 `ggml_bridge.cu` 重编（约 26 分钟）**；不动 `ggml_bridge.cu` 本身、不动排序、不动解码器头（`ggml_bridge_vec.cuh`），所以其他家族与格式**不受影响**。

**预期收益上限**（见 §7）：down IQ3_S 24 × (49.6→≈40) ≈ **−0.23 ms/round**；down Q4_K 23 × (51.4→≈48) ≈ **−0.08 ms/round**；up 只算 **−0.05 ~ −0.15 ms/round**（仅当口径核对称 `Siter≈52` 时才会到 −0.7）；合计 **−0.36 ~ −0.46 ms/round ≈ wall −0.9 ~ −1.1 s**。

---

## 6. 假设 H2：IQ2_S 的符号应用把「每字节指令数」钉死

### 6.1 机制陈述

**现在为什么慢**：`Decoder<IQ2_S>::decode`（`ggml_bridge_vec.cuh:815-843`）每次 32 值 slice 要：4 次 8 B gather（已封，§3.3）+ 8 次 `negate_bytes`（`:829-834`，每次约 6 条整数运算）+ 8 次索引移位/掩码（`:831` 的 `((qs >> 8l) & 0xFF) | ((qh << (8-2l)) & 0x300)`）+ 8 条 dp4a（`:837-840`）。单次 slice 解码约 **95–110 条**，其中 **48–56 条是「符号应用 + 掩码」而不是乘法**；加上 T=2 的 dot 后实测每 warp-pass 约 160 条（§2.2）。按 §3.2 的单调关系（每字节指令数越高、DRAM 利用率越低），这 60% 的指令正是把权重请求拖慢的东西。

**为什么改法会快**：把逐字节取反换成 **SIMD 比较 + 减法** 形态（同仓 `third_party/ggml-quants/src/ggml-cuda/vecdotq.cuh:1147-1151` 的写法：`__vcmpne4` 造 0x00/0xFF 字节掩码，再 `__vsub4(g ^ mask, mask)`）：每 4 个值 2 条指令（而 `negate_bytes` 每 8 个值 6 条）。同样的符号、同样的 int8 值、同样的 dp4a、同样的 FP 顺序 ⇒ **逐位相同是构造出来的，不是测出来的**。

### 6.2 为什么不会重蹈 T=4 / D3 / B2b

| 维度 | T=4 | D3 | B2b（SMEM LUT） | **H2** |
|---|---|---|---|---|
| 解码迭代次数 | 减半 | 不变 | 不变 | **不变** |
| 是否动表/表的位置 | 不动 | 不动 | **动**（L1→SMEM，+12%） | **不动** |
| 寄存器 | +32 | +16~32 | 不变 | **−2~4** |
| 目标项 | 解码量 | 分组 | 延迟/局部性 | **指令项本身** |
| 已测上界 | 已判停 | 已判停 | −27% 不可达 | **≤ B2b 的 27%**（因为 B2b 的上界包含它） |

注意两条不利事实，必须写进验收口径：（a）H2 的收益 **不可能超过 27%**（IQ2_S）/20%（IQ3_S），这是实测上界；（b）B2b 的 SMEM 失败**不能**用来否证 H2，因为 SMEM 失败在 bank 冲突（sector 层），而 H2 在指令层。

### 6.3 最小探针

**只改一处**：`src/ops/linear/gguf/ggml_bridge_compact.cuh` 里引入一个**本 TU 局部**的 IQ2_S 解码器特化（`struct CompactIq2 : vec::Decoder<GGML_TYPE_IQ2_S>`，只覆盖 `decode`），其余代码不动 ⇒ 改的只有 compact 路径，不波及 `ggml_vec_*.cu`/`mmq_*.cu` 与其他家族。探针阶段同样先在独立 `.cu` 副本里试。

**形状/T 分布**：`bin_p96_a44`（主）+ `bin_p96_a20`（对照：此处解码项主导，收益应**更大**）+ `L44_p96_a42`；路由用 `trace_replay100.bin` 的真实 count 分布（1/2/3/4/5+ = 53.1/20.7/9.9/5.6/10.7%）。

**指标**：`smsp__inst_executed.sum`（预期 −25~30%）、`gpu__time_duration`、`dram__throughput`（预期 +5~15 点）、`l1tex__throughput`、`mio_throttle`、`regs`、`local`，以及 `bank_ld`（必须仍为 0，因为它不动 smem）。逐位：必须跑 `tests/ops/linear/test_gguf_moe_compact.cu`（对通用核 + `gguf_expert_cpu` 均为 0 diffs）。

**否证条件（任一成立即关闭 H2）**：

1. `inst_executed` 降 ≥25% 而时间改善 <3% ⇒ 指令项不是限制，H1 才是；
2. 时间改善落在 ±3% 内但 `dram__throughput` 也不变 ⇒ 两者都没被推动，机制无效；
3. 任何逐位差异（0 diffs 不成立）⇒ 直接回退，不改；
4. 只有 a20 改善、a44 不改善 ⇒ 收益仅存在于「12 路不真实的低活跃」区间，不能作为生产收益（这是 B2b 的教训）。

**工程量 / 重编**：探针 1 天（含逐位校验）；落码只动 `ggml_bridge_compact.cuh` ⇒ **一次 `ggml_bridge.cu` 重编（约 26 分钟）**；若为了代码复用而改去 `ggml_bridge_vec.cuh`，则重编 **全部 `ggml_vec_*.cu` / `ggml_mmq_*.cu` 与其他家族**，**不建议**。

**预期收益**：≤ B2b 的 27% 上界，现实 **8–15%**：up 47 × 73.8 × 12% ≈ **−0.42 ms/round**（若 H1 已把 up 拉到 max，则 H2 的收益就是 max 项本身的下降，**两者不可相加**；这也是为何 H2 是本方向上**唯一能低于内存低限的算子**）。

---

## 7. 上限账本（收益不可相加；profile 份额不是可回收量）

### 7.1 每轮（12.74 ms）的两个物理项

字节项 = 首触字节 ÷ 896 GB/s；解码项 = α·Siter（若 Siter 实为 ~52，则 up 解码项改为 2.74 ms，合计 −0.73，见注）。

| 核 | 现在/轮 | 每轮首触字节 | 字节项 | 解码项 | 该核的理想上限 = max | 可回收 |
|---|---|---|---|---|---|---|
| up IQ2_S | 3.47 ms（47 × 73.8 µs） | 2.08 GB（47 × 44.3 MB） | 2.32 ms | **3.42 ms**（47 × 72.8 µs，Siter≈65） | 3.42 ms | **−0.05 ms** |
| down IQ3_S | 1.19 ms（24 × 49.6 µs） | 0.71 GB | 0.79 ms | ≈0.70 ms（≈29 µs/call） | 0.79 ms | **−0.40 ms** |
| down Q4_K | 1.18 ms（23 × 51.4 µs） | 0.89 GB | 1.00 ms | ≈0.33 ms | 1.00 ms | **−0.18 ms** |
| 合计 | **5.84 ms** | 3.68 GB | 4.11 ms | 4.45 ms | **5.21 ms** | **−0.63 ms（−4.9% of round）** |

三个情景（均不可相加）：

| 情景 | 每轮两核 | 相对 5.84 ms | 对应 wall（仅 2,415 个 12 路 round 受益） |
|---|---|---|---|
| 基线 | 5.84 ms | — | **49.00 s** |
| H1 理想重叠（每核都到 max） | 5.21 ms | −10.8% | **47.5 s（−1.5 s）** |
| H1+H2 理想（up 解码项再 −12% ⇒ 3.01；max(2.32,3.01)=3.01） | 4.80 ms | −17.8% | **46.5 s（−2.5 s）** |
| H1 现实（只吃掉 19 µs 暴露的 ~50%：up −0.05、IQ3_S −0.23、Q4_K −0.08） | 5.48 ms | −6.2% | **47.1 s（−1.9 s）** |
| H1+H2 现实（再加 H2 的 −0.42） | 5.06 ms | −13.4% | **46.1 s（−2.9 s）** |
| 物理下限（假设解码成本可完全消去，不可达） | 4.11 ms | −29.6% | 43.3 s |

注：（a）up 的「解码项」完全依赖 §1.3 的待定口径：若 Siter≈52，up 解码项 = 2.74 ms，则 H1 理想变为 4.53 ms（wall 45.8 s）；（b）down 两核的理想上限就是字节项，再快只能改格式或改专家驻留，不在本轮范围；（c）H2 与 H1 作用于同一段暴露时间，**二者之和小于各自之和**。

### 7.2 为什么 44.74% / 32.4% 不能当收益

1. **字节有物理下限**：3.68 GB/round 是「一次触碰每个活跃专家的每个字节」的硬底，即使在峰值带宽下也是 4.11 ms（32.3% of round）；**任何指令级优化都无法把它压下来**（只能改格式）。
2. **解码量不能减**：`⌈c/2⌉` 是 per-expert 分组的固有冗余（1.1–1.35×），要减只能增 T，而 T=3/4 已判停（§4 R1）。
3. **LUT 上界已封**：IQ2_S 的「表+索引+符号」合计只值 27%，且其 SMEM 形态是 +12% —— H2 只能吃这一块里的一部分。
4. **up 已几乎在解码项上（按拟合口径）**：实测 73.8 µs 与 α·Siter=72.8 µs 几乎相等 ⇒ 在该口径下 up 的“可重叠空间”只剩 ~1 µs（这与 profile 把它当 26.49% 大热点、且“应该还有 2~3×”的直觉相反）；若口径核对称 Siter≈52，则 up 的可重叠空间回到 ~16 µs。
5. **可回收量是「两段时间项的差」**：H1 理想 −0.63 ms/round（wall −1.5 s）、叠加 H2 后 −1.04 ms/round（wall −2.5 s）；现实预期 −0.36 ~ −0.78 ms/round（wall −1.9 ~ −2.9 s）。
6. **不能与其它优化相加**：H1 与 H2 作用于同一段暴露时间，**二者之和小于各自之和**。

---

## 8. 建议验收方的下一步（按此顺序）

### 第 1 步（推荐先做，必做）：零改码的 NCU 口径核对

**为什么先做它**：

1. 现在仓库内对「12 路单次 up 发射读了多少 DRAM 字节」有两个相差 2× 的值（19.22 MB vs trace 推断 44 MB，§1.3），而它直接决定「指令项 / 字节项 谁是主项」，也就决定了 **H1 还是 H2 先做**；
2. 它是 **唯一一条尚未采集的因果链**：down 的 barrier stall 计数（`smsp__average_warps_issue_stalled_barrier`）在现有 12 路采集里要么 `n/a`、要么只采了 up（=0）；
3. 成本最低：**一次采集，零产品重编，零逐位风险**（不动任何代码）。

**做法**：对稳态 12 路图（grid 96×96 的 `compact_expert_kernel<22>` 与 64×96 的 `compact_expert_down_3w_kernel<21>`），用 `--launch-skip` 跳过 warmup（沿用 `HY-MT3-第二轮算子极限优化2026-12-19handoff.md:16` 的口径），只采 8 个计数：`dram__bytes_read.sum`、`launch__grid_size`、`smsp__inst_executed.sum`、`gpu__time_duration.sum`、`dram__throughput`、`sm__throughput`、`l1tex__throughput`、`smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio`（两个核各一遍，共 2 个 kernel 名）。

**判据表**：

| `bytes_read / (active × 每专家字节)` | 结论 | 下一步先做 |
|---|---|---|
| ≥0.9 | 字节项主导（44 MB ⇒ 596 GB/s，67%） | **H1**（先把时间项从「相加」推向「取 max」） |
| 0.3–0.6 | L2 跨层复用已存在，指令项主导 | **H2**（先降每字节指令数） |
| barrier stall > 10% / issued inst（仅 down） | down 的屏障空窗确实存在 | H1 里优先做 down 的「去屏障/双缓冲」臂 |

### 第 2 步：H1 的最小臂（A1 占用率，单属性、单读法）

只改 `__launch_bounds__` 的最小块数（up `(128,12)` / down `(96,16)`），先不改预取。读数只有四个：`regs`、`local_ld/st`（必须 0）、`warps_active`、`gpu__time_duration`。若 regs 降不下来或有 spill，或时间改善 <3% → 直接判停 H1，转 H2。

### 第 3 步：只有 H1 在第 2 步给出 ≥5% 才做 A2（预取），否则直接跳到 H2。

### 验收门槛（建议沿用第五轮已用的形态）

1. **内核级**：分箱 `bin_p96_a44` + `L01/L44_p96_*` 中位 ≥5%，且**逐分箱不得出现 >2% 退化**（D3 的教训）；
2. **逐位**：`tests/ops/linear/test_gguf_moe_compact.cu` 对通用核与 `gguf_expert_cpu` 均 **0 diffs**；
3. **端到端**：100 条 temp 0 回放 wall ≥2%（相对 49.003 s 即 ≥0.98 s），并用双二进制交错 A/B（不要跨构建比）；
4. **报口径**：任何「DRAM x%」「每 call µs」必须注名**分核**还是**全图平均**，不得把 10.5–15.3% 与 59–75% 混用。

---

## 9. 引用与复现索引

| 用途 | 路径 |
|---|---|
| 入图 kernel 时长与占比 | `docs/hy-mt3/data/verify-20261219-r5/nsys-r3-100/profile_summary.json`（`all_graphs`、`graphId_71_steady12`） |
| 12 路分箱 kernel 时间（CSV） | `docs/hy-mt3/data/probe-20261219-r4/probe_r4_results.csv`（`iq2s_up` × `bin_p96_a*`、`L*_p96_*`） |
| 分核 NCU（a44，up/down IQ3_S/Q4_K） | `docs/hy-mt3/data/probe-20261219-r4/ncu_p0_summary.txt` |
| 分核 NCU（a20，LUT/SMEM/inst/bank） | `docs/hy-mt3/data/probe-20261219-r3/ncu_summary.txt` |
| 1 路冷 L2 字节校验 | `docs/hy-mt3/data/baseline-20261219/ncu-compact-3w/metrics_1lane_cold.stdout.txt` |
| 12 路稳态 stall/occupancy | `docs/hy-mt3/data/baseline-20261219/ncu-12lane-steady/12lane_compact_expert.raw.txt` |
| 真实路由分布 | `docs/hy-mt3/data/probe-20261219-r4/route_stats_summary.json`（`trace_replay100.bin` → `by_pairs["96"]`） |
| 已判停：T / D3 | `docs/hy-mt3/reports/implementation/HY-MT3-第五轮优化2026-12-20handoff.md:70-78,97`；`docs/hy-mt3/data/probe-20261219-r4/probe_r4_results.csv` |
| 已判停：LUT / SMEM LUT | `docs/hy-mt3/reports/measurement/HY-MT3-B2b-IQ2S查表成本上界-2026-12-17.md`、`.../HY-MT3-B2-IQ3S-SMEM-LUT-判停-2026-12-17.md` |
| 已判停：`s_red` | `docs/hy-mt3/reports/implementation/HY-MT3-第三轮算子探针与门控优化报告-2026-12-19.md:28` |
| 零重编探针先例 | `docs/hy-mt3/data/probe-20261219-r4/probe_r4_compact_e128.cu`（+ `probe-20261219-r3/probe_grids_lut.cuh`） |

> 本文未复制任何真实翻译原文；所有引用均为计数器、字节账与时隙，不包含模型输出文本。