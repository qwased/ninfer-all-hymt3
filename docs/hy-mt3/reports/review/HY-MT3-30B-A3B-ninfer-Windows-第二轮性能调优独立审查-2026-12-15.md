# HY-MT3-30B-A3B Windows NInfer 第二轮性能调优独立代码审查与证据复核

- 日期：2026-12-15（Asia/Taipei）。
- 仓库：<repo>（Windows 11、RTX 5070 Ti 16 GB、CUDA 13.3、VS2022 BuildTools 17.14.45、build-hyv3-ab、Release sm_120a）。
- 调优工作区：<workspace>/hyv3-tuning-20261215/run。
- 审查方式：只读代码审查 + 原始 JSON/日志/哈希交叉核对；未修改仓库文件、未 commit、未新建目标或时间线、未运行性能测量。
- 审查对象：第二轮报告 reports/HY-MT3-Windows-tuning-round2-2026-12-15.md；program.cpp、router_tile.cuh、moe_ops.cu、hyv3_core.cpp、device_profiles.json、tests/models/hyv3/test_real_artifact.cpp、docs/hyv3.md；A/best/kv-wide 三个二进制与 run/kv-wide.patch。

## 1. 结论

**需修改。**

一句话理由：产品侧的数值路径和性能结论成立（tile4 与默认路由逐位等价，K/V 宽向量在 9/32/64 列有独立 CPU oracle，t=12 图/急切在 BF16 与 INT8-G64 下逐位一致，六对 completion-token 吞吐中位 +4.00%，B 臂 576.0–590.5 tok/s 高于 SGLang 565.82–571.59 tok/s），但报告/文档把任务完成率中位 +4.44% 写成了 completion-token 吞吐（后者为 +4.00%），且 tile4 设备剖面路线在仓库内没有数值回归测试；这两处 P1 修好后可接受。

## 2. 问题清单

### P0（正确性/数值）

**未发现 P0。** 以下维度已核对无问题：

- program.cpp 条件 `decode_batch && t > 8 && t <= 12` 准确：t=8/13 不进入，t=9/12 进入；单个 piece 的 9–12 token 预填充因 `1 != t` 不误判；t>12 紧凑解码回退到原三乘积调用。
- 查询与 K/V 分开调用时，查询仍在 GgufColumnsAlone 作用域外，K/V 在同一作用域内；linear_together 的 GGUF 分组按 qtype 分成 Q6_K 与 Q8_0 两组，Q6_K 查询旧路径不变。
- GgufColumnsAlone 为 thread_local RAII 作用域，构造保存旧值、析构恢复，异常展开也恢复；只影响启动决策，不影响已入队内核；graph capture 同步读取，无异步线程问题。
- 单乘积查询与双乘积 K/V 的列分组、工作区容量和 layout 兼容：K/V 共享一份 activation，宽向量路径在 t≤12 的临时字节远小于规划时按 max(prefill_chunk, sequences) 计算的矩阵路径容量；K/V 输出为互不重叠的 [512,t] 连续区，对齐/行偏移正确。
- 设备剖面安装时机（hyv3_core.cpp:348，在 hy::load_model 之前、artifact Reader 之后）、所有权（installed_storage 持有 shared_ptr、installed_pointers 原子读）、重复安装（HYV3 每次构造一次，不走 construct_model，无双重安装）、其它模型/显卡（每卡全局；其它卡无 key 回退默认）已核对无问题。
- 分档方向与空字符串语义已核对：device_route.cpp:92-94 按“第一个 width <= last 的 band”返回；`[[31, ""], [2048, "tile4"]]` 表示 1–31 默认、32–2048 tile4、2049 以后空（router 在 2049 前已拒绝）。
- tile4 的 OOB、对齐、共享内存、线程索引已核对无问题：partial tile 用 `min(first+i, tokens-1)` 钳位，写回有 `first+column < tokens` 保护，所有线程先到 `__syncthreads`，shfl 在 warp 内条件一致。
- 测试确实走到 t=12：run_wide 的 `.storage = storage` 已设置（test_real_artifact.cpp:135-140），12 路、max_context=64 ≤ 256 使 ranges=1，kv_capacity=768/64=12 页，sequences=12，prepare_graphs() 返回 12；BF16 与 INT8-G64 都跑图/急切并逐位比较公开 logits。
- 无模型/无 CUDA 时返回 77/跳过；新增测试总耗时约 8.6 秒；测试比较公开 logits 的可观察行为，不是复刻实现。

### P1（证据/回归缺口）

#### P1-1｜最终吞吐主指标被写成 completion-token 中位，实际是任务完成率（24/墙钟）

- 位置：第二轮报告第 7 行、第 16 行表头“吞吐增益”、第 10–11 行；docs/hyv3.md:231-232。
- 问题：task_rate_gain = wall_A / wall_B − 1（24 请求/墙钟），六对为 +3.574/+4.546/+4.475/+4.213/+6.451/+4.395%，中位 4.4349%；同一批 summary.json 的 completion-token 吞吐为 +3.455/+4.061/+3.921/+3.944/+5.964/+4.055%，中位 3.9992%。B 臂比 A 少生成约 19–88 个 completion token，所以两个中位数不同。文档写“completion tokens over client wall, median +4.4%”，把任务率中位套到了 token 指标上；报告表头也没有说明是任务率。
- 影响：B 576–591 对 SGLang 565.82–571.59 的比较仍是 completion-token/墙钟，成立；目标仍达成（token 中位 +4.00%，最低 +3.45%），但不能把 +4.44% 当作 completion-token 吞吐。筛选三对的 +1.73% 和上一候选的 +4.40% 同样是任务率，token 分别为 +1.18% 和 +3.98%。
- 最小修复（无需重跑）：报告表头改为“任务完成率增益（24/墙钟）”，并加一列/一段“completion-token 吞吐增益（中位 +4.00%，区间 +3.45%–+5.96%）”；结论写“任务率中位 +4.44%，completion-token 吞吐中位 +4.00%”。docs 第 232 行改为同一表述。

#### P1-2｜tile4 设备剖面路线没有仓库内数值回归测试；外部首轮微基准只能算一次性证据

- 位置：moe_ops.cu:149-161、router_tile.cuh:11-56、device_profiles.json:1631、hyv3_core.cpp:348。
- 问题：仓库 CTest 没有任何测试安装含 hyv3_router 的剖面。test_executor.cpp:75-98 的 1/7/8/9/32 token 检查在默认路由上跑；test_engine_real.cpp 的 64/33 token 预填充分块会实际走 tile4，但只检查统计和输出，没有数值 oracle；test_device_profile.cpp:140-143 对 catalog 中不存在的 key 直接 continue，profile 的 key/band/安装串联也没有断言。
- 已核实的外部证据是强的：首轮微基准的扩展日志 benchmark-expanded.log:328-401 在 T=1/7/8/9/12/15/16/17/31/32/33/64/…/2048 全部 cumulative_failures=0；run/router/bench/router.cu:3-7 直接编译了生产 moe_ops.cu，C4 臂对 A 臂做 memcmp，并对 FP64 oracle 检查；工作树中的 router_tile.cuh 与该基准的 C4 副本只有注释和行尾差异，代码相同。因此“逐位等价”当前是已验证的，但不是仓库内回归测试；未来改内核、改 key 或改 band 不会被 CTest 发现。
- 最小修复：在 tests/models/hyv3/test_executor.cpp（或新测试）安装一个含 `hyv3_router/bf16/2048x128: [[31, ""], [2048, "tile4"]]` 的剖面，在 T=31/32/33/2048 对默认与 tile4 的 router logits 做 memcmp 逐位比较，并保留现有 FP64 容差检查；测完卸载。另在 test_device_profile.cpp 断言 5070 Ti 编译表含该 key、31 返回空、32/2048 返回 tile4。

### P2（文档/维护性）

#### P2-1｜十二路测试只直接比较 t=12，9–11、13+、单 piece 9–12 没有断言

- 位置：test_real_artifact.cpp:153-159 只做 3 步 t=12；第二轮报告第 44 行“宽度 9..12 路由段”容易被读成已比较 9–11。
- 实际：prepare_graphs 对 1–12 都做了预热和 capture，但 9–11 的图只在 prepare_graphs 内启动过，没有读回 logits 比较。t=13+ 紧凑解码（矩阵回退）、单 piece 的 9–12 token 预填充（不误判）也没有直接测试；测试也没有断言 wide 路径确实被走到，若分支条件被改坏仍可能通过。
- 最小修复：在 run_wide 内对 n=9..12 各做一次 `decode(lanes[0..n), next[0..n))` 并 `read(n)`，eager/graph 对比；再加一个 sequences=13 的 Program 做 13 路紧凑解码对比，覆盖 t>12 回退；单 piece 12 token 的 forward 加一个不崩溃/结果与预填充路径一致的守卫。

#### P2-2｜GgufColumnsAlone oracle 覆盖 9/32/64，不含生产宽度 10–12；双乘积分组没有 oracle

- 位置：test_gguf_vector_rows.cpp:475 的 `{9,32,64}`；生产 K/V 是 t=12 的双乘积组。
- 现有 alone_case 对 18 种格式、K=2048/2304、rows=70 做 CPU scalar 行逐位比较，确实独立覆盖了 wide 路径；但 10、11、12 未直接覆盖，`gguf_project` 两个同格式乘积共享一次 activation、一次 launch 的组路径也没有 oracle 用例（生产测试 t=12 只证明图/急切一致，不证明数值）。
- 最小修复：把列集合扩为 `{9,10,11,12,32,64}`；再加一个 K/V 双乘积 `gguf_project` 用例，用 CPU 行逐位比较两路输出。K=2048、rows=512 的 HYV3 形状可以直接加。

#### P2-3｜docs 的 built-in / compact / prompt chunk keep their routes 措辞与代码/剖面不完全一致

- 位置：docs/hyv3.md:34-40。
- 问题一：“built-in route profile”在存在本地 measured 文件时实际是 measured 叠 compiled；`--device-profile off` 还会完全移除。建议写“installed profile（built-in table，必要时叠加 measured entry；--device-profile off 关闭）”。
- 问题二：代码的 decode_batch 还包括“每个 piece 恰好 1 token”的非 compact 批次（program.cpp:235），docs 只写 “compact decode widths 9..12”，覆盖范围偏窄。
- 问题三：“queries and every other width and prompt chunk keep their routes”容易被读成“剖面不影响提示分块”；但剖面确实会启用 prefill 的其它路由（如 attn_prompt_fast、gguf_matrix/q8_0 的 32–64 async 档）。报告第 37/42 行已披露这一点，docs 应写成“K/V wide 只限 9..12；查询在 9..12 仍是矩阵路由；剖面本身仍会按它命名的键改变其它 width 的 prefill/decode 路由”。

#### P2-4｜docs 没有写明 50 条长文是宽度 1、COMET/人工未做、4K/auto 未配对；旧表 Aggregate decode 与新数同口径

- 位置：docs/hyv3.md:162-165、229-234、340-350。
- 问题：报告第 65–67 行如实写了“50 条是单请求宽度 1、COMET/人工 pending、4K/auto 未配对”，docs 的 Verified checks 只写“50/50 stop + 标签/行数”，没有写宽度 1 的限制；docs 的 Not yet verified 也没有 COMET-QE 和 4K/auto 的条目。
- 需要纠正一个前提：旧表 561 tok/s 的 “Aggregate decode” 与新报 576–591 并非不同口径——旧表 29.56 s 墙钟 × 561 ≈ 16.6K，说明它也是 completion_tokens/墙钟。真正的口径偏差是 +4.44% 的中位数用了 24/墙钟任务率（见 P1-1），不是旧表。
- 最小修复：docs 第 164 行补 “single-request (width 1)”；在 Not yet verified 加“50 条语义未评、COMET-QE 和人工盲评未做、4K 与 auto 是单次未配对守卫”。docs 第 231–232 行按 P1-1 改 metric；旧表本身可保留。

#### P2-5｜报告 +2.56% 的来源和“第一轮”措辞未引用，--pool auto 是笔误

- 位置：第二轮报告第 37、53、73 行。
- 问题：“第一轮 +2.56%”实际来自本轮 reports/router-merged2-screen.json 的三对筛选（中位 2.562%），不是上一份报告里 C4 的 +1.531%；证据索引也没有列该文件，读者会把它和上一份 HY-MT3-Windows-tuning-2026-12-15.md 的 C4 结果混淆。--pool auto 实际选项是 --kv-capacity auto（measure/kv-wide-autopool/service.err 记录的是后者）。另外 “tile4 只在 32..2048 生效（即提示分块）” 对 12 路测量成立，但 --max-concurrency > 32 时 33–64 路的紧凑解码也会走 tile4；数值逐位等价，不受影响，措辞应写成“router 宽度 32..2048；12 路服务下即提示分块”。
- 最小修复：第 37 行改为“本轮把剖面安装与 tile4 合并后的三对筛选（reports/router-merged2-screen.json，任务率中位 +2.56%）”，并把它加入第 73 行证据索引；第 53 行改 --kv-capacity auto；tile4 的括号改成上述说法。

#### P2-6｜剖面 origin 未更新；tile4 测试/维护细节

- device_profiles.json:1629 的 5070 Ti origin 最后日期仍是 2026-12-07，新增的 hyv3_router 路由没有记录；建议追加 “; HYV3 router tile-4 at 32-2048 columns at 300 W, 2026-12-15”。这不是功能问题，但诊断输出会少一条测量溯源。
- router_tile.cuh:23,26,45 硬编码 hidden=2048、step<16、experts=128；router_logits 当前会校验这些值，所以现在正确，但未来 hidden/expert 改变时内核会静默算错。建议把 hidden/experts 参数化，或至少在 launch_logits_tile 加 static_assert/注释。
- router_tile.cuh:6-7 的 “1.38–1.67x / slower below 32” 与首轮数据不完全一致：T=31 中位 +16.2% 但最差 −23.7%，T=32 中位 +19.6% 最差 +7.8%，T=64 +50.2%，T=2048 +67.3%；建议改成“最差情况在 31 列；32 列起最差转正；64 列约 1.50x，2048 列约 1.67x”。
- moe_ops.cu:159 使用 std::string 但没有直接 `#include <string>`（MSVC 当前通过，属于头文件卫生）；建议补一行。
- run/router/bench/router.cu:3-7 同时 include 生产 moe_ops.cu（现在已包含 router_tile.cuh）和 ../kernels/router_tile.cuh 副本；按当前工作树重建会在同一 anonymous namespace 里重复定义 tile 内核。若还要用该微基准复现证据，需要删掉副本 include（或让生产头文件可被 bench 复用）。

## 3. 关键数字交叉核对

### 3.1 六对最终确认

来源：reports/kv-wide-final-confirmation.json 与 measure/kv-wide-final-confirmation{1..6}-{A,B}/summary.json。

| 对 | A tok/s | B tok/s | 任务率增益 | completion-token 增益 | TTFT p95 降幅 | E2E p95 降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 556.803 | 576.040 | +3.574% | +3.455% | 6.167% | 4.281% |
| 2 | 556.303 | 578.894 | +4.546% | +4.061% | 6.875% | 4.860% |
| 3 | 556.689 | 578.519 | +4.475% | +3.921% | 8.881% | 4.668% |
| 4 | 556.152 | 578.085 | +4.213% | +3.944% | 9.638% | 4.912% |
| 5 | 557.233 | 590.464 | +6.451% | +5.964% | 5.711% | 4.257% |
| 6 | 557.955 | 580.580 | +4.395% | +4.055% | 11.768% | 5.847% |
| 中位 | 556.8 | 578.5 | **+4.4349%** | **+3.9992%** | **7.8782%** | **4.7640%** |

- A 墙钟 29.726–29.868 s，B 27.985–28.758 s；A 556.2–558.0 tok/s，B 576.0–590.5 tok/s；与报告一致。
- 六对双臂均 24/24 stop；失败、拒绝、engine recovery、KV lease cut、prompt reuse 均为 0；峰值 12 活跃、483 页。已复核。
- **两个中位数不同**：任务率 +4.4349%，completion-token +3.9992%。报告第 7/16 行和 docs 第 231–232 行把 +4.44% 放在 token 口径上，是本次最实质的数值表述问题。

### 3.2 三对筛选与上一候选

- reports/kv-wide-screen.json（对 run/best，sha256 ebfc9ccd…）：任务率 +1.7325/+1.1883/+2.3435%，中位 +1.7325%，与报告一致；completion-token 为 +1.1813/+0.6338/+2.0717%，中位 +1.1813%。TTFT 一处变差 1.95%，E2E 降 1.42/0.26/1.81%。报告同样用的是任务率。
- reports/kv-wide-confirm-confirmation.json（上一候选六对）：任务率中位 4.3980%（报告 +4.40% 属实），completion-token 中位 3.9761%。
- 六对全部正增益，最低任务率 +3.57%、最低 token +3.45%，均高于筛选/目标线；B 全部高于 SGLang 的 completion-token 区间。结论本身成立。

### 3.3 质量、测试与证据

- measure/kv-wide-quality-50.json 与 profiles/bench/hyv3/real/compact12-quality-2.json 的 sha256 都是 db8766ce…，完全相同；50/50 stop，0 个 U+FFFD，结构门禁 PASS（标签保真 0.9367、行数 41/41、长度漂移 1.0000），chrF++ 100.0；status: pending_perf，COMET-QE disabled，人工盲测 pending。已复核。
- prof/ctest-final3.log：10/10 通过，含 ninfer_hyv3_real_artifact_test 8.63 s 和 ninfer_linear_gguf_vector_rows_test 38.60 s；prof/build-realart.log 退出码 0，唯一警告是与本轮无关的 LNK4199。已复核。
- 第 1 对 B 臂：24 条输出中源/候选 #N[:：] 标签均 552 个，逐条序列一致 24/24；0 个 U+FFFD；24/24 stop；same_text 0/24、长度变化 19–24/24。已复核（包含 R08 的 10 个全角冒号标签）。
- 4K：候选 583.29 tok/s / 28.3459 s，上一最佳 573.15 / 28.8844 s，均 24/24 stop，单次未配对；auto 池 579.45 / 28.5064 s、483 页；--no-cuda-graph 453.13 / 36.5013 s、24/24 stop；三组 synth 的 1/8 路、20K “苹果”、cancel 0.0195 s 均与报告一致。报告里的 --pool auto 是名称笔误。
- 补丁 run/kv-wide.patch 共 7 段（6 个代码/测试文件 + docs/hyv3.md；router_tile.cuh 为新文件），不含 AGENTS.md；与工作树 git diff 的新增/删除行序列一致；router_tile.cuh 的 blob 与 patch 的 83235e89… 一致。工作树 HEAD 仍为 c11ae0d45，无 staged、无新 commit；A/best/kv-wide/build 的四个 sha256 全部与报告一致。

### 3.4 旧表 561 的口径

**旧表 561 tok/s 与新表 576–591 不是不同口径**：旧表 wall 29.56 s、completion ≈16.6K，16.6K/29.56 ≈ 561，说明“Aggregate decode”也是 completion_tokens/墙钟；旧表“Aggregate total”才是 prompt+completion/墙钟。因此 576–591 与 561 可以直接比较（不同 build/run 的差异另说），SGLang 565.82–571.59 也是同一 token 口径。**真正的口径问题是 +4.44% 任务率中位数被写成了 token 中位 +4.4%。**

## 4. 重点回答

1. **9–12 宽向量改变输出是否被正确描述为预期**：基本正确。报告第 41–42 行明确说“每个输出列保持 ≤8 列向量内核的算术”“从矩阵切到向量改变了求和顺序”“24 条输出与 A 都不相同”，并用独立 oracle、552 标签/行数、0 U+FFFD、24/24 stop 支撑“不是回归”。仍然缺的是 9–12 并发下的语义质量（COMET/人工），报告第 66–67 行已承认为待做；不能把 width-1 的 50 条同哈希当成 9–12 的质量证据。
2. **是否存在 t=9..12 以外或非紧凑解码误走路由**：没有时间宽度上的误走。t=8、t=13 不进；单个 9–12 token 的 piece 因 `1 != t` 不进；t>12 紧凑解码回退。**有一处措辞偏差**：`pieces.size() == t` 也覆盖“每个 piece 1 token 的非 compact 批次”，这些批次会走 K/V wide；它们本质是 decode 形，数值上每列与单 token 解码逐位一致，不是误走，但 docs 只写 “compact” 不够准确。
3. **图/急切条件是否真正统一**：是。紧凑解码在图和急切下都调用 `compute(t, {})`，compact_decode 已为 true，条件完全一致；t=12 的 BF16 与 INT8-G64 公开 logits 逐位比较通过。9–11 的条件也一致，但测试没有直接比较 9–11（只在 prepare_graphs 中预热/捕获）。
4. **剖面连带启用的其它路由是否披露**：报告第 37 行明确说剖面会启用 5070 Ti 其它内建路由，+2.56% 是剖面安装与 tile4 合并结果、尚未拆分；第 42 行明确说加上其它路由后 24 条输出都与 A 不同。docs 第 34–37 行也写了 GGUF matrix/vector 档，但第 39–40 行“prompt chunk keep their routes”容易被读成剖面不影响提示分块，建议按 P2-3 改写。tile4 本身的贡献与剖面其它路由的贡献确实未拆分，报告没有声称拆分；但 +2.56% 的 router-merged2-screen.json 未在证据索引引用，且“第一轮”与该文件易混淆。
5. **50 条长文宽度 1、COMET/人工、4K/auto、口径**：报告写得比较诚实（第 43、51、53、65–67 行）；docs 不够完整（没有 width 1、COMET/4K 的明确条目）。旧表 561 与新表 576–591 同口径，这一点不是问题；问题是 +4.44% 的任务率中位被放在 token 句子中。B 臂 576–591 对 SGLang 565.82–571.59 的比较有效。
6. **GgufColumnsAlone 是否有独立 oracle**：有，且质量不错：test_gguf_vector_rows.cpp 的 alone_case 对 18 种格式、K=2048/2304、9/32/64 列逐位对 CPU scalar 行比较，dense_case 覆盖 1/3/8/9/20/64；9 列与生产 9–12 相邻。但 10、11、12 未直接覆盖，双乘积共享 activation/一次 launch 的组路径没有 oracle；生产 t=12 只有图/急切一致，没有数值 oracle。工作区容量和 layout 已核对兼容，没有发现越界或重叠。
7. **新增十二路测试是否真比较图/急切并覆盖 t=12**：是。run_wide 设置 storage=storage，12 路、12 页、12 个 graph，t=12 的 3 个解码步在 BF16 和 INT8 下都分别用 eager Program 和捕获 Graph 运行，公开 logits 逐位相等；9–11 未直接比较，13+ 与单 piece 9–12 也未直接覆盖。
8. **tile4 分档与贡献拆分是否准确**：分档准确：31 列空、32–2048 tile4、2049 空（router 先拒绝 >2048）；32 列起最差 +7.8%，31 列最差 −23.7%，所以以 32 为界是保守的。贡献拆分：报告明确说 +2.56% 是剖面安装+tile4 合并结果，K/V wide 的相对收益由 best → kv-wide 的三对筛选 +1.73%（任务率）给出；没有把 tile4 单独剥离，表述是诚实的，但 +2.56% 应引用 router-merged2-screen.json。另外 tile4 并非“只在提示分块”生效：--max-concurrency > 32 时 33–64 路紧凑解码也会命中该 band，数值逐位等价。

## 5. 已验证 / 未验证 / 需要后续

### 5.1 已验证

- tile4 与默认 router logits 的逐位等价：首轮微基准（直接编译生产 moe_ops.cu，C4 副本代码相同）在 T=1..2048 的 memcmp 全部 0 差异，并通过 FP64 oracle；生产头文件与副本仅注释/行尾差异。
- GgufColumnsAlone 宽向量在 9/32/64 列对 CPU scalar 行的逐位正确性（18 种格式）。
- t=12 十二路图/急切在 BF16 与 INT8-G64 下的公开 logits 逐位一致。
- 六对原始数值、TTFT/E2E、24/24 stop、guard 计数、B > SGLang 的 token 吞吐。
- 质量文件 sha256 相等、50/50 stop、结构/chrF 门禁、COMET/人工 pending。
- CTest 10/10、真实产物测试、构建日志；552 标签/0 U+FFFD/24 stop；4K/auto/eager/synth；patch/hashes/无 commit。
- 代码路径：program.cpp 条件、GgufColumnsAlone 作用域/异常、单双乘积分组/工作区/layout、profile 安装时机/所有权/分档方向。

### 5.2 未验证 / 无法验证

- 9–11 的直接图/急切数值比较（仅预热/捕获）；13+ 紧凑解码回退；单 piece 9–12 token 预填充；wide 路径“确实被走到”的断言。
- 生产宽度 10–12 的独立 oracle；双乘积 gguf_project 组路径的 oracle。
- 9–12 并发的语义质量（COMET-QE/人工盲评）；50 条长文是宽度 1，不能替代 9–12 并发语义。
- 4K/auto 的配对显著性；profile+tile4 与其它内联路由的贡献拆分。
- tile4 的仓库内回归保护；run/router/bench 在当前工作树下按原样重建的可复现性。

### 5.3 需要后续处理

- 修正 P1-1 的报告/文档口径（无需重跑；用现有 summary.json 重算 token 中位 +4.00%）。
- 增加 P1-2 的 in-tree tile4 测试和 profile key/band 断言。
- 按 P2-1/P2-2 补 9–12、13+、单 piece 与 10–12 双乘积 oracle。
- 按 P2-3 至 P2-6 修 docs 措辞、+2.56% 引用、--kv-capacity auto、origin、<string>、硬编码 2048、tile4 注释和 bench 重复 include。
- 若 9–12 的语义质量是验收条件，另做 COMET/人工盲评；当前报告只支持结构/字节级结论。

## 6. 补丁建议文本（未落地）

```text
docs/hyv3.md:231-232
  ... 576-591 against 556-558 completion tokens/s (completion tokens over client wall);
  task completion rate 24/wall median +4.44%, completion-token throughput
  +3.45..+5.96%, median +4.00%; TTFT ...

round2 report:7/16
  label the column "任务完成率增益（24/墙钟）"; add a completion-token column with
  +3.455/+4.061/+3.921/+3.944/+5.964/+4.055%, median +4.00%.

report:37
  "本轮把剖面安装与 tile4 合并后的三对筛选（reports/router-merged2-screen.json），
  任务率中位 +2.56%；上一份报告的 C4 筛选是 +1.531%"；并加入 report:73 索引。
report:44
  "t=12 直接比较；9..11 只在 prepare_graphs 中捕获/预热，未读回比较"。
report:53
  --pool auto -> --kv-capacity auto
report:37 tile4
  "router 宽度 32..2048；12 路服务下即提示分块；>32 路紧凑解码也命中，逐位等价"。

tests/models/hyv3/test_real_artifact.cpp:153-159
  for (int n = 9; n <= 12; ++n) { program.decode(lanes[0..n), next[0..n));
  results.push_back(read(program, n, domain)); }
  另加 sequences=13 的 t=13 回退用例。

tests/ops/linear/test_gguf_vector_rows.cpp:475
  {9, 10, 11, 12, 32, 64}; add a two-product K/V gguf_project case.

tests/models/hyv3/test_executor.cpp (or new test)
  install a profile with "hyv3_router/bf16/2048x128": [[31,""],[2048,"tile4"]];
  for t in {31,32,33,2048} memcmp(router_logits default, tile4) == 0;
  uninstall. Also assert the compiled 5070 Ti entry in test_device_profile.

device_profiles.json:1629 origin append:
  "; HYV3 router tile-4 at 32-2048 columns at 300 W, 2026-12-15"

moe_ops.cu: add #include <string>.
router_tile.cuh: parameterize/static_assert hidden=2048 and experts=128;
  fix the "1.38-1.67x / slower below 32" comment to the measured worst-case.
run/router/bench/router.cu: remove the duplicate ../kernels/router_tile.cuh include
  (production moe_ops.cu now includes it).
```

## 7. 只读声明与证据索引

本次仅只读审查：未修改仓库工作区文件、未 commit、未新建目标或时间线、未运行 ninfer-serve/nsys 或性能测量。审查文档写入 <workspace>/HY-MT3-30B-A3B-ninfer-Windows-第二轮性能调优独立审查-2026-12-15.md，不改变仓库状态。

证据索引：

- 第二轮报告：<workspace>/hyv3-tuning-20261215/run/reports/HY-MT3-Windows-tuning-round2-2026-12-15.md
- 六对：reports/kv-wide-final-confirmation.json；measure/kv-wide-final-confirmation{1..6}-{A,B}/summary.json
- 筛选与上一候选：reports/kv-wide-screen.json；reports/kv-wide-confirm-confirmation.json
- 质量：measure/kv-wide-quality-50.json；reports/kv-wide-quality-gate.json|md；<repo>/profiles/bench/hyv3/real/compact12-quality-2.json
- 回归：measure/kv-wide-4k、best-4k、kv-wide-autopool、kv-wide-eager、synth-kvwide.json、synth-best.json、synth-kvwide-4k.json
- 测试：prof/ctest-final3.log；prof/build-realart.log
- 首轮 tile4 微基准：run/router/benchmark-expanded.log；run/router/benchmark-current.log；run/router/bench/router.cu
- 补丁与哈希：run/kv-wide.patch；run/A/ninfer-serve.exe（5d5085cf…）；run/best/ninfer-serve.exe（ebfc9ccd…）；run/kv-wide/ninfer-serve.exe（2d19d06f…）；build-hyv3-ab/apps/Release/ninfer-serve.exe（2d19d06f…）
- 源码：<repo>/src/models/hyv3/program.cpp、router_tile.cuh、moe_ops.cu；<repo>/src/runtime/engine/hyv3_core.cpp、device_profiles.json；<repo>/tests/models/hyv3/test_real_artifact.cpp、test_executor.cpp、test_engine_real.cpp；<repo>/tests/ops/linear/test_gguf_vector_rows.cpp；<repo>/docs/hyv3.md


