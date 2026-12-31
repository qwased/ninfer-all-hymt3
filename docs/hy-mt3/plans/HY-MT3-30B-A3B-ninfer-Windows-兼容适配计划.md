# HY-MT3-30B-A3B IQ2 接入 NInfer 的执行计划

> 状态：阶段 0–6 完成；compact expert kernel 已构建、验证并提交，阶段 5 剩余对照与阶段 6 文档已按 2026-12-15 实测更新；阶段 7 后续性能方向已记录（非当前交付）  
> 更新：2026-12-15 07:10  
> 当前分支：hymt3 @ c11ae0d45  
> 目标权重：<workspace>\llama-master\llamacpp-cuda-sm120\model\Hy-MT3-30B-A3B-IQ2.gguf  
> 目标环境：Windows 11 原生、RTX 5070 Ti 16 GB、CUDA 13.x、NInfer 120a 构建  
> 部署参考：<wsl-home>\hymt3

## 1. 目标与决策

在 Windows 原生 NInfer 中运行指定的 HY-MT3 IQ2 GGUF，提供多请求并发、变长共享 KV 池和可测量的高吞吐。当前执行目标沿用前期需求基线 **8 个活跃请求、单请求上下文上限 20K、INT8 KV**。这些是容量和验证目标，不代表 8 条请求必须同时占满 20K，也不预先承诺一定能在本机显存预算内通过。

采用以下架构决策：

1. HYV3 作为 NInfer 内独立模型实现，拥有自己的配置解释、GGUF 绑定、模型参数、attention/MoE 数学、执行组合和专属测试。
2. 模型执行接入 NInfer 已有的分页 KV 与公共 Engine。请求队列、并发调度、KV 页池、容量预留、HTTP 协议和生命周期继续由公共运行时负责。
3. 不从 Flint 派生 HYV3 行为，不复制整套 Engine，不维护长期 NInfer 分叉。可复用 GGUF codec、MoE dispatch、分页 KV primitives 和经验证的通用 kernel，但要通过接口和数值语义验证后复用。
4. Windows 首先以 CUDA Graph 关闭的 eager 路径跑通正确性和稳定性。host/disk expert 路线、WDDM pinned-memory 预算和 CUDA Graph 分别测量，再选默认值。
5. IQ2 GGUF 是首个交付权重。转换保持权重编码原样，只有在现有 artifact 表达能力不够时才扩展格式。不得静默重打包或重新量化。

本计划交付的是能在目标 Windows 主机上复现的功能和性能证据。若目标组合因显存、WDDM 或正确性限制不可达，报告必须给出实际可行的并发、上下文、KV 类型和专家驻留配置，并明确未达到的目标。

## 2. 设计边界

| 能力 | 唯一所有者 | HYV3 接入要求 |
|---|---|---|
| HYV3 结构、参数语义、attention、MoE 路由与 logits | HYV3 模型实现 | 显式实现，避免 Flint 条件分支 |
| GGUF 到 NInfer artifact 的源映射与存储选择 | 转换 recipe | 完整列出张量覆盖、原始类型、量化块及忽略项 |
| 文件 framing、权重物化、通用 GGUF codec | Artifact/Core | 复用现有合同，遇到缺失格式时补通用支持 |
| 请求队列、并发调度、取消与结果发布 | 公共 Engine | 不在模型层另建 scheduler |
| growing KV 页池、block table、reservation、页回收 | Program 与公共分页 KV | HYV3 attention 通过分页 consumer 接口访问 |
| HTTP/OpenAI 协议及输入采集 | Serving | 复用现有服务入口 |
| Windows device、WDDM、工具链限制 | Core/平台层 | 通用平台问题放公共层，模型专属限制记录在 HYV3 文档 |

架构权威为 [Engine 架构](<repo>/docs/maintainer/engine-architecture.md)、[Paged KV Context Store](<repo>/docs/maintainer/paged-kv-cache.md) 和 [资源调度与上下文缓存](<repo>/docs/maintainer/resource-scheduling-and-context-cache.md)。改动前先确认这三份文档与当前代码一致。

### 2.1 分离模型执行核心的含义

HYV3 可以有独立 loader/executor，必要时也有专属 EngineCore，前提是确有无法合理放进现有公共 Program 调度接口的执行合同。独立模型实现不等于复制请求管理器、缓存目录、服务或协议栈。先检查公共 Engine 与 Program 的扩展点，只有结构性证据表明它无法表达 HYV3 的正确执行，才提出更宽的边界变更。

## 3. 已知模型语义与待核验项

前期调研将模型识别为 HYV3ForCausalLM / hy_v3，配置包括 48 层、hidden size 2048、128 个 routed experts 加共享 expert、首层 dense、其余层 MoE、full attention、GQA 和 QK RMSNorm。转换前必须直接读取目标 GGUF metadata 与配套 config，逐项确认，不以旧文档中的数字代替文件事实。

与 Flint 方案相比，旧计划已识别以下 HYV3 专属语义。由执行会话用 llama.cpp 源码、GGUF 元数据和已部署 SGLang 路径交叉核实，并把最终约定写入模型文档：

- Attention 不使用 Flint 的 learned sink。
- 路由选择使用 exp_probs_b bias。
- top-k 路由权重归一化后乘 router_scaling_factor=2.826，核对实际权重顺序与配置。
- 层 attention/RoPE 形状遵从该 checkpoint 的 HYV3 配置。
- 首层 dense 与后续 MoE、共享专家、embedding/output dtype 和 GGUF tensor-name mapping 完整覆盖。
- tokenizer、chat template、角色标记、停止条件与 NInfer 前端的输出语义相容。

重点检查 NInfer 当前 paged attention 对 HYV3 的 KV head geometry、head dimension 和 INT8 KV profile 是否已支持。旧调研记录指出若干 paged attention 路径的量化 KV 曾限制 head_dim=256，而 HYV3 可能为 head_dim=128。必须通过源码和生产 layout builder 核对实际限制。缺失时扩展共享 Op/consumer 路径，按规则覆盖其他使用该 Op 的模型族，并以独立 oracle 验证。不要通过 HYV3 私有的连续 KV 回退来宣称池化已实现。

## 4. 共享 KV 池的运行合同

使用公共分页 KV。物理页容量启动时确定，logical sequence 通过 block table 映射到物理页。不同长度请求动态占页，停止或取消后释放未引用页。活跃请求的准入必须先获得符合 Engine 合同的容量保障。请求不能因为另一条请求抢页而失去完成能力。

验收需要明确区分：

- **并发上限**：最多同时 active 的请求数。
- **单序列上下文上限**：每条请求可达到的最大逻辑 token frontier。
- **KV 池总容量**：物理页支持的 token-equivalent 总量。
- **负载分布**：各请求 prompt、生成长度及峰值 active token 总量。
- **前缀复用**：单独的优化能力，不是分页池成立的条件，也不能代替动态 KV 容量。

基准组合默认沿用 8 并发、20K 每序列逻辑上限和 INT8 KV。池物理容量按可用显存和目标负载确定。另测短请求混合负载和长上下文压力负载，避免只测 8×20K 的不现实最坏情形，或只测短请求而声称支持长上下文。

分页 KV 只减少实际活跃 token 较少时的预分配浪费。若 8 路同时达到 20K，分页池仍需容纳相应 KV payload；16 GB 卡上专家权重与 KV 预算可能要求 host experts、降低 concurrency/context/KV bytes，或缩小池容量。启动报告必须使用实际测得的 weights、workspace、KV、expert cache、graph 和剩余显存数据替代历史估算。

## 5. 工作阶段与完成门槛

### 阶段 0：确认基线和接线面

1. 检查 Git 状态、当前分支、NInfer 架构和文档版本。不要覆盖已有工作区改动。
2. 用代码图定位分页 KV 的 planner、page pool、attention consumers、KV append、模型 loader、artifact converter、Engine admission、serve telemetry 和 Windows build targets。索引状态不新鲜时先刷新/重建，再引用图结果；关键结论回读源码。
3. 读取目标 GGUF 的 header、metadata、tensor inventory 和文件大小。检查 tokenizer/config/template 与 hymt3 部署文件是否指向同一 revision/权重。
4. 建立真实的 llama.cpp Windows 基线或确认现有同机基线可重放。记录版本/commit、启动参数、KV 口径、专家驻留、负载和观测指标。
5. 将目前缺少的主机信息列明。计划假设 RTX 5070 Ti 16 GB 和 sm_120a，但执行时重新读取驱动、Windows build、CUDA Toolkit、MSVC、CMake、Ninja、vcpkg 状态及 GPU 可用显存。

### 阶段 0 实测记录（2026-12-14）

**主机与构建工具链**

- Windows 11 原生主机，NVIDIA GeForce RTX 5070 Ti，WDDM，16,303 MiB VRAM；核验时仅占用 23 MiB。
- NVIDIA 驱动 621.47，驱动报告 CUDA UMD 13.5。安装 CUDA Toolkit 12.8（nvcc 12.8.93）和 13.3（nvcc 13.3.33）；当前 PATH 的 nvcc 指向 12.8。120a 必须显式选 CUDA 13.3。
- Visual Studio 2026 Build Tools 18.12.1 和 VS 2022 Build Tools 17.14.45 均已安装。CMake、Ninja 在 VS 安装目录内，当前 PATH 未包含它们；通过 VS 开发环境初始化后可用。
- D:/vcpkg 位于 commit fbb0f7bb20，没有已安装的 x64-windows FFmpeg 开发树。D:/ffmpeg-master-latest-win64-gpl 的 bin 有 ffmpeg/ffprobe/ffplay 可执行文件，目录无 headers/libs，不可作为 NInfer 链接树。尚未触发 vcpkg manifest 安装。

**GGUF 与配套 tokenizer/template**

- 目标文件 <llama.cpp-dir>/model/Hy-MT3-30B-A3B-IQ2.gguf 为 13,083,836,064 字节，GGUF v3，41 项 metadata、766 个 tensors，架构 hy_v3。Windows llama.cpp 自带的只读 GGUF 解析脚本读得该几何为 48 层、hidden 2048、32 Q heads、4 KV heads、head_dim 128、128 routed experts、top-k 8、expert width 768、router scale 2.826、RoPE base 11,158,840、vocab 120,832、context 262,144。
- 文件类型为混合编码，tensor 数量分别是 BF16 146、F32 287、Q8_0 96、Q6_K 96、Q4_K 23、IQ2_S 94、IQ3_S 24；不能把整个 artifact 误当成纯 IQ2_S。占位 padding token 从 ID 120,818 到 120,831，共 14 个。
- <hymt3-workdir>/tokenizer.json 有 120,000 base vocab 和 818 added-token entries，覆盖 ID 0–120,817；与 GGUF 的这 120,818 个实际 tokenizer ID 逐项相同。GGUF 内嵌 chat template 和 <hymt3-workdir>/chat_template.jinja 完全一致，均为 11,083 字符，SHA-256 53e11a67caa40e918de4930d836829024973da39b357cec4f4bf5aa2da96717f。config.json vocab_size 120,832 与 GGUF padding 项一致。
- GGUF tensor counts/shapes 由 <llama.cpp-dir>/model/hy-mt3-tune/tools/gguf_info.py 读取；该脚本按块类型估算字节时不等于文件实际大小，文件长度以上述文件系统事实为准。首次运行遇到控制台 GBK 编码错误，设置 PYTHONIOENCODING=utf-8 后成功。

**HYV3 数值与前端语义复核（2026-12-14）**

- llama.cpp hy-v3.cpp 与 WSL SGLang hunyuan_v3.py / gguf_name_maps.py 确认 HYV3 trunk 执行 Q/K RMSNorm 后 RoPE、GQA、attention residual，以及 dense SwiGLU 或 sigmoid routed MoE 加 always-on shared SwiGLU 和 FFN residual。GGUF 每个 MoE 层有 router selection bias。llama.cpp 与 SGLang 的极小 denominator 保护边界不同，生产语义 oracle 以部署参考 SGLang 为准并单独覆盖极端分母。
- 766 个 GGUF tensors 中无 MTP/NextN 张量，因此此 artifact 的交付不宣称 MTP 支持。
- tokenizer IDs 连续覆盖 0–120817，embedding/output rows 为 120832，末尾 14 行是 padding。GGUF 内嵌 template 与独立 sidecar 一致。tokenizer 和 template 必须按 token IDs 和 prompt rendering 对照，不能把 embedding 行数当成 tokenizer token 数。
- 实际生成 EOS 是 ID 120025（eos:6124c78e）。config.json 的 eod_token_id=120026 指向占位 token，不是 EOS；hy_end_sentence 的 120001 和 hy_EOT 的 120008 也不是生成 EOS。GGUF add_bos_token=false，template 自己生成 BOS，tokenizer 不应重复添加。
**llama.cpp 可复现实测基线**

- 本机现成 llama-server.exe 报告 llama.cpp 1.1.0-dev，build 12973，commit 59b716523，Clang 22.1.8，Windows x86_64。
- 使用同目录目标 GGUF 做了单请求 smoke：-c 1024 -np 1 --kv-unified -ngl all -lm none -ctk f16 -ctv f16 -fa off --fit off，本地 HTTP /v1/chat/completions 输入 Translate to English: 你好。，temperature 0、max_tokens 16。请求耗时 1.225 s，prompt 22 tokens，completion 3 tokens，输出 Hello.，finish_reason stop。进程已退出，GPU 显存回到 23 MiB。
- 启动时 llama.cpp 打印 special_eos_id is not in special_eog_ids 警告，但本次请求完成。该运行只证明同机权重可加载和最小请求可复现，不是吞吐基线；旧启动脚本内的吞吐数字没有在本次测试中复测，性能比较仍待实现后以固定 workload 测量。

**分页 KV / 模型接线 gap map**

- src/core/paged_kv_storage.h::paged_kv_storage_layout 支持任意正维度 BF16，但 KvCacheStorage::Int8Group64 仅当 head_dim 为 256 时返回 schema；HYV3 head_dim 128 + INT8-G64 在 planner/schema 阶段即不可表示。
- src/ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp 以及 geometry.cuh 的常规 cached causal attention consumer 以 kHeadDim/kCausalHeadDim=256 校验输入；不能仅放宽 layout builder。src/ops/kv_cache/append/kv_cache_append.cpp 的 prefix append 固定 D=128，但 validate_paged_cache 仅接受 BF16 plane，故也不构成 INT8 append 支持。
- 分页公共池与 reservation 位于 src/core/paged_kv_cache.h/.cpp；Qwen3.5 的 src/models/qwen3_5/state/decoder_state.h/.cpp 和 Program 提供现成分页 cache/view 与规划接线。HYV3 新模型不能仅复用该模型私有状态类型，需选择公共 Program/Context contract 的可复用入口。
- Flint 是显式独立族，converter 为 tools/convert/flint.py，模型注册在 src/models/registry.cpp；可用来核对 GGUF block 保值导入方式，但不得据此复用 Flint 数学。
- 计划要求的实现方向会改变共享 attention 与 KV schema 的支持范围，并同时新增模型族；用户已授权将 head_dim 128 INT8-G64 公共分页 KV 扩展纳入本次交付，并明确不创建 Issue。该扩展必须贯通 layout、codec、append、prefill 和 decode attention，不能停在 schema 阶段。

**实现授权与范围**

用户确认本项目为个人使用、用户拥有 hymt3 分支，并授权按本计划继续实现、适时提交，不创建 Issue。首个交付按原目标包含 head_dim 128 的 INT8-G64 公共分页 KV 扩展；后续按 every-family/every-platform 规则覆盖所有受影响调用者。原 Issue 草案仅保留为设计记录，不作为执行门槛。

**门槛**：架构几何、GGUF 编码、共享 KV 接口支持范围和目标负载已写成短规格，关键接线文件均有源码证据。若规格不符，先更新本计划再实现。

### 阶段 1：形成 HYV3 模型与转换最小闭环

1. 新增显式 HYV3 模型入口和绑定，不扩展 Flint 的 ModelKind。
2. 新增 IQ2 GGUF 转换 recipe，保持源块格式和 scale。生成 artifact 后核对 tensor coverage、shape、dtype、量化类型和字节数。
3. 实现 tokenizer/config/chat-template 适配，并与部署参考做输入 tokenization 和 prompt rendering 对照。
4. 建立最小 loader/参数绑定检查，禁止未初始化参数、静默缺权重或临时重复驻留大块 expert tensor。

**门槛**：转换可重复；manifest 解释所有源 tensor；关键张量无遗漏；artifact 可加载；加载内存峰值可观测。此阶段不宣称 GPU 数值正确或并发可用。

### 阶段 2：数值语义和单请求执行

1. 先实现连续/单请求语义验证所需的生产数学路径，使用 HYV3 真实层形状。
2. 每个浮点 Op 用独立 FP32/FP64 oracle，精确变换与 GGUF codec 用精确 oracle。量化 packed inputs 必须独立解码并使用存储 scales。
3. 生产执行路径逐层/逐 Op 对照 llama.cpp 或独立参考实现，分别检查 attention、RoPE、QK norm、router bias/top-k/scale、expert accumulation、shared expert、logits 与贪心 token/logprob。
4. 验证长 prompt、decode、多语言翻译、EOS/stop 和 prompt chunk 边界。

**门槛**：所有分歧符合已定义误差准则；贪心 token 与同权重参考在约定测试集对齐，任何量化/KV 导致的有损变化单独报告。启动和自然语言抽样不能替代数学 oracle。

### 阶段 3：HYV3 分页 KV 与并发

1. 将 HYV3 Main KV layout 注册到公共 planner，定义 page geometry、plane order、capacity curve、INT8 profile 和 device reservation。
2. 让 append、prefill attention、decode attention 都通过 block table 使用分页地址。覆盖 page 内 offset、跨页、最后不足一页、位置 RoPE、chunked prefill、COW/共享引用（若 HYV3 复用路径启用）和 truncate/release。
3. 通过连续 KV 参考和独立 attention oracle，对齐每个公开 KV frontier 的输出。覆盖 64-token 页边界前后及长上下文。
4. 让公共 Engine 在资源充分时形成紧凑 decode batch，在资源不足时按既有准入合同排队。验证取消、错误退出和请求结束后的引用计数/物理页回收。
5. 加入至少两种请求长度组合的并发测试，并记录 pool 使用、最大 active sequences、峰值 active tokens、拒绝/排队原因和 OOM。

**门槛**：同一物理池服务多条逻辑序列，实际 KV 使用随实际 token frontier 增长；所有退出路径回收页；准入不会过度承诺；边界输出对齐。若 INT8/head_dim 128 需要公共 Op 扩展，执行 CONTRIBUTING.md 的 every-family、every-platform 覆盖。

### 阶段 4：Windows 原生构建与运行

1. 按 [Windows 构建指南](<repo>/docs/build-windows.md) 核验工具链。120a 使用的 CMake、NVCC、MSVC 和 vcpkg 路线以当前机器实况为准。当前 guide 的通用 build script 不一定支持 120a，不可照抄过期脚本参数。
2. 构建 server、转换器和相关测试目标。先做 host compile，再做完整 device build。
3. 使用 eager decode 首次启动；取得真实 load report 和显存分解。分别验证 device experts、host experts，必要时 disk experts。host pinned cache 以 WDDM 可锁预算、RAM/pagefile commit limit 和宿主 GPU budget 为界。
4. 记录 Windows 图路径的默认行为。host/disk expert delivery 在 WDDM 下有已知 graph hang 历史，先保持关闭；只有针对 HYV3 的功能正确性和吞吐对照通过后再启用。
5. 短请求服务 smoke、长 prompt、多请求并发、取消/重启及压力运行均在 Windows 原生进程完成。WSL 结果只能作为对照。

**门槛**：目标机器生成 artifact、启动原生服务、实际处理并发请求；无 silent fallback、无意外 KV 连续分配、无泄漏/OOM；运行日志能解释 KV 池和专家驻留。

### 阶段 5：性能调优和上线配置

按单变量顺序测量：

1. 专家驻留：device、host cache 容量扫描、disk。
2. KV profile：INT8 与可支持的其他 profiles。质量变化必须与速度和容量一起报告。
3. concurrency、KV pool capacity、prompt chunk size 和 request length mix。
4. CUDA Graph on/off 与 capture batch coverage，优先解决图是否有收益、内存成本和 Windows 稳定性。
5. 前缀复用仅在真实 workload 重复 prompt 足够多时增加，和无复用作独立对照。

以整请求服务负载评价吞吐与时延，至少报告 aggregate decode tok/s、aggregate total tok/s、TTFT、ITL p50/p95、单路 decode、完成率、峰值 VRAM、host pinned bytes、pagefile/commit、OOM 和 quality。性能比较必须是同一机器、权重、prompt/生成分布、concurrency、KV dtype、容量口径和专家驻留方式。测量方法与 acceptance threshold 在看结果前固定。

**门槛**：确定一套默认配置和至少一套显存不足时的明确回退配置；没有测过的维度标为未验证，不能称性能不变或支持。

#### 阶段 5 实测记录（2026-12-14，RTX 5070 Ti 16 GB / Windows 11 / CUDA 13.3 / 120a）

测试构建为 `build-hyv3-120a-vs2022`，权重为 `models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`。原始数据在 `profiles/bench/hyv3/` 和 `profiles/bench/hyv3/real/`。

**8 路合成负载与同机 llama.cpp**（NInfer 列是 20:16 前构建；llama.cpp build 12973，q8_0 KV，同池 24576）：

| 指标 | NInfer INT8 + Graph | llama.cpp q8_0 |
|---|---:|---:|
| 8 路 × 64 token：输出 | 440 tok/s | 428–460 tok/s |
| 8 路 × 64 token：decode | 460 tok/s | 497–560 tok/s |
| 1 路 × 64：decode | 140 tok/s | 145–148 tok/s |
| 4K prompt TTFT | 575–585 ms | 633–745 ms |
| 20K prompt TTFT | 3.91 s | 4.24 s |
| 峰值 VRAM | 14,405 MiB | 13,755 MiB |

**12 路真实录制负载**（`hymt3/logs/workload_20261210.jsonl`，24 请求，34,499 prompt tokens，约 16.7K completion，max 1024，temperature 0）：

| 配置 | aggregate decode | aggregate total | wall | TTFT p95 |
|---|---:|---:|---:|---:|
| NInfer 24576，vector 改动前 | 324 tok/s | 997 tok/s | 51.27 s | 15.64 s |
| NInfer 24576，vector 改动后 | 411 tok/s | 1269 tok/s | 40.24 s | 11.44 s |
| NInfer 32768，vector 改动后 | 472 tok/s | 1454 tok/s | 35.14 s | 2.29 s |
| SGLang 24576，三次 | 566–568 tok/s | 1734–1737 tok/s | 29.49–29.54 s | 2.41–2.54 s |

SGLang 为同一张卡上通过 WSL 启动的生产栈，条件为 `fp8_e4m3` KV、`max_total_tokens=24576`、`max_running_requests=12`、`SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0`，并有一条已接受的结构质量例外。24576 同池比较时 NInfer 411/568≈72%；NInfer 32768 池时 472/568≈83%。SGLang 16 路没有提高吞吐（569 tok/s），TTFT p95 升到 10.93 s。

**其它单变量**：CUDA Graph（INT8、8 路）decode 460 vs 395，单路 140 vs 96；BF16 vs INT8（Graph、20480、chunk 1024）8 路 473 vs 460、单路 151 vs 142，峰值 VRAM 14,971 vs 14,239 MiB；prefill chunk 512/1024/2048 的 8 路 decode 约 431–440/460/460；device/host8192/host4096/disk 的 8 路 decode 约 240/132–197/67–90/67–111，峰值 VRAM 14.3/12.5/8.4/12.5 GiB；INT8 24576 池 KV 1188 MiB、剩余 907 MiB，32768 池 KV 1584 MiB、剩余 511 MiB。

**中断点**：`experts.cpp` 的阈值 `kMaxVectorColumns(8)`→`16`、chunk `8`→`2` 已在 20:17 构建生效，12 路 324→411 tok/s；nsys 总 kernel 时间 1902→918 ms，`moe_mul_mat_q` 的 61% 变为 `moe_kernel`+`moe_rows_kernel` 的 53.7%。`ggml_bridge_compact.cuh` 与 `ggml_bridge.cu` 已接入，但 20:29 启动的构建在编译 `ggml_bridge.cu` 时中断，没有生成新 exe。微基准显示 compact 内核在 12-token 下比现有内核快 37%–45%（IQ2/IQ3_S/Q4_K），输出逐字节一致；端到端收益待测。

### 阶段 6：文档与交付

更新当前唯一权威文档：HYV3 模型指南、转换说明、Windows 启动配置、CLI help/服务能力说明、性能基线和测试命令。删除过时 Flint-based 提案和与最终行为冲突的假设。记录目标设备、工具链、命令/负载摘要、正负结果和未能验证事项。

### 阶段 6 完成后的最终实测（2026-12-15）

当前构建（`f2f49207c`，分支 `hymt3`，基于 `master dd39eebaf`）的收尾结果，详细数据在 `docs/hyv3.md` 和 `profiles/bench/hyv3/`：

- **8/1 路合成**：8×64 输出 543–556 tok/s、decode 579–597、TTFT p95 222–239 ms；1×64 decode 149.6–149.9；4K TTFT 571–586 ms；20K TTFT 3.87 s；峰值 VRAM 14,346 MiB、commit 36,522 MiB、pagefile 578 MiB。同机 llama.cpp 为 8 路 decode 535–568、输出 468–473、1 路 156.0–158.4、4K TTFT 628–707 ms、20K 4.21 s、VRAM 13,696 MiB。
- **12 路真实负载**：compact 关闭 419.26 decode / 1,290.92 total / 39.58 s / p95 8.96 s；compact 开启 488–489 / 1,504–1,507 / 33.9–34.0 s / p95 9.19–9.34 s（+16.6%）。28672 池 549.32 / 1,692.75 / 30.17 s / p95 3.34 s；32768 池 550–561 / 1,695–1,731 / 29.5–30.1 s / p95 3.26–3.31 s；SGLang 12 路 566–572 / 1,734–1,753 / 29.2–29.5 s / p95 2.36–2.54 s。
- **12 路最佳配置**：`--kv-capacity auto --kv-headroom-mib 512` 在本机自动选到 31,232 tokens（488 pages，free 587 MiB），555.16 decode / 1,709.54 total / 29.89 s / p95 2.86 s / VRAM 15,053 MiB，peak active 12，peak occupied 483/488 pages。
- **16 路**：24576 池 493.72 decode（pool 限制，peak active 10），32768 池 565.44（peak active 13，p95 11.60 s）；提高并发不再增加吞吐。
- **BF16**：12 路 24576 池 392.66 decode（free 85 MiB，prompt chunk 自动 256），20480 池 478.17（free 175 MiB，chunk 2048，peak active 8）；12 路下 BF16 均低于 INT8。
- **Graph**：当前构建 8 路 graph on 579–597 vs `--no-cuda-graph` 474–478；1 路 149.6–149.9 vs 96.6–97.9。graph 已是主要路径。
- **compact 单路**：compact on 149.6–149.9 vs 预 compact `hyv3-vec2` 141.9–144.0，单路也有 +5.5%。
- **prefill chunk**：12 路 32768 池 chunk 1024 为 533.7 decode / p95 5.08 s，低于 chunk 2048 的 549–561 / 3.26–3.34 s；2048 是实测最优。
- **容量**：INT8 24576/28672/32768/auto31232 的 KV 分别为 1188/1386/1584/1509.8 MiB，free 907/709/511/587 MiB；BF16 20480/24576 为 1920/2304 MiB，free 175/85 MiB。8×20K 在 16 GB 上不可达。
- **质量**：INT8 8 条与旧构建逐字相同，logprob 最大差 0.0，6 条与 llama.cpp 逐字相同；BF16 第 2 条变为“火车七点钟发车。”；当前 BF16 24576 的 5120-token 探针两次为“苹果”，旧 20480 的“最后一个词：苹果”未复现但未解释；50 条长文 50/50 stop，与旧 SGLang IQ2 仅 1/50 文本哈希相同。

### 阶段 7：后续性能方向（2026-12-15 分析，非当前交付）

以下按收益/成本排序，均以当前构建和同机测量为前提；“预期”是待验证估计，不是已实现结果。

1. **12 路默认池（P0，无代码）**：采用 `--kv-capacity auto --kv-headroom-mib 512`，本机 31,232 tokens，实测 555 tok/s vs 24576 的 488–489（约 +13%），free 587 MiB。显式 28672/32768 等价；8 路保留 24576。再叠加 `--decode-rounds-per-prefill 1`，12 路实测 561.25/561.39 tok/s、TTFT p95 2.30/2.38 s（默认 32 轮的 555.16 tok/s、2.86 s）；8 路 480.28 vs 477.8 tok/s、p95 1.67 vs 2.37 s；10 路 516.91 tok/s、p95 1.97 s。
2. **共享专家/Block0 BF16 GEMV（P1）**：compact 前 profile 中 `bf16_general_gemv_kernel<9,float>` 占 98/918 ms（10.7%），有效带宽约 250 GB/s；共享专家 47 层 + Block 0 每层 3 个 BF16 矩阵。可试两/四 warp 一行、小 M tensor-core tile、融合 gate/up；目标 1.5–2×，预期端到端 +3–5%，同时改善 1 路。必须覆盖所有使用该公共 Op 的 family。
3. **路由 MoE 二轮（P1）**：compact 已覆盖真实形状并逐字节一致；按 IQ2_S/IQ3_S/Q4_K 分类型调 T/W/R，融合 SwiGLU+quantize，减少 middle 往返；预期 +2–5%。
4. **Prefill/TTFT（P2）**：4K/20K 已优于 llama.cpp。`--decode-rounds-per-prefill 1` 后 12 路 p95 2.30–2.38 s，已与 SGLang 的 2.36–2.54 s 相当；chunk 1024 更差（533.7 tok/s、p95 5.08 s），2048 已最优。SGLang 的 `max_prefill_tokens=16384` 总预算与 NInfer 的 `prefill_chunk=2048` 总预算不同，但当前 1.4K prompt 工作负载下 NInfer 每趟约装一条、TTFT 已持平，说明这项不是当前瓶颈；若未来出现大量中等长度 prompt，可把“单请求 chunk”和“单趟总预算”拆开，先试 4096 总预算并重算 workspace/VRAM。
5. **Prefix cache（P2）**：24 条请求的 system prompt 完全相同（110 字符，约 7% prompt token，每请求约 2 个 page）；HYV3 目前 `no prefix retention`、context cache root only。接入公共 prefix/COW 可降 TTFT 并缓解 24576 池准入，工作量中等。
6. **可选 artifact 量化（P2）**：`text/output_head` 是 BF16 120,832×2,048（约 495 MiB；原文档 FP32 已修正），Q8_0 约省 230 MiB；47 层共享专家 BF16 约 0.4–0.45 GiB，Q8 约省 0.2 GiB。可换更大池/headroom、改善 1 路，但必须作为可选变体并单独跑 8/50 条质量集，不能改变默认 lossless 产物。
7. **FP8 E4M3 KV（P3）**：现有 `Fp8E4M3Row256` 只支持 head_dim 256；HYV3 D128 只接受 BF16/INT8，`d128_attention.cu` 只有 `Int8` 分支，INT8 先 dequant 为 half 再做 `mma_f16`。单换 FP8 KV 只省约 1.5% 字节，且仍需转 half，预计 <2–3%；若做应做成 FP8 Q/KV + Blackwell FP8 MMA 的完整 attention，预期 attention kernel 降 20–40%，端到端约 +2–4%，工作量高、需独立 oracle 和全 D128 调用方覆盖。
8. **不建议**：单纯加大 `--max-concurrency`（16 路无收益）、speculative/ngram（本 artifact 无 MTP/drafter，翻译任务上下文复用低）、host/disk 专家（本卡显存可容纳 device，host/disk 只是内存回退）。

优先顺序：先吃第 1 项的 13%，再做第 2/3 项 kernel 优化；第 4–6 项按生产需求；FP8 留到 attention 占比更高的长上下文场景再评估。

### 阶段 7.1：SGLang 调度对照（2026-12-15 分析）

本次对照读取 WSL 生产栈的 SGLang 1.0.0 源码与启动脚本（只读）：`max-running-requests=12`、`max-total-tokens=24576`、`chunked-prefill-size=2048`、`max_prefill_tokens` 默认 16384、`schedule-conservativeness=0.7`、`SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=1024`、`stream-interval=16`、默认 `schedule-policy=fcfs`、radix cache 开启但本 workload `cache_hit_pct=0`。NInfer HYV3 为 FIFO pending、完整 frontier 预留（prompt + 整个 max_tokens）、`prefill_chunk` 同时是单请求 chunk 和单趟总预算（2048）、默认 `decode_rounds_per_prefill=prefill_chunk/64=32`、无 prefix retention、无主动抢占。

**值得学的三点**：

1. **输出预算与准入解耦**：SGLang 按 `min(max_tokens, 1024) × new_token_ratio` 估计 KV，并可在压力下 retract/recompute；HYV3 按完整 `max_tokens` 预留且不能抢占。按本 workload 平均 prompt 1,437 tokens 和 auto 31,232 tokens 计算，12×1024 输出约 29.5K 可容纳；12×2048 约 41.8K 只能容纳 8 路；12×4096 约 66K 只能容纳 5 路。实际翻译输出平均约 690 tokens，客户端发 4096 的通用默认值会无谓地把并发从 12 降到 5。短期用网关强制 `max_tokens=1024` 或省略 limit（省略时 HYV3 的 `concurrent_output_budget` 约为 pool/12 − prompt ≈ 1.1K）；中期给 HYV3 接 `--kv-lease-growth` 式“prompt + 1024 窗口，decode 边界扩展”，不能扩展时以 length 结束或重排队。
2. **prefill-first / 减少 decode 轮次**：SGLang 的 `get_next_batch_to_run` 有新 prefill 就优先跑；NInfer 默认每个 prefill 前跑 32 个 decode 轮。实测 `--decode-rounds-per-prefill 1` 把 12 路从 555.16/2.86 s 提到 561.25–561.39/2.30–2.38 s，8 路 p95 从 2.37 降到 1.67 s，已基本抹平与 SGLang 的 TTFT 差距。这是当前最便宜、最确定的一项。
3. **单请求 chunk 与单趟 prefill 总预算分离**：SGLang 是“每请求 chunk 2048，单批最多 16384”，NInfer 是“单请求和单趟合计都是 2048”。当前 1.4K prompt 下 NInfer 每趟约 1 条，SGLang 可 11 条/趟；但实测 NInfer dr1 的 TTFT 已与 SGLang 持平，说明 GPU 计算而非 launch 次数是主因，不值得为当前 workload 做 16K 大改。若未来请求更碎或更短，可先试 4096 总预算，确认 workspace/VRAM 后再评估 8192。

**不值得学的四点**：radix/prefix cache（本 workload 命中率 0%，只有固定 system prompt 约 7% token，收益小）；priority/preemption（会引入重算和尾延迟，HYV3 的完整预留反而给出更稳定的 p95）；更高并发（16 路实测 565 vs 12 路 561，SGLang 16 路也只有 569，已到带宽平台）；复杂调度策略（SGLang 此部署就是 fcfs，真正起作用的是准入估计和 prefill 优先级，不是 LPM）。

结论：当前 12 路 SGLang 571 vs NInfer dr1 561（约 1.8%）主要是 kernel/带宽差，不是调度差；调度侧先落 `decode-rounds-per-prefill=1`，再按生产需要做输出预算/lease growth，prefill 总预算和 prefix cache 都排在后面。

## 6. 正确性与性能验收矩阵

| 维度 | 最低证据 |
|---|---|
| Artifact 转换 | 源 tensor 到 artifact 绑定的完整清单；IQ2 block/scale 保真；无未解释遗漏 |
| HYV3 数学 | attention、RoPE/QK norm、MoE router、专家和 logits 的独立 oracle 对照 |
| KV | 64-token 页边界、跨页 append、读取、truncate、释放；至少长上下文实际运行 |
| 多并发 | 两路以上不同长度请求；目标 8 路负载；准入、排队、取消、回收统计 |
| Windows | 原生 build + 原生 GPU 推理；标注实际 MSVC/CUDA/driver/GPU/WDDM |
| 稳定性 | 目标负载运行无 OOM、hang、错乱输出；说明运行时长和请求数 |
| 性能 | 与同机 llama.cpp 或现有服务对比，描述完整 workload 和所有主要 metrics |
| 质量 | 同权重对齐检查；若 KV 有损或参考版本不同，分开呈现质量结果 |
| 维护 | shared Op 的所有调用家族与平台纳入验证；专属数学留在 HYV3 实现 |

不得把旧 SGLang 的吞吐数字直接作为 NInfer 的验收结果。hymt3 的 IQ2 部署在 2026-12-13 有 12 路、24,576 pooled tokens、约 568 aggregate decode tok/s 等生产证据，同时明确关闭了一项路由边界运行时校验且存在一条已接受的结构质量例外。可用作复现实验线索，引用时必须同时披露这些条件。对应材料见 [Stage 7 IQ2 部署报告](</<wsl-home>\hymt3\reports\stage7\stage7_deploy_report_2026-12-13.md>)、[HYV3 IQ2 适配方案](</<wsl-home>\hymt3\docs\adaptation\GGUF_IQ2_ADAPTATION_PLAN.md>) 和 [HyMT3 工作区索引](</<wsl-home>\hymt3\INDEX.md>)。

## 7. Windows 与模型专属风险

| 风险 | 处理方式 |
|---|---|
| HYV3 量化 KV / head_dim 组合不在 paged consumer 支持范围 | 阶段 0 查清；需要时扩展公共 consumer，并对所有相关家族做 oracle 与平台覆盖 |
| GGUF 类型已支持但 loader/recipe 不支持对应 tensor 语义 | 分开诊断 codec、binding、materialization；保留 stored representation |
| WDDM pinned memory 限制 host expert cache 与 KV host tier | 用主机可锁 budget 和 commit limit 实测；记录实际 pinned bytes 与回退路径 |
| host/disk expert 在 Windows 上使 CUDA Graph hang 或没有收益 | eager 为首个稳定路径；graph 单独 A/B，不提前承诺默认开启 |
| 8×20K 满载超过 16 GB | 启动准入按池容量保证；显式给出排队或配置回退，不伪称物理池可覆盖超额请求 |
| IQ2 quality 与 SGLang 输出存在随机或版本差异 | 固定 tokenizer/template、采样和参考版本；以 logits/token 对照及质量集分层解释 |
| 旧计划中的工具链细节已变化 | 执行时实查；不因本地假设擅自改仓库全局 AGENTS.md 或 Windows 支持声明 |
| 当前 repo 文档提及“没有 Windows test host”与用户环境存在差异 | 仅在本次实测完成后更新事实文档；不把个体主机误写为 CI 覆盖 |

## 8. 实施约束

- 用户明确授权按本计划实现并适时提交，不创建 Issue。该授权覆盖本计划列明的 HYV3 接入和必要共享 KV 扩展。
- 先复用代码和证据，再增加测试。测试应保护可观察行为、数学语义、资源合同和真实边界，不为覆盖率或私有文件结构写镜像测试。
- 通用机制变更遵守项目的 every-family/every-platform 规则。若 HYV3 专属路径不支持某平台或 KV profile，需在产品文档中准确说明原因。
- 不修改用户的 SGLang 部署目录、启动脚本、生产服务或模型文件。它们仅作为只读参考，除非之后任务明确要求修改。
- 用户已明确要求在适当阶段创建 commit。提交仅包含本计划相关的已审查改动。
- 不把“全上卡”设为必要条件。目标是高效完成多并发服务，同时使用稳定且可解释的专家驻留与 KV 配置。

## 9. 下一会话启动清单

按此顺序执行，不从旧计划的 Flint 改造 WBS 开始：

1. 读取本文件、仓库 `AGENTS.md`、`CONTRIBUTING.md` 的 engineering-rules、`docs/hyv3.md` 和第 2 节所列三份架构文档。
2. 检查 `git status` 与构建现场，不覆盖未提交改动；确认 `AGENTS.md`、`ggml_bridge.cu` 和文档仍是 LF（编辑工具可能写回 CRLF，提交前用 `git diff --stat` 排除整文件行尾差异）。
3. 读取 `profiles/bench/hyv3/` 的最新基准、`profiles/bench/hyv3/real/` 的 12 路对照和 `profiles/bench/hyv3/build-compact.log`。
4. 构建 `build-hyv3-120a-vs2022` 的 `ninfer-serve`，跑 HYV3/D128/INT8-G64 相关 CTest，再跑 1/8/12 路与固定质量集。
5. 验证 compact 内核后，将它和 `experts.cpp` 的 vector 路径改动按可审查闭环提交；不提交 `.codebase-memory/`。
6. 完成阶段 5 剩余对照（SGLang 8 路、NInfer 16 路、BF16 12 路、池容量扫描），再写阶段 6 文档。

### 恢复点（2026-12-15 06:50）

- **代码**：分支 `hymt3`，HEAD `c11ae0d45`，基于 `master dd39eebaf`。本轮新增 8 个提交：`2ec5bd541` vector 路径阈值 16/chunk 2、`4e54ec505` compact expert kernel + 测试 + `/bigobj`、`8e3ace098` 合成负载基准脚本、`957bcb628` 文档与运行配置、`f2f49207c` 当前 graph 收益与 output head BF16 更正、`4da426059` auto pool/chunk/kernel budget 实测记录、`53ba898e5` prefill 调度 A/B 与 output budget 实测记录、`c11ae0d45` SGLang 调度对照与 burst 建议。此前 7 个提交不变。
- **工作区**：仅 `AGENTS.md` 的本地 Windows 路径说明仍未提交；`.codebase-memory/` 是本地索引，不提交。其余 HYV3 代码、测试、文档、`bench/models/hyv3/serve.py` 与 `configs/hyv3-iq2.ini` 均已提交。
- **compact 构建**：`ggml_bridge.cu` 加入 compact kernel 后触发 MSVC C1128（对象节数超限），在 `sources.cmake` 对该翻译单元加 `-Xcompiler=/bigobj` 修复；`ninfer-serve` 与 `ninfer_tests` 均构建成功。
- **正确性**：`ctest -R "hyv3|kv_int8_d128|softmax_attention_d128_int8"` 8/8 通过（真实 artifact、真实 Engine 均运行）；新增 `ninfer_linear_gguf_moe_compact_test` 在 IQ2_S 768×2048 gate/up、IQ3_S/Q4_K 2048×768 down、chunk 1/2、非整除 expert 访问下与通用 vector kernel 逐字节一致（73728/24576/2048 值全 0 差异），并与 CPU 标量 oracle 一致；compute-sanitizer racecheck/synccheck 均 0 错误。INT8 8 条固定翻译与旧构建逐字相同，全部 logprob 最大差 0.0。
- **8/1 路合成（当前构建，INT8+Graph，24576 池）**：8×64 输出 543–556 tok/s、decode 579–597 tok/s、TTFT p95 222–239 ms；1×64 decode 149.6–149.9；4K TTFT 571–586 ms；20K TTFT 3.87 s；峰值 VRAM 14,346 MiB、commit 36,522 MiB、pagefile 578 MiB。同机 llama.cpp 当前复测：8 路 decode 535–568、输出 468–473、1 路 156.0–158.4、4K TTFT 628–707 ms、20K 4.21 s、VRAM 13,696 MiB。
- **12 路真实负载（24576 池）**：compact 关闭（`hyv3-vec2.exe`）419.26 decode / 1,290.92 total / 39.58 s / p95 8.96 s；compact 开启 488–489 decode / 1,504–1,507 total / 33.9–34.0 s / p95 9.19–9.34 s，端到端 +16.6%，commit 峰值 37,515 MiB、pagefile 591 MiB。
- **池与并发**：28672 池 549.32 decode / 1,692.75 total / p95 3.34 s；32768 池 561.48 与 549.70 decode / 1,731.28 与 1,695.21 total / p95 3.26–3.31 s / VRAM 15,093 MiB / commit 38,686 MiB；所有 12 路请求可同时 fit。16 路 24576 为 493.72（受池限制，peak active 10），16 路 32768 为 565.44（peak active 13，p95 11.60 s），提高 concurrency 不提高吞吐。
- **SGLang 同口径**：8 路真实负载 401.98 decode / 1,228.77 total / 41.73 s / p95 1.72 s；12 路 571.59 decode / 1,752.53 total / 29.21 s / p95 2.36 s（此前三次 565.82–567.86）。条件仍为 `fp8_e4m3` KV、24576 池、`max_running_requests=12`、`SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0` 和一条已接受的结构质量例外。NInfer 8 路同负载 477.8 decode / 1,469.12 total / p95 2.37 s；12 路 32768 池约为 SGLang 12 路的 96–98%。
- **BF16 12 路**：24576 池 392.66 decode / 1,212.91 total / p95 11.61 s / VRAM 15,519 MiB（free 85 MiB，预填充自动降到 256）；20480 池 478.17 / 1,474.63 / p95 11.40 s / VRAM 15,429 MiB（free 175 MiB，预填充 2048，peak active 8）。
- **质量**：INT8 8 条与旧构建逐字相同，6 条与 llama.cpp 相同，2 条为既有的近义差异（火车七点发车 vs 火车七点开；Today, our business hours vs Today's business hours）。BF16 的 8 条中第 2 条变为“火车七点钟发车。”（与 INT8 不同）；5120-token last-word 探针在当前 BF16 24576 配置两次均为“苹果”，旧 20480 配置的“最后一个词：苹果”未复现，原因仍未解释。50 条长文质量集 50/50 stop，190 s；与旧 SGLang IQ2 记录仅 1/50 文本哈希相同，属引擎间措辞差异，未做逐句语义裁定。
- **容量**：INT8 24576/28672/32768 池 KV 1188/1386/1584 MiB，free 907/709/511 MiB；BF16 20480/24576 池 KV 1920/2304 MiB，free 175/85 MiB。8×20K 在 16 GB 上不可达。
- **文档**：`docs/hyv3.md` 已按当前构建重写性能、内存、质量和“未验证项”；`configs/hyv3-iq2.ini` 已写入 24576/28672/32768 与 BF16 的实测取舍。
- **后续可选**：重测 CUDA Graph on/off、prompt chunk、host/disk residency；对 50 条质量集做人工语义裁定；解释 BF16 20480 配置的 last-word 差异；如需 12 路生产默认，选择 `--kv-capacity auto --kv-headroom-mib 512`（本机 31,232 tokens、free 587 MiB）或显式 28672/32768。2026-12-15 的完整性能方向、kernel 预算和 FP8 评估见“阶段 7：后续性能方向”。
- **验收口径**（不变）：数学使用项目 Op oracle，精确重排逐字节、驻留与 Graph 在相同形状下逐 token 和 logprob 比较。跨引擎用 8 条固定多语言样例，逐条公布不一致并核对相同前缀下的首处分歧，不能把近义句算作逐字对齐。服务要求无请求失败、OOM 或挂起，结束后页及 reservation 归零。单路、8 路在同一权重、相同请求与目标长度下用非重复标记、预热、至少三批测量，区分端到端输出、总 token 和去首 token 的解码速率，另报告 TTFT 和流式可见片段间隔。

## 10. 参考资料

- NInfer 架构：[Engine architecture](<repo>/docs/maintainer/engine-architecture.md)、[Paged KV](<repo>/docs/maintainer/paged-kv-cache.md)、[资源调度](<repo>/docs/maintainer/resource-scheduling-and-context-cache.md)
- NInfer 平台：[Windows build](<repo>/docs/build-windows.md)、[Op development](<repo>/docs/maintainer/op-development.md)、[Serving](<repo>/docs/serving.md)
- HyMT3 部署：[工作区索引](</<wsl-home>\hymt3\INDEX.md>)、[IQ2 适配计划](</<wsl-home>\hymt3\docs\adaptation\GGUF_IQ2_ADAPTATION_PLAN.md>)、[IQ2 工作日志](</<wsl-home>\hymt3\docs\adaptation\GGUF_IQ2_WORKLOG.md>)、[生产部署报告](</<wsl-home>\hymt3\reports\stage7\stage7_deploy_report_2026-12-13.md>)
- 本轮实测：`profiles/bench/hyv3/final-*.{json,txt,log}`（8 路与 llama.cpp）、`profiles/bench/hyv3/real/`（12 路真实负载、SGLang 对照、微基准和 nsys）、`profiles/bench/hyv3/build-compact.log`（中断的构建）
- NInfer 本地目标权重：<workspace>\llama-master\llamacpp-cuda-sm120\model\Hy-MT3-30B-A3B-IQ2.gguf


