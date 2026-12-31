# llama.cpp CLI 参数差异：e707790c7 → 40fe9164f

面向路线：**单卡 + MoE 专家下沉（host experts）+ 专家缓存（MoE cache）**。
只读分析，未修改源码、未运行模型/服务。

## 0. 元信息与取证方法

| 项 | 值 |
|---|---|
| 源码目录 | `<llama.cpp-repo>`（本笔记在该仓库之外） |
| HEAD | `40fe9164f`（`git log --oneline -1`） |
| `git describe` | `b12679-20-g40fe9164f` |
| 对比基线 | `e707790c7`（build 11677，2026-10-15，“sycl: support reordered Q8_0 MoE weights (#29337)”） |
| 区间提交数 | `git rev-list --count e707790c7..HEAD` = **1022** |
| arg.cpp 改动量 | `git diff --stat e707790c7..HEAD -- common/arg.cpp` → **170 insertions, 112 deletions**（整段 diff 626 行） |
| 方法 | ① 用 `git show <rev>:common/arg.cpp` 提取两版 `"--xxx"` 名称集合并 `comm` 求差；② 逐 hunk 读 `git diff`；③ 语义一律回到 HEAD 源码实现（`common/*.cpp/h`、`src/*.cpp`、`src/models/hy-v3.cpp`）交叉验证，不依赖 help 文案 |

本窗口 `common/arg.cpp` 的改动只有三类：**新增 11 个长参数**、**删除 1 个参数**、**若干既有参数的校验/文案微调**。第 2 节列出的 11 个“重点参数”里，除 `--moe-cache-cpu-share` 外都在基线已存在，且其 arg.cpp 定义块在本窗口**未被改动**（diff 无对应 hunk）。

---

## 1. 参数增删表

### 1.1 新增参数（11 个）

名称集合差（`comm -23 HEAD BASE`）给出的全部新增项，按类别分组：

#### 专家缓存（1）

| 参数 | 默认值 | 一句话作用 | 证据 |
|---|---|---|---|
| `--moe-cache-cpu-share` `F` | `0.00`（`common.h:620` `float = 0.0f`） | 缓存槽填满后，按该比例把 MoE 缓存 miss 改由 CPU 用 host 专家计算，其余仍上传 GPU | 定义 `arg.cpp:2761-2771`；env `LLAMA_ARG_MOE_CACHE_CPU_SHARE` |

#### 加载方式（1，互为别名）

| 参数 | 默认值 | 一句话作用 | 证据 |
|---|---|---|---|
| `--ple` / `--shard` `FNAME,...` | 空（`common.h:316` `std::vector<std::string> shards`） | 给模型追加 GGUF 分片（逗号分隔、可重复给），路径可在任意盘；`--ple` 与 `--shard` 完全等价 | 定义 `arg.cpp:3039-3049`；env `LLAMA_ARG_SHARD` |

#### 服务端（6）

| 参数 | 默认值 | 一句话作用 | 证据 |
|---|---|---|---|
| `--models-memory-margin` `N` | `0`（= 不做内存核算，`common.h:726`） | router 模式每个设备预留的 MiB，装不下新模型时按 LRU 卸载旧模型 | `arg.cpp:3718-3726` |
| `--allow-unauthenticated-tools` | 关（`common.h:716 false`） | 允许在非 loopback 地址上、无 API key 时启用 tools/MCP/MCP proxy | `arg.cpp:3458-3465` |
| `--ui-mcp-proxy-allow-private-urls` | 关（`common.h:705 false`） | 允许 MCP CORS proxy 访问 localhost/内网地址（默认只允许公网） | `arg.cpp:3429-3437` |
| `--media-allow-private-urls` | 关（`common.h:734 false`） | 允许 `image_url` 等媒体 URL 指向本地/私有地址 | `arg.cpp:3690-3697` |
| `--connect` | 关（`common.h:668 false`） | （实验）用 llama-connect 给 server 开 P2P 隧道 | `arg.cpp:3505-3512` |
| `--connect-code` `CODE` | 空，每次运行自动生成（`common.h:669`） | 手工指定 `--connect` 的 40 字符码；去掉 `-`/空格后长度必须正好 40，否则抛错 | `arg.cpp:3512-3527` |

#### 其他（2，TTS）

| 参数 | 默认值 | 一句话作用 | 证据 |
|---|---|---|---|
| `--tts-voice` `VOICE` | `""`（`common.h:798`） | TTS 音色（模型相关）；同时开放给 server 例子 | `arg.cpp:4522-4529` |
| `--tts-speaker-text` `TEXT` | `""`（`common.h:800`） | `--tts-speaker-file` 对应的文本转写，供需要它做音色克隆的模型 | `arg.cpp:4537-4545` |

### 1.2 删除参数（1 个）

| 参数 | 类别 | 基线位置 | 说明 |
|---|---|---|---|
| `-dt` / `--defrag-thold` `N` | KV 与注意力 | `git show e707790c7:common/arg.cpp` 行 2537-2543 | 基线里已是 DEPRECATED 空实现（只打 `--defrag-thold is deprecated` 警告），HEAD 整块删除。**新版传该参数会直接被判为未知参数**，需从脚本里移除 |

### 1.3 既有参数的行为变化（名称不变，语义/校验变了）

| 参数 | 变化 | 证据 |
|---|---|---|
| `--spec-type` | 允许值 11 → **13**：新增 `draft-dflash2`、`draft-lilicorr`（enum 同步加两项） | `common.h:183-184`；`speculative.cpp:79-80`、`2811-2812`；`static_assert(...COUNT == 13)` 在 `speculative.cpp:3209` |
| `-ctk` / `-ctv` | KV 缓存可选类型新增 `f8_e4m3` | `arg.cpp:281-292`（`kv_cache_types` 加入 `GGML_TYPE_F8_E4M3`，行 285） |
| `-ts` / `--tensor-split` | 设备数上界判断 `>=` 改为 `>`：现在允许**正好** `llama_max_devices()` 项（原来会误报 “got N input configs”） | `arg.cpp:2836-2839`；diff `@@ -2851,7 +2833,7 @@` |
| `-fitt` / `--fit-target` | 同上，`>=` → `>` | `arg.cpp:2902-2905` |
| `--ignore-eos` | 与 `--grammar` / `--json-schema` 同时使用现在**直接报错**（原来静默） | `arg.cpp:915-917` |
| `--cors-origins` | 特殊值 `localhost` 的语义从“反射 Origin 头”改为“只允许同源请求（如内置 UI）” | `arg.cpp:3364-3370` |
| `--ui-mcp-proxy` | 默认拒绝 local/private 目标地址（需新开关放行）；启用时会把 `--cors-origins` 默认收敛到 `localhost` | `arg.cpp:3421-3427`、`arg.cpp:957-961` |
| `--ui` / `--webui` | 文案改为 “Llama Chat, the built-in chat app”（行为不变） | `arg.cpp:3497-3505` |
| `--tts-lang` | 例子范围加上 `LLAMA_EXAMPLE_SERVER`，server 现在也认 | `arg.cpp:4514-4521` |
| （错误文案） | 缺模型时提示从 `--model is required` 改为 `--model or -hf is required` | `arg.cpp:936` |

> 与 MoE 路线相关、但**不在 arg.cpp** 的实现改动（本窗口内）：`src/llama-moe-cache.cpp` **545 行**、`.h` 44 行、`src/llama-context.cpp` **863 行**。`--moe-cache-cpu-share` 的整条 CPU 分担路径、slot map / cpu_map / `n_zero` 零槽机制都在这次重写里加入。

---

## 2. 重点参数的确切语义（以 HEAD 实现为准）

### 2.1 `-cmoe` / `--cpu-moe` — 基线已存在，arg.cpp 未改

- 定义：`arg.cpp:2734-2740`。不解析参数值，只往 `params.tensor_buft_overrides` 推**一条**规则：`{ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() }`（`common.h:1292`、`1300-1302`）。
- 加载期生效：`src/llama-model-loader.cpp:1330-1355` 对每个张量名字按**给定顺序**做 `std::regex_search`，命中即 `break`（1352），所以**先给的规则优先**。
- 关键细节（help 文本没写）：命中后若目标是 CPU buffer type，并不是字面塞进普通 CPU buffer，而是走 `select_weight_buft(..., buft_list_cpu)` 在 CPU/extra buft 列表里挑最合适的（`llama-model-loader.cpp:1335-1343`）。同时**只在 mmap 生效时**打一次警告：`tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance`（1338-1343）。
- 结果：全模型所有 `ffn_*_exps`（含 `_chexps`）张量进 host。

### 2.2 `-ncmoe` / `--n-cpu-moe N` — 基线已存在，arg.cpp 未改

- 定义：`arg.cpp:2741-2750`；`N < 0` 抛 `invalid value`。
- 行为：`llm_add_n_cpu_ffn_overrides(N, LLM_FFN_EXPS_REGEX, ...)`（`common.h:1304-1311`）会生成 N 条规则 `blk.0…blk.(N-1)` + 专家正则，因此只把**前 N 层**的专家张量下沉；其余层专家仍按正常放置（GPU）。
- 因为规则是逐层正则、命中即止，`-ncmoe` 与 `-ot`、`-cmoe` 是同一个列表，**顺序即优先级**。
- 注意：`-ncmoe` 只按 `blk.<i>` 前缀逐层下沉，**不会**自动跳过 dense 层——若某层没有 `ffn_*_exps` 张量，该条规则空转（dense FFN 用 `-ncffn/--n-cpu-ffn` 管，`arg.cpp:2772-2782`）。

### 2.3 `--moe-cache-mib N` — 基线已存在，arg.cpp 未改；**实现被大幅重写**

- 定义：`arg.cpp:2751-2760`，`N<0` 抛错，存成字节；默认 `0`（`common.h:619`）。
- 创建：`src/llama-context.cpp:618-620`（`cparams.moe_cache_size > 0` 时 `llama_moe_cache(...)`），参数含 `moe_cache_cpu_share`。
- 硬性条件（`src/llama-moe-cache.cpp:412-421`）：
  - 必须有 GPU backend，否则 `throw "MoE cache requires a GPU backend"`（413）；
  - `split_mode` 不能是 **tensor 并行**，否则 `throw "MoE cache does not support tensor parallelism"`（416）；
  - 必须是 MoE 模型（`n_expert != 0 && n_expert_used != 0`），否则 throw（419）。
- 只缓存“**整层专家都在 host 内存**”的层：`llama_moe_cache_is_host_weight()` 要求 tensor 有 buffer、usage = `WEIGHTS`、且 `ggml_backend_buffer_is_host()`（`llama-moe-cache.cpp:313-317`），逐层判断在 425-427；一层里只要有一个专家张量不在 host 就整层跳过。全都没有则 warn `no layer has all of its experts in host memory, MoE cache is disabled`（447）。
- 预算分配：按 `tensor_split`，全 0 时按空闲显存比例切给“持有 host 专家的设备”（`llama-moe-cache.cpp:463-505` 区域）；每层另加 1 个 slot 余量（CUDA MMQ 可能越界读最后一个 expert，alloc 见 455-461，注释在 451-453 附近）。
- 与 `pipeline_parallel` 互斥：`llama-context.cpp:583-590` 条件里显式加了 `cparams.moe_cache_size == 0`（注释 “not supported by the MoE cache”）。

### 2.4 `--moe-cache-cpu-share F` — **基线 e707790c7 不存在（本窗口新增）**

- 定义：`arg.cpp:2761-2771`；默认 `0.00`；env `LLAMA_ARG_MOE_CACHE_CPU_SHARE`。
- 参数传递链：`common/common.cpp:1780` → `llama_context_params.moe_cache_cpu_share` → `src/llama-context.cpp:379` → 缓存构造 `619`。
- 语义（`src/llama-moe-cache.cpp`）：
  - 构造函数里再 `std::clamp(cpu_share, 0.0f, 1.0f)`（403），并量化为 1/65536 整数 `cpu_share_q = lround(cpu_share*65536)`（494）——“便于模拟器复现舍入”。
  - **只在缓存已满时生效**：`share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;`（813）。未满时 miss 一律上传 GPU。
  - 满之后，miss 的 `F` 比例由 CPU 用 host 专家算（累加器 `l.cpu_acc` 保证长期比例精确，814-818），其余仍上传。
  - `F > 0` 会给每层多留 `n_zero = min(n_expert_used, 64)` 个**恒零**槽（452-453）：设备端把这些 miss 当 0 算，再由 CPU 分支补回，因此 `F>0` 会额外吃一点显存。
  - 统计日志会打印 `misses = ... (... on the CPU), uploaded = ... MiB`（870 附近）。

### 2.5 `-lm` / `--load-mode MODE` — 基线已存在，arg.cpp 未改

`arg.cpp:2665-2683`，6 个取值（`auto`/`none`/`mmap`/`mlock`/`mmap+mlock`/`dio`）；非法值抛 `invalid value`。实际行为：

| 取值 | 实现行为 | 证据 |
|---|---|---|
| `auto`（默认） | 先按 mmap 打开；随后在 `load_tensors` 里检查所有设备的 `caps.mmap_support`，任一不支持则**退化成 none**；日志打印实际生效的模式 | `llama-model-loader.cpp:564`；`llama-model.cpp:1821-1830`、`1844-1849` |
| `none` | 不用 mmap、不用 DirectIO → 普通读入分配（按张量逐个 malloc/读文件） | `llama-model-loader.cpp:564-565`（两个标志都为 false） |
| `mmap` | 只 mmap，不 mlock | 同上 564 |
| `mlock` | **只有 mlock，没有 mmap**（`use_mlock` 为真、`use_mmap` 为假）→ 锁物理页，防换出/压缩；首次加载慢 | `llama-model.cpp:1811`、`loader:564` |
| `mmap+mlock` | mmap + mlock | 两处同真 |
| `dio` | `use_direct_io = true`（O_DIRECT 路径，绕过页缓存；要求对齐） | `llama-model-loader.cpp:565` |

补充：`lazy_mode` 的 `auto` 在“未用 mmap 且设备不支持 mmap”时会退化为 `off`（`llama-model.cpp:1832-1841`），所以 `-lm none` 会连带影响按需读张量的策略；`-lzm on` 需要 mmap（`arg.cpp:2684-2696`）。

### 2.6 `--fit` / `--fit-target` / `--fit-ctx` — 基线已存在

- 定义：`--fit` `arg.cpp:2863-2876`（`[on|off]`，默认 **on**：`common.h:504 fit_params = true`）；`-fitt/--fit-target` `2891-2915`（每设备 MiB 列表，单值广播，默认 1024 MiB：`common.h:509`）；`-fitc/--fit-ctx` `2916-2922`（默认 4096：`common.h:506`）。
- 语义（`common/fit.h` 文件头注释 + `common/common.cpp:1238-1274` + `common/fit.cpp`）：
  - 只修改“**仍等于 llama 默认值**”的 `llama_model_params`/`llama_context_params`；唯一例外是 `n_ctx`，仅当用户给的是 0 才改。
  - 按设备留出 margin，然后自动决定 `n_gpu_layers`、`tensor_split`、`n_ctx`。
  - MoE 模型会**自动把 MoE 专家溢出到 CPU**：`fit.cpp:717-746` 用 `"blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"`（`fit.cpp:719`）测一次“专家全在系统内存”的显存账，再配合 `get_overflow_pattern()`（`fit.cpp:580-690`）为部分层生成 override。
  - **与显式覆盖互斥**：若 `mparams->n_gpu_layers` 已由用户设定（`fit.cpp:550-552`）、`tensor_split` 已设（557-562）、或 `tensor_buft_overrides` 非空（571-573，即用了 `-ot`/`-cmoe`/`-ncmoe`），fit 直接抛 `common_params_fit_exception` 放弃；该异常只被记为 warning，不影响启动（`fit.cpp:995-997`）。
  - MTP/draft 会和主模型一起量：`common.cpp:1246-1273`；MTP 上下文共享主模型权重（`shares_model = !has_draft`，1264）。

### 2.7 `--cache-ram N` (`-cram`) — 基线已存在，arg.cpp 未改

`arg.cpp:1698-1706`。单位 MiB，默认 **8192**（`common.h:664`）；`-1` 不限、`0` 关闭；设置时把 `cache_ram_explicit = true`（1704）。只影响 **server 的 prompt cache**（`tools/server/server-context.cpp:1617-1632`）：decision 类模型若用户没显式给，会自动置 0 并关掉 `cache_idle_slots`（1617-1621），`< 0` 时不设上限（1625-1627）。与 GPU 显存/专家缓存无关。

### 2.8 `--kv-unified` (`-kvu` / `--no-kv-unified`) — 基线已存在，arg.cpp 未改

`arg.cpp:1707-1714`。语义：所有序列共用一块统一 KV buffer（而不是每 slot 独立 buffer）。默认 `false`（`common.h:601`），但 **server 在 `n_parallel` 为 auto 时会设 `n_parallel = 4` 且 `kv_unified = true`**（`tools/server/server.cpp:129-135`）。统一 KV 下 slot 行为不同（`server-context.cpp:1689`、`1842`、`1865`、`1889`），`--cache-idle-slots` 在 unified 时会清空 idle slot（`arg.cpp:1715-1722`）。另有 `--kv-unified-per-slot N`（`arg.cpp:1632-1638`，基线已有）用于按 slot 限定上下文并自动定 `n_ctx`（`server.cpp:140-150`）。

### 2.9 `-b` / `-ub` / `-t` / `-tb` — 基线已存在，arg.cpp 未改

- `-b/--batch-size` 默认 **2048**，`-ub/--ubatch-size` 默认 **512**（`common.h:479-480`；注释：逻辑 batch 用于 prompt 处理，物理 batch 用于计算，`>=32` 才走 BLAS）。
- `-ub` 会被**强制收敛**到不超过 `-b`：`cparams.n_ubatch = min(n_batch, n_ubatch==0 ? n_batch : n_ubatch)`（`llama-context.cpp:351`）。两者都为 0 时 `llama_init_from_model` 直接失败（`llama-context.cpp:4453-4456`）。
- 附加约束：embedding 用例下 server 强制 `n_batch = n_ubatch`（`tools/server/server.cpp:124-130`）；encoder 单 pass 读取时 `n_tokens > n_ubatch` 会报错要求调大 `-ub`（`llama-context.cpp:1932`）；训练路径（`opt_init`）额外要求 `n_batch % n_ubatch == 0`（`llama-context.cpp:4184`）。
- `-t/--threads`、`-tb/--threads-batch`：默认 `-1`（`common.h:74`），传入 `<= 0` 时取 `std::thread::hardware_concurrency()`（`arg.cpp:1502-1507` / `1512-1517`）。

### 2.10 `--no-host` — 基线已存在，arg.cpp 未改

`arg.cpp:2413-2419`，只置 `params.no_host = true`（`common.h:611`）→ `mparams.no_host`（`common/common.cpp:1706`）→ `make_cpu_buft_list(devices, use_extra_bufts, no_host)`（`src/llama-model.cpp:1852`）。行为：**跳过 host（pinned）buffer type**（`llama-model.cpp:1333-1341`），不再为大 batch 被 GPU 计算的张量准备 host 缓冲；预算有限时它会让这些张量落回普通 CPU buffer 或 extra bufts。副作用：可能让 CPU 侧张量失去 pinned 传输优势（源码注释 1327-1332 说明 host buffer 的本意）。

### 2.11 `-ot` / `--override-tensor` — 基线已存在，arg.cpp 未改

- 定义：`arg.cpp:2728-2733`；解析实现 `arg.cpp:229-261`。
- 语法 `<tensor-name-regex>=<buffer-type>,...`：必须含 `=`（否则 `invalid value`）；buffer type 必须在**当前已注册设备**的 buft 名字表里，否则先打印可用列表再抛 `unknown buffer type`（`arg.cpp:249-254`）。
- 匹配：加载期按数组顺序逐条 `std::regex_search`，**首条命中即生效**（`llama-model-loader.cpp:1332-1352`）。`-cmoe`/`-ncmoe` 推入的规则与 `-ot` 同处这一数组，因此**命令行上谁在前谁优先**。
- CPU buffer type 命中时有两条额外行为：走 extra-buft 优选（1335-1343）、mmap 开启时警告建议 `--load-mode none`（1338-1343）。

### 2.12 是否在 e707790c7 存在（汇总）

| 参数 | e707790c7 是否存在 | 备注 |
|---|---|---|
| `-cmoe` / `--cpu-moe` | ✅ 存在 | 基线 arg.cpp:2764，定义未变 |
| `-ncmoe` / `--n-cpu-moe` | ✅ 存在 | 基线 arg.cpp:2771 |
| `--moe-cache-mib` | ✅ 存在 | 基线 arg.cpp:2781；**实现**在窗口内被重写 |
| `--moe-cache-cpu-share` | ❌ **不存在** | 本窗口新增 |
| `-lm` / `--load-mode` | ✅ 存在 | 基线 arg.cpp:2695 |
| `--fit` / `--fit-target` / `--fit-ctx` | ✅ 存在 | 基线 arg.cpp:2882 / 2910 / 2935 |
| `-cram` / `--cache-ram` | ✅ 存在 | 基线 arg.cpp:1719 |
| `-kvu` / `--kv-unified` | ✅ 存在 | 基线 arg.cpp:1728 |
| `-b` / `-ub` / `-t` / `-tb` | ✅ 存在 | 默认值未变（2048/512/-1） |
| `--no-host` | ✅ 存在 | 基线 arg.cpp:2434 |
| `-ot` / `--override-tensor` | ✅ 存在 | 基线 arg.cpp:2758 |

---

## 3. hy_v3 架构（`src/models/hy-v3.cpp`，363 行）

### 3.1 注册与超参

- 架构名注册：`src/llama-arch.cpp:135` `{ LLM_ARCH_HY_V3, "hy_v3" }`；模型工厂：`src/llama-model.cpp:320-321` → `new llama_model_hy_v3(params)`；类声明 `src/models/models.h:2380-2392`。
- `load_arch_hparams`（`hy-v3.cpp:3-20`）：读 `EXPERT_FEED_FORWARD_LENGTH`（可按层数组 `n_ff_exp_arr`）、`EXPERT_SHARED_FEED_FORWARD_LENGTH`（`n_ff_shexp`，可选）、gating func、`expert_weights_scale/norm`（可选）；**gating 缺省时强制 SIGMOID**（12-14）；`n_layer()==48` → `LLM_TYPE_30B_A3B`，否则 UNKNOWN（16-19）。
- NextN 层数来自元数据 `%s.nextn_predict_layers`（`llama-arch.cpp:257`、`llama-model.cpp:1598`），并 `GGML_ASSERT(n_layer_nextn <= n_layer_all)`。

### 3.2 MoE 结构（共享专家 + 路由专家）

每层（`hy-v3.cpp:28-63` 的 `load_block`）：

| 角色 | 张量（GGUF 名） | 形状 | 备注 |
|---|---|---|---|
| 路由打分 | `blk.i.ffn_gate_inp` | `{n_embd, n_expert}` | `TENSOR_NOT_REQUIRED`（dense 前导层没有） |
| 选择偏置 | `blk.i.exp_probs_b` | `{n_expert}` | expert selection bias，随 sigmoid 路由 |
| 路由专家 | `blk.i.ffn_up_exps` / `blk.i.ffn_gate_exps` / `blk.i.ffn_down_exps` | `{n_embd, n_ff_exp, n_expert}` / `{n_ff_exp, n_embd, n_expert}` | 合并 gate_up 也支持（`create_tensor_gate_up_exps`） |
| 共享专家 | `blk.i.ffn_up_shexp` / `blk.i.ffn_gate_shexp` / `blk.i.ffn_down_shexp` | `{n_embd, n_ff_shexp}` / `{n_ff_shexp, n_embd}` | `n_ff_shexp` 缺省取 `n_ff_exp` |
| 前导 dense FFN | `blk.i.ffn_gate/down/up` | 常规 | `ffn_gate_inp == nullptr` 时走 dense 分支 |
| attn 归一化 | `blk.i.attn_q_norm` / `blk.i.attn_k_norm` | `{n_embd_head_k}` | QK-norm + RoPE |

图实现（`hy-v3.cpp:97-212`）：

- MoE 路由：`build_moe_ffn(..., n_expert, n_expert_used, LLM_FFN_SILU, expert_weights_norm, expert_weights_scale, expert_gating_func(SIGMOID), ...)`（159-171）。
- 共享专家：**无 gate**、恒激活，直接 `build_ffn` 后与 MoE 输出相加（174-184）。即“DeepSeek 式 shared expert”但去掉了 shared-expert gate。
- trunk 只跑 `n_layer` 层（114）；MTP/NextN 块作为额外层加载但**不参与主 pass**（113 注释、194-199 之后只做 final norm + lm_head）。

### 3.3 MTP / NextN 投机解码：**支持**

- 加载：`for (int i = n_layer; i < n_layer_all; ++i)` 复用 `load_block`，再额外加载 `blk.i.nextn.eh_proj`（`{2*n_embd, n_embd}`）、`nextn.enorm`、`nextn.hnorm`（`{n_embd}`），以及可选 `nextn.embed_tokens`、`nextn.shared_head_head`、`nextn.shared_head_norm`（`hy-v3.cpp:73-87`；名称模板 `llama-arch.cpp:788-793`）。hy_v3 把 MTP 块的 trailing final_layernorm 存在 `nextn.shared_head_norm`（`hy-v3.cpp:84-86` 注释）。
- 图选择：`build_arch_graph` 在 `params.gtype == LLM_GRAPH_TYPE_DECODER_MTP` 时返回 `graph_mtp`（`hy-v3.cpp:90-95`；`LLM_CONTEXT_TYPE_MTP → LLM_GRAPH_TYPE_DECODER_MTP` 映射在 `src/llama-context.cpp:116`）。
- MTP 图语义（`hy-v3.cpp:214-363`，注释明确对标 vLLM `HYV3MultiTokenPredictorLayer`）：
  1. `hnorm(prev hidden)`、`enorm(token embd)` 各做 RMSNorm（260-264）；
  2. 沿 dim0 `concat(e, h)` → `eh_proj`（266-270）；
  3. 过**一个完整 hy_v3 decoder block**（attention + MoE + shared expert，275-336）；
  4. 做 `final_layernorm`（优先 `nextn.shared_head_norm`，缺失回退 `output_norm`，344-348）；
  5. 共享 LM head（优先 `nextn.shared_head_head`，缺失回退 `model.output`，356-359）。
  选块用 `hparams.n_layer() + cparams.nextn_layer_offset`，并断言 offset ∈ [0, n_layer_nextn)（228-231）。
- **启用开关（怎么开）**：
  - CLI：`--spec-type draft-mtp`（`arg.cpp:4336-4345` → 名字表 `speculative.cpp:76`）。
  - 该 type 会置 `mparams.load_mtp = true`：`common/common.cpp:1725`
    `mparams.load_mtp = params.load_mtp || types contains COMMON_SPECULATIVE_TYPE_DRAFT_MTP;`
    否则 NextN 张量带 `TENSOR_SKIP` 根本不加载（`src/llama-model.cpp:4332-4334`，`nextn_flags()`）。
  - 然后在**同一份目标权重**上再建一个 `ctx_type = LLAMA_CONTEXT_TYPE_MTP` 的上下文：`speculative.cpp:3114-3116`（设 `cparams.ctx_type`）、`3146-3157`（无 draft 路径时 `llama_init_from_model(model_tgt, cparams)`，日志 `creating MTP draft context against the target model`）。
  - 草稿长度：`--spec-draft-n-max N`（`arg.cpp:4202-4211`），默认 **3**（`common.h:345`）。
  - 不要误用：`--mtp`（`arg.cpp:3089-3095`）只是 **download 例子**的“顺带下载 MTP 头”，不含载入/推理语义；`--nextn`（`arg.cpp:3189-3195`）是 **imatrix** 采集专用。
- **限制（源码级）**：
  - 模型必须真的带 MTP 层：`llama-context.cpp:4566-4571` 在 `ctx_type==MTP` 时要求 `n_layer_nextn > 0` 且 `router_layer < 0`，否则 warn `context type MTP requested but model doesn't contain MTP layers` 并返回 `nullptr`；上层再报 `failed to create MTP context`（`speculative.cpp:3152-3154`）。
  - 该 MTP 上下文**不启用 MoE 专家缓存**：`speculative.cpp:3066-3067` 注释 “the MoE cache is only used by the target context” 并 `result.moe_cache_size = 0;`。所以“专家下沉 + 专家缓存”只作用于目标上下文，草稿上下文另算显存（权重共享，KV/计算缓冲另开）。
  - MTP 上下文的 `n_rs_seq = 0`（`speculative.cpp:3123`），`n_ctx` 直接跟随目标上下文（3119）。
  - `--fit` 对 MTP 有专门处理：未开启 MTP 时 NextN 层没有权重但 loader 仍会为 `n_gpu_layers` 计数，fit 会跳过这段（`common/fit.cpp:153-157`）。
  - MTP-only GGUF（文件里没有 trunk 第 0 层）与 trunk-only 文件都支持，由 `nextn_flags()` 探测（`llama-model.cpp:4318-4336`）。

---

## 4. `--spec-type` 全部取值 与 `--moe-cache-cpu-share` 校验

### 4.1 `--spec-type` 当前全部可选值（13 个）

来源：`common/speculative.cpp:72-86`（名字→枚举）与 `2803-2820`（枚举→名字），枚举定义 `common/common.h:176-191`。
help 文本里的取值列表由 `common_speculative_all_types_str()` 按枚举顺序拼出（`speculative.cpp:2791-2801`），即下表顺序：

| 值 | 枚举 | 需要 draft 模型/上下文？ | 说明 |
|---|---|---|---|
| `none` | `COMMON_SPECULATIVE_TYPE_NONE` | — | 关闭；解析函数遇到它只返回 `{NONE}`（`speculative.cpp:2829-2831`），但 arg 侧是 append，最终列表可能变成 `{..., NONE}`；`NONE` 在后续实现里是 no-op（`speculative.cpp:3232-3233`），不会被加入 configs |
| `draft-simple` | `DRAFT_SIMPLE` | 需要 draft 模型 | 独立草稿模型 |
| `draft-eagle3` | `DRAFT_EAGLE3` | 需要 `ctx_dft` | Eagle3 |
| `draft-mtp` | `DRAFT_MTP` | 需要 MTP 层；无 draft 路径时对目标模型自建 MTP ctx | 见 §3.3 |
| `draft-dflash` | `DFLASH` | 需要 DFlash 系 draft | |
| `draft-dspark` | `DSPARK` | 同上 | DFlash + Markov head |
| `draft-dflash2` | `DFLASH2` | 同上 | **本窗口新增**（DFlash + selector） |
| `draft-lilicorr` | `LILICORR` | 同上 | **本窗口新增**（DFlash + scorer） |
| `ngram-simple` | `NGRAM_SIMPLE` | 不需要 | 自投机（n-gram） |
| `ngram-map-k` | `NGRAM_MAP_K` | 不需要 | 只用 n-gram key |
| `ngram-map-k4v` | `NGRAM_MAP_K4V` | 不需要 | key + 4-gram value |
| `ngram-mod` | `NGRAM_MOD` | 不需要 | |
| `ngram-cache` | `NGRAM_CACHE` | 不需要 | 3 级 n-gram cache |

解析与校验细节：
- 逗号分隔（`arg.cpp:4341`），逐个查表；**完全匹配**，未知名字抛 `invalid_argument("unknown speculative type: " + name)`（`speculative.cpp:2835`）。
- 结果 **append**（不是覆盖）到已有列表：`params.speculative.types.insert(end, types...)`（`arg.cpp:4343`）。默认值是 `{NONE}`（`common.h:394`），所以单给 `--spec-type draft-mtp` 之后列表是 `{NONE, draft-mtp}`；`NONE` 在实现里被跳过（`speculative.cpp:3232-3233`），实际只生效 `draft-mtp`。但 `spec_types_is_default()`（`arg.cpp:335-337`）此时已为假，因此“按模型/装备自动推断 spec 类型”的默认逻辑（`arg.cpp:560-581`）不会介入。
- 兼容性约束：
  - DFlash 家族四者互斥：同时给两个会 `throw "draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined"`（`speculative.cpp:3196-3202`）。
  - draft 系在 `params.draft.ctx_dft == nullptr` 时**不会加入**：`add_config_if_enabled(..., params.draft.ctx_dft != nullptr)`（`speculative.cpp:3220-3226`）。注意 `draft-mtp` 在没给 `--spec-draft-model` 时会用目标模型自建 MTP 上下文（`speculative.cpp:3146-3157`），所以通常非空；DFlash 系若 draft 模型 variant 不匹配则报 `--spec-type %s requires a DFlash draft model`（`speculative.cpp:3256-3259` 区域）。
  - 实现优先级顺序（高→低）：ngram-simple、ngram-map-k、ngram-map-k4v、ngram-mod、ngram-cache、draft-simple、draft-eagle3、draft-mtp、DFlash 系（`speculative.cpp:3212-3226`）。

### 4.2 `--moe-cache-cpu-share` 的取值校验逻辑

```
arg.cpp:2764-2770
    const float share = std::stof(value);
    if (share < 0.0f || share > 1.0f) {
        throw std::invalid_argument("invalid value");
    }
    params.moe_cache_cpu_share = share;
```

- 解析用 `std::stof`（`arg.cpp:2765`）：**宽松**——接受前缀数字（如 `"0.5abc"` → 0.5），只有完全无法转换才抛异常。
- 范围检查是 `< 0` 或 `> 1` 才抛 `invalid value`（2766-2768），闭区间 `[0, 1]` 合法。
- **NaN 不会被拦**（NaN 的两个比较都为 false）：`--moe-cache-cpu-share nan` 能通过 arg 解析。后续 `std::clamp(cpu_share, 0, 1)`（`llama-moe-cache.cpp:403`）对 NaN 返回 NaN，`lround(NaN*65536)`（494）行为实现相关 —— **具体后果未确认**，实际使用请给普通小数。
- 环境变量 `LLAMA_ARG_MOE_CACHE_CPU_SHARE` 走同一个 lambda（`arg.cpp:2771` `.set_env(...)`），因此校验规则一致。
- 下游还有一次兜底 `std::clamp(cpu_share, 0.0f, 1.0f)`（`src/llama-moe-cache.cpp:403`），即使绕过 CLI 也不会越界（NaN 除外）。

---

## 5. 对“单卡 + 专家下沉 + 专家缓存”的直接结论

1. **只有整层专家都在 host 的层才会被缓存**（`llama-moe-cache.cpp:425-427`）。用 `-ncmoe N` 时正好下沉前 N 层的**全部**专家，因此缓存只覆盖这 N 层；混用 `-ot` 把某层部分专家留在 GPU 会让该层整体失去缓存资格。
2. **缓存必须有 GPU 且不支持 tensor 并行**（413/416）；单卡 + `-sm layer`（默认）没问题。
3. **`--moe-cache-cpu-share > 0` 会额外占显存**：每层多 `min(n_expert_used, 64)` 个零槽（452-453）。单卡显存紧张时先设 0，确认命中率后再调。
4. **`-cmoe`/`-ncmoe`/`-ot` 会关掉 `--fit` 的自动调整**（`fit.cpp:550-573` → 只 warn，`995-997`）。默认 `--fit` 是开的（`common.h:504`），所以显式给专家下沉后，`-ngl`/`-c`/`-ts` 都要自己负责。
5. **mmap 与 CPU 专家叠加会被提示**：loader 只警告建议 `-lm none`（`llama-model-loader.cpp:1338-1343`），不会自动改。是否真的更快需要实测（本次未跑模型）。
6. **MoE 缓存会禁用 pipeline parallel**（`llama-context.cpp:583-590`），单卡无影响。
7. **MTP 草稿上下文不吃这块缓存**（`speculative.cpp:3067`），开 `--spec-type draft-mtp` 时显存要另算 KV/计算缓冲。

---

## 6. 复现命令（只读）

```bash
cd /d/ninfer/llama-master/llama.cpp

# 参数名集合差（新增/删除）
git show HEAD:common/arg.cpp        | grep -oE '"--[a-z0-9-]+"' | tr -d '"' | sort -u > /tmp/h.txt
git show e707790c7:common/arg.cpp   | grep -oE '"--[a-z0-9-]+"' | tr -d '"' | sort -u > /tmp/b.txt
comm -23 /tmp/h.txt /tmp/b.txt   # 新增
comm -13 /tmp/h.txt /tmp/b.txt   # 删除

# 逐条 hunk
git diff e707790c7..HEAD -- common/arg.cpp

# 实现核对
grep -n "moe_cache_cpu_share" -r src/ common/ include/
sed -n '400,470p' src/llama-moe-cache.cpp
sed -n '2700,2800p' common/arg.cpp
```

---

### 未确认项（明确列出，未做猜测）

- `--moe-cache-cpu-share` 传 `nan` 时的实际运行后果（`std::clamp`/`lround` 对 NaN 行为实现相关）。
- CPU 分担路径（`F>0`）在 CUDA sm120 上的实际吞吐收益/损失（本次不允许跑模型）。
- 单卡下 `--moe-cache-mib` 的最优取值、以及它与 `-ub`/`-b` 的交互曲线（需要实测）。
- `--fit` 抛异常前是否已部分改写 `n_ctx`（代码顺序上 `n_ctx` 调整在前，但具体分支未逐条确认）。
