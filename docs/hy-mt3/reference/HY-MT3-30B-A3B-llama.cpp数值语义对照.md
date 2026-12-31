# HY-MT3-30B-A3B（hy_v3）llama.cpp 数值语义对照

> 文档状态：v1.0（只读调研报告落盘）
> 编写日期：2026-12-08
> 主要依据：`<llama.cpp-workspace>/llama.cpp/src/models/hy-v3.cpp`、`llama-model.cpp`、`llama-arch.cpp/*.h`、`llama-graph.cpp`、`conversion/hunyuan.py`、WSL `sglang/srt/models/hunyuan_v3.py`，以及三个 GGUF 的 `gguf.GGUFReader` 实测。
> 关联计划：`<workspace>/HY-MT3-30B-A3B-ninfer-Windows-兼容适配计划.md`（v0.2；§6.3 引用本报告）

## 0. 关键超参快照

| 项目 | 值 | 依据 |
|---|---|---|
| 架构 | `hy_v3` / `LLM_ARCH_HY_V3` | `llama-arch.cpp:135`、`llama-arch.h:139`、`llama-model.cpp:320-321` |
| trunk 层数 | 48（layer 0 dense，layer 1–47 MoE） | `<hymt3-workdir>/config.json:16`、`config.json:75-83`、GGUF `hy_v3.block_count=48` |
| hidden | 2048 | `config.json:19`、GGUF `hy_v3.embedding_length=2048` |
| attention heads | Q=32，KV=4，head_dim=128 | `config.json:17,78,82`、GGUF `head_count=32/head_count_kv=4/key_length=128` |
| Q 投影维度 | 32×128 = 4096（不是 hidden 2048） | `hy-v3.cpp:44`、GGUF `blk.N.attn_q.weight=[2048,4096]` |
| KV 投影维度 | 4×128 = 512 | `hy-v3.cpp:44`、GGUF `blk.N.attn_k/v.weight=[2048,512]` |
| vocab | 120832 | `config.json` 的 `vocab_size`、GGUF `token_embd=[2048,120832]` |
| MoE | 128 experts，top-8，每专家 768 | `config.json:75,79-80`、GGUF `expert_count=128/expert_used_count=8/expert_feed_forward_length=768` |
| 共享专家 | 1 个，中间维 768（= `moe_intermediate_size × num_shared_experts`） | `config.json:75,83`、`hunyuan.py:395-397` |
| dense layer0 | intermediate 6912 | `config.json:21`、`hy_v3.feed_forward_length=6912` |
| router | sigmoid + `exp_probs_b`，`route_norm=true`，`router_scaling_factor=2.826` | `config.json:173-174`、GGUF `expert_gating_func=2` |
| RMS epsilon | 1e-5（GGUF float32 为 9.999999747e-06） | `hy-v3.cpp:4`、GGUF `hy_v3.attention.layer_norm_rms_epsilon` |
| RoPE | NeoX，θ=11,158,840，`n_rot=head_dim=128` | `llama-model.cpp:4010`、GGUF `hy_v3.rope.freq_base=11158840` |
| context | 262144 | `config.json`/GGUF `hy_v3.context_length` |
| embedding/output | **不 tied**，两者都存在 | `config.json:176`、GGUF `token_embd.weight` 与 `output.weight` 均存在 |

---

## 1. 逐层计算图：embedding → 48 层 → final norm → lm_head

记输入 token id 为 `t`，第 `l` 层输入 hidden 为 `x_l ∈ R^{2048×T}`（T=token 数）。

### 1.1 总伪代码

```text
x = token_embd[t]                         # [2048, T]，无 embedding scale
for l in 0..47:
    a = RMSNorm(x, attn_norm[l], eps=1e-5)
    Q = Wq[l] @ a                          # [4096, T] -> 32 heads × 128
    K = Wk[l] @ a                          # [512,  T] -> 4 heads × 128
    V = Wv[l] @ a                          # [512,  T] -> 4 heads × 128
    Q = RMSNorm_per_head(Q, q_norm[l], eps=1e-5)   # 每个 head 的 128 维
    K = RMSNorm_per_head(K, k_norm[l], eps=1e-5)
    Q, K = RoPE_NeoX(Q, K, pos)
    attn = softmax(Q K^T / sqrt(128) + causal_mask) @ V   # GQA 32:4
    o = Wo[l] @ attn                       # [2048, T]
    r = x + o                              # residual 1
    m = RMSNorm(r, ffn_norm[l], eps=1e-5)
    y = Dense(m)            if l == 0
      = MoE(m)              if l >= 1
    x = r + y                              # residual 2
h = RMSNorm(x, output_norm, eps=1e-5)
logits = W_lm @ h                          # [120832, T]，无 bias/softcap
```

对应代码：`hy-v3.cpp:97-212`。其中 attention 预处理/后处理在 `hy-v3.cpp:117-135`，残差在 `hy-v3.cpp:142,187`，final norm 在 `hy-v3.cpp:194`，lm_head 在 `hy-v3.cpp:209`。

### 1.2 每一步的精确语义

| 步骤 | 公式 / 位置 | 关键点 |
|---|---|---|
| Embedding | `x = tok_embd[t]` | `build_inp_embd(model.tok_embd)`，`tok_scale` 默认 1.0；无 embedding norm、无 sqrt(hidden) 缩放。`hy-v3.cpp:106`、`llama-graph.h:1313` |
| Attention pre-norm | `a = RMSNorm(x; g_attn[l], eps=1e-5)` | pre-norm：norm 在 residual 之前。`hy-v3.cpp:117` |
| QKV | `Q=Wq a, K=Wk a, V=Wv a`，无 bias | `build_qkv`；Q [4096,T]，K/V [512,T]。`hy-v3.cpp:123`、`llama-graph.cpp:2012-2140` |
| QK norm | 对每个 head 的 128 维做 RMSNorm，再乘 `q_norm[k]` / `k_norm[k]` | weight shape `[128]`；不是对 4096 维整体做；eps=1e-5。`hy-v3.cpp:125-126`、`hy-v3.cpp:47-48`、`llama-graph.cpp:1976-2005` |
| RoPE | 只作用于 Q、K；V 不做 RoPE；NeoX 旋转全部 128 维 | `hy-v3.cpp:128-129`；`llama-model.cpp:4010`；`ggml-cpu/ops.cpp:6565-6572` |
| Attention | `softmax(Q K^T / sqrt(128) + mask) V` | scale=`1/sqrt(128)=0.0883883476`。`hy-v3.cpp:111`、`hy-v3.cpp:131-133`、`llama-graph.cpp:3140-3200` |
| Attention gate/sink | 无 | `build_attn(..., Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il)` 中 `sinks=nullptr`；GGUF 无 `attn_sinks`/`attn_gate`。`hy-v3.cpp:131-133` |
| Attention output | `o = Wo[l] @ attn`，无 bias | `hy-v3.cpp:132`；`Wo` shape `[4096,2048]` |
| Residual 1 | `r = x + o` | 残差发生在 attention 子层之后、FFN norm 之前。`hy-v3.cpp:142` |
| FFN pre-norm | `m = RMSNorm(r; g_ffn[l], eps=1e-5)` | `hy-v3.cpp:145` |
| Dense / MoE | layer0 dense；layer1–47 MoE | 代码按 `ffn_gate_inp == nullptr` 分支，不按层号；`hy-v3.cpp:148-185` |
| Residual 2 | `x = r + y` | `hy-v3.cpp:187` |
| final norm | `h = RMSNorm(x; output_norm, eps=1e-5)` | 最后一层之后做；`hy-v3.cpp:194` |
| lm_head | `logits = W_lm h` | `output.weight` [2048,120832]，无 bias；`hy-v3.cpp:209` |

RMSNorm 的 ggml 实现为：

```text
mean  = sum(x_i^2) / d
scale = 1 / sqrt(mean + eps)
y_i   = x_i * scale * g_i
```

见 `ggml-cpu/ops.cpp:4263-4268`。注意 `eps` 加在 `mean` 上，不是加在 sum 上；所有 norm 均无 bias。

---

## 2. MoE 路由精确语义

### 2.1 路由公式

对每个 token 的 `m = ffn_norm(x)`：

```text
z = W_router @ m                    # [128, T]，F32
p = sigmoid(z)                      # [128, T]
s = p + exp_probs_b                 # 选择分数；b 是 [128] F32
I = TopK(s, 8)                      # 128 个专家中选 8 个
w = p[I]                            # 权重来自“未加 bias”的 p，而不是 s
if expert_weights_norm:
    w = w / max(sum(w), 6.103515625e-5)
if expert_weights_scale not in {0, 1}:
    w = w * expert_weights_scale    # HYV3 = 2.826
```

然后：

```text
y_routed = Σ_{k=1..8} w_k · W_down[I_k] · ( SiLU(W_gate[I_k] m) ⊙ W_up[I_k] m )
```

关键代码：
- `logits = build_lora_mm(gate_inp, cur)`：`llama-graph.cpp:2394`
- `probs = ggml_sigmoid(logits)`：`llama-graph.cpp:2413`
- `selection_probs = probs + exp_probs_b`：`llama-graph.cpp:2432`
- `selected_experts = ggml_argsort_top_k(selection_probs, n_expert_used)`：`llama-graph.cpp:2475`
- `weights = ggml_get_rows(probs, selected_experts)`：`llama-graph.cpp:2489`
- renormalize：`llama-graph.cpp:2500-2517`
- scale：`llama-graph.cpp:2522-2529`
- expert down 后再乘权重：`llama-graph.cpp:2731`
- 8 个 expert 输出逐一相加：`llama-graph.cpp:2746-2758`

### 2.2 `exp_probs_b`

- GGUF tensor：`blk.{i}.exp_probs_b`，shape `[128]`，dtype `F32`。
- HF 参数：`model.layers.{i}.mlp.expert_bias`，shape `[128]`，dtype `F32`。
- 它是 **选择偏置**，不是 router linear 的 bias：先 `sigmoid`，再加 `exp_probs_b`；权重 `w` 仍从未加 bias 的 `p` 取。
- 如果实现成 `sigmoid(z + b)` 或 `softmax` 后再加，语义就错了。

### 2.3 共享专家

```text
y_shared = W_down_shexp · ( SiLU(W_gate_shexp m) ⊙ W_up_shexp m )
y        = y_routed + y_shared
```

- 共享专家**没有 router gate / 没有路由概率**，直接相加。
- 这里的 `ffn_gate_shexp` 是 SwiGLU 的 gate 投影，不是 MoE router gate。
- 代码：`hy-v3.cpp:175-183`；`build_ffn` 的 `LLM_FFN_PAR` 路径在 `llama-graph.cpp:2141-2319`。

### 2.4 Dense layer0 分支

```text
y = W_down · ( SiLU(W_gate m) ⊙ W_up m )     # intermediate = 6912
```

- HF config：`first_k_dense_replace=1`，`mlp_layer_types[0]="dense"`，其余 47 层 `"sparse"`：`config.json:16`、`config.json:26-74`。
- llama.cpp **不读取 `first_k_dense_replace`**，而是看 tensor 是否存在：`layer.ffn_gate_inp == nullptr` → dense，否则 MoE：`hy-v3.cpp:148-185`。
- 在这三个 GGUF 中，只有 `blk.0` 没有 `ffn_gate_inp`/`exp_probs_b`/expert tensors；`blk.1..47` 全部有。转换器依赖 tensor 存在性，因此如果误把 `ffn_gate_inp` 写进 layer0，llama.cpp 会走 MoE。

### 2.5 `expert_weights_norm` / `expert_weights_scale` 的代码路径与默认值

| 项 | llama.cpp 默认 | HYV3 GGUF 实际 | 依据 |
|---|---:|---:|---|
| `expert_weights_norm` | `false` | `true` | `llama-hparams.h:139`、GGUF `hy_v3.expert_weights_norm=True` |
| `expert_weights_scale` | `0.0f` | `2.826`（float32 2.8259999752） | `llama-hparams.h:138`、GGUF `hy_v3.expert_weights_scale` |
| `expert_weights_norm_eps` | `0.0f` | 未设置，走 clamp 路径 | `llama-hparams.h:140`、`llama-graph.cpp:2509-2513` |
| `expert_gating_func` | `NONE=0`，hy_v3 缺省时强制 SIGMOID | `2=SIGMOID` | `hy-v3.cpp:11-14`、`llama-hparams.h:16-22` |

- 加载：`hy-v3.cpp:7-9` 读取 `LLM_KV_EXPERT_WEIGHTS_SCALE` / `NORM`；key 名见 `llama-arch.cpp:248-249`。
- 传入：`hy-v3.cpp:167-168`。
- 应用：`llama-graph.cpp:2500-2529`。
- 转换器写入：`hunyuan.py:398-401`：`route_norm` 默认 `True`，`router_scaling_factor` 默认 `1.0`，gating func 固定写 `SIGMOID`。
- 当 `expert_weights_norm=true` 且 `expert_weights_norm_eps=0` 时，llama.cpp 用 `max(sum, 6.103515625e-5)`，不是加 `1e-20`。SGLang 参考实现用的是 `1e-20`（`sglang/srt/layers/moe/topk.py:119,1114`），一般无影响，极端小权重时有差异。

---

## 3. Tensor 清单与布局

### 3.1 ggml 维度约定

GGUF 中 `shape` 是 ggml 的 `ne[]` 顺序：

- 线性权重 `{in, out}`：`ne[0]=in`（最内层/连续维），`ne[1]=out`。
- 文件里的 `[2048, 4096]` 对应逻辑矩阵 `[4096, 2048]`（out × in），也对应 HF `nn.Linear` 的 `weight.shape=[out,in]`。
- `ggml_mul_mat(W, x)` 计算 `W @ x`，其中 `W.ne0` 必须等于 `x.ne0`。

### 3.2 全局 tensor

| GGUF tensor | ggml `ne` | 逻辑矩阵（out×in） | HF 参数 | 说明 |
|---|---|---|---|---|
| `token_embd.weight` | `[2048, 120832]` | `120832×2048` | `model.embed_tokens.weight` | 非 tied；Q4_K_M/IQ2 为 BF16，APEX 为 Q4_K |
| `output_norm.weight` | `[2048]` | — | `model.norm.weight` | F32 |
| `output.weight` | `[2048, 120832]` | `120832×2048` | `lm_head.weight` | 非 tied；Q4_K_M/IQ2 为 BF16，APEX 为 Q6_K |

代码：`hy-v3.cpp:29-35`；若 `output` 缺失，llama.cpp 会复制 `token_embd`，但这三个文件都有独立 `output.weight`。

### 3.3 每层 attention / norm tensor

| GGUF tensor（`blk.{i}.`） | ggml `ne` | 逻辑矩阵 | HF 参数 | dtype |
|---|---|---|---|---|
| `attn_norm.weight` | `[2048]` | — | `model.layers.i.input_layernorm.weight` | F32 |
| `attn_q.weight` | `[2048, 4096]` | `4096×2048` | `self_attn.q_proj.weight` | 量化 |
| `attn_k.weight` | `[2048, 512]` | `512×2048` | `self_attn.k_proj.weight` | 量化 |
| `attn_v.weight` | `[2048, 512]` | `512×2048` | `self_attn.v_proj.weight` | 量化 |
| `attn_output.weight` | `[4096, 2048]` | `2048×4096` | `self_attn.o_proj.weight` | 量化 |
| `attn_q_norm.weight` | `[128]` | — | `self_attn.q_norm.weight` | F32 |
| `attn_k_norm.weight` | `[128]` | — | `self_attn.k_norm.weight` | F32 |
| `ffn_norm.weight` | `[2048]` | — | `model.layers.i.post_attention_layernorm.weight` | F32 |

### 3.4 Layer 0（dense）专属 tensor

| GGUF tensor | ggml `ne` | 逻辑矩阵 | HF 参数 |
|---|---|---|---|
| `blk.0.ffn_gate.weight` | `[2048, 6912]` | `6912×2048` | `model.layers.0.mlp.gate_proj.weight` |
| `blk.0.ffn_up.weight` | `[2048, 6912]` | `6912×2048` | `model.layers.0.mlp.up_proj.weight` |
| `blk.0.ffn_down.weight` | `[6912, 2048]` | `2048×6912` | `model.layers.0.mlp.down_proj.weight` |

### 3.5 Layer 1–47（MoE）专属 tensor

| GGUF tensor | ggml `ne` | 逻辑矩阵 | HF 参数 | dtype |
|---|---|---|---|---|
| `ffn_gate_inp.weight` | `[2048, 128]` | `128×2048`（128 experts × 2048） | `model.layers.i.mlp.router.gate.weight` | F32 |
| `exp_probs_b` | `[128]` | — | `model.layers.i.mlp.expert_bias` | F32 |
| `ffn_gate_exps.weight` | `[2048, 768, 128]` | 每 expert `768×2048`，整体 stack `[128,768,2048]`（expert-major） | `experts.{e}.gate_proj.weight` stack(dim=0) | Q4_K/IQ2_S 等 |
| `ffn_up_exps.weight` | `[2048, 768, 128]` | 每 expert `768×2048` | `experts.{e}.up_proj.weight` | 同上 |
| `ffn_down_exps.weight` | `[768, 2048, 128]` | 每 expert `2048×768`，整体 `[128,2048,768]` | `experts.{e}.down_proj.weight` | Q6_K/Q4_K/IQ3_S 等 |
| `ffn_gate_shexp.weight` | `[2048, 768]` | `768×2048` | `mlp.shared_mlp.gate_proj.weight` | BF16/Q6_K |
| `ffn_up_shexp.weight` | `[2048, 768]` | `768×2048` | `mlp.shared_mlp.up_proj.weight` | BF16/Q6_K |
| `ffn_down_shexp.weight` | `[768, 2048]` | `2048×768` | `mlp.shared_mlp.down_proj.weight` | BF16/Q6_K |

专家三维布局的连续内存索引（以 F32/解量化后逻辑元素计）：

```text
ffn_gate_exps[e][j][i] = data[e * 768*2048 + j*2048 + i]   # j=0..767 output, i=0..2047 input
ffn_up_exps  [e][j][i] = data[e * 768*2048 + j*2048 + i]
ffn_down_exps[e][j][i] = data[e * 2048*768 + j*768  + i]   # j=0..2047 output, i=0..767 input
```

`ffn_gate_up_exps.weight` 是可选融合 tensor（`[2048, 1536, 128]`），这三个 GGUF **没有**；llama.cpp 会退回分别加载 `ffn_gate_exps` 与 `ffn_up_exps`：`llama-model.cpp:4263-4278`。

### 3.6 三个 GGUF 的实际 dtype

| tensor 类别 | Q4_K_M | IQ2 | APEX-I-Compact |
|---|---|---|---|
| `token_embd` | BF16 | BF16 | Q4_K |
| `output` | BF16 | BF16 | Q6_K |
| attention q/k/v/o | Q6_K / Q8_0 / Q8_0 / Q6_K | 同 Q4_K_M | 全部 Q4_K |
| 所有 `*norm.weight` | F32 | F32 | F32 |
| `ffn_gate_inp`、`exp_probs_b` | F32 | F32 | F32 |
| layer0 dense FFN | BF16 | BF16 | Q6_K |
| shared expert FFN | BF16 | BF16 | Q6_K |
| routed experts | gate/up Q4_K；down Q4_K/Q6_K 混合 | gate/up IQ2_S；down Q4_K/IQ3_S 混合 | Q4_K/Q3_K 混合 |

**要点**：norm、router gate、`exp_probs_b` 必须是 F32；embedding/output 不能假定 tied；`token_embd` 与 `output` 是两份独立权重。

---

## 4. MTP（NextN）完整数据流

### 4.1 llama.cpp 的加载与图选择

- 超参 `n_layer_nextn` 来自 GGUF `{arch}.nextn_predict_layers`：`llama-model.cpp:1598-1599`。
- `n_layer_all = block_count` 包含 MTP block；`n_layer()` = `n_layer_all - n_layer_nextn`：`llama-hparams.cpp:363`。
- `nextn_flags()` 探测 `blk.0` 是否存在（trunk）和 `blk.n_layer.nextn.eh_proj` 是否存在（MTP）：`llama-model.cpp:4318-4337`。
- `load_arch_tensors` 对 `i ∈ [n_layer, n_layer_all)` 加载完整 decoder block + `nextn.*`：`hy-v3.cpp:73-87`。
- `build_arch_graph` 仅在 `params.gtype == LLM_GRAPH_TYPE_DECODER_MTP` 时构造 `graph_mtp`：`hy-v3.cpp:90-95`。
- 主 graph 只循环 `il < n_layer`，MTP block 不参与主 pass：`hy-v3.cpp:113-114`。

### 4.2 MTP 数据流

设：

- `t`：当前要预测的下一 token（MTP 输入 token）
- `h_prev`：target model 的 **post-final-norm** hidden state（`t_h_nextn`）

```text
e_norm = RMSNorm(token_embd[t]; nextn.enorm, eps=1e-5)      # [2048]
h_norm = RMSNorm(h_prev;      nextn.hnorm,  eps=1e-5)       # [2048]
concat = [e_norm ; h_norm]                                  # [4096]，e 在前、h 在后
u = nextn.eh_proj @ concat                                  # [2048]
```

然后是一个完整的 hy_v3 decoder block：

```text
a = RMSNorm(u; attn_norm, 1e-5)
Q,K,V = Wq/Wk/Wv @ a
Q = RMSNorm_per_head(Q, q_norm, 1e-5)
K = RMSNorm_per_head(K, q_norm, 1e-5)
Q,K = RoPE_NeoX(Q,K,pos)
attn = softmax(QK^T / sqrt(128) + mask) V
r1 = u + Wo @ attn
m = RMSNorm(r1; ffn_norm, 1e-5)
y = MoE(m) 或 Dense(m)
r2 = r1 + y
h_next = RMSNorm(r2; shared_head_norm, 1e-5)                # final_layernorm
logits = shared_head_head @ h_next
```

代码：`hy-v3.cpp:260-351`。

关键点：

- `concat` 顺序是 **e_norm 在前、h_norm 在后**：`hy-v3.cpp:266`。顺序反了会得到完全不同的 `eh_proj`。
- MTP block 的 attention 同样使用 KV cache，层号 `il = n_layer() + cparams.nextn_layer_offset`：`hy-v3.cpp:228`。
- `nextn.shared_head_norm` 是 `final_layernorm`，应用在 decoder block 之后、共享 LM head 之前：`hy-v3.cpp:341-348`。
- `res->t_h_nextn` 保存的是 **post-final-layernorm** hidden state，供下一步 MTP 使用：`hy-v3.cpp:350-351`；主 graph 也把 final norm 后的 hidden 存进 `t_h_nextn`：`hy-v3.cpp:194-200`。
- 若没有 `nextn.embed_tokens`，回退到主 `tok_embd`；若没有 `nextn.shared_head_head`，回退到主 `output`：`hy-v3.cpp:248,356`。
- `build_inp_embd_state` 从 `ctx_state_src` 的 `h_nextn` 设备 buffer 按行读取，或使用外部 `mtp_h_input`：`llama-graph.cpp:2942-2957`。

### 4.3 MTP tensor 名称与 shape

| GGUF tensor | ggml `ne` | 逻辑矩阵 | HF 参数 |
|---|---|---|---|
| `blk.48.nextn.eh_proj.weight` | `[4096, 2048]` | `2048×4096` | `model.layers.48.eh_proj.weight` |
| `blk.48.nextn.enorm.weight` | `[2048]` | — | `model.layers.48.enorm.weight` |
| `blk.48.nextn.hnorm.weight` | `[2048]` | — | `model.layers.48.hnorm.weight` |
| `blk.48.nextn.embed_tokens.weight` | `[2048, 120832]` | `120832×2048` | `model.layers.48.embed_tokens.weight`（可选） |
| `blk.48.nextn.shared_head_head.weight` | `[2048, 120832]` | `120832×2048` | `model.layers.48.shared_head.head.weight`（可选） |
| `blk.48.nextn.shared_head_norm.weight` | `[2048]` | — | `model.layers.48.shared_head.norm.weight`；HF 的 `final_layernorm` 重命名而来 |

另有 `blk.48.attn_norm/attn_q/attn_k/attn_v/attn_output/attn_q_norm/attn_k_norm/ffn_norm` 及 MoE/dense FFN tensors，shape 与 trunk 层相同。
转换逻辑：`hunyuan.py:378-383`（扩展 block_count）、`hunyuan.py:408-430`（识别 MTP layer，`final_layernorm`→`shared_head.norm`），tensor 映射见 `gguf-py/gguf/tensor_mapping.py:3389-3411`。

### 4.4 三个 GGUF 是否包含 MTP

实测（`gguf.GGUFReader`，gguf 0.19.0）：

| 文件 | `general.architecture` | `block_count` | tensor 总数 | `nextn` tensor 数 | `nextn_predict_layers` |
|---|---:|---:|---:|---:|---|
| `Hy-MT3-30B-A3B-Q4_K_M.gguf` | `hy_v3` | 48 | 766 | **0** | 缺失 |
| `Hy-MT3-30B-A3B-IQ2.gguf` | `hy_v3` | 48 | 766 | **0** | 缺失 |
| `Hy-MT3-30B-A3B-APEX-I-Compact.gguf` | `hy_v3` | 48 | 766 | **0** | 缺失 |

**结论：三个 GGUF 都不包含 MTP。** 因而：

- `llama_model_hy_v3::graph_mtp` 不会被使用；`llama_context` 对 MTP context 的检查会直接返回 `nullptr`：`llama-context.cpp:4566-4569`。
- 投机解码只能走 ngram/上下文查找（如 `COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE/MAP_K/MOD/CACHE`，`common/common.h:185-189`；`--lookup-cache-static/dynamic`，`common/arg.cpp:1608-1618`），或外接独立 draft model；不能指望本文件的 MTP 头。
- SGLang 的 `hunyuan_v3.py` 本身也没有实现 MTP：它直接跳过 `layer >= num_hidden_layers` 的权重（`hunyuan_v3.py:573-587`），所以 MTP 的权威实现是 llama.cpp 的 `hy-v3.cpp:220-360`。

---

## 5. Tokenizer / chat template

### 5.1 关键特殊 token

来自 `<hymt3-workdir>/tokenizer.json` 的 `added_tokens` 与 `tokenizer_config.json`：

| id | token | 用途 |
|---:|---|---|
| 120000 | `<｜hy_begin▁of▁sentence｜>` | BOS |
| 120001 | `<｜hy_end▁of▁sentence｜>` | 备用句末 token |
| 120002 | `<｜hy_▁pad▁｜>` | PAD |
| 120006 | `<｜hy_User｜>` | user 角色起始 |
| 120007 | `<｜hy_Assistant｜>` | assistant 角色起始；config 的 `sep_token_id` |
| 120008 | `<｜hy_EOT｜>` | EOT（不是默认 EOG） |
| 120025 | `<eos:6124c78e>` | **EOS** |
| 120026 | `<｜hy_place▁holder▁no▁8｜>` | config 的 `eod_token_id`，不是 EOS |
| 120029 | ` thinking` | thinking 开始 |
| 120030 | ` response` | thinking 结束 |
| 120039 | `/think` | 文本控制 token |
| 120040 | `/no_think` | 文本控制 token |
| 120044 | `<｜reasoning_mode｜>` | reasoning 模式标记 |
| 120031 / 120032 | `<answer>` / `</answer>` | answer 标记 |
| 120033–120038 | `<tool_call>` 等 | 工具调用标记 |

`tokenizer_config.json:3,5,9`：

- `bos_token = <｜hy_begin▁of▁sentence｜>`
- `eos_token = <eos:6124c78e>`
- `pad_token = <｜hy_▁pad▁｜>`

`config.json:8,14,85`：`bos=120000`、`eos=120025`、`pad=120002`；`config.json:13,175`：`eod=120026`、`sep=120007`。

GGUF metadata：

- `tokenizer.ggml.add_bos_token = False`
- `tokenizer.ggml.add_eos_token = False`
- `tokenizer.ggml.bos_token_id = 120000`
- `tokenizer.ggml.eos_token_id = 120025`
- `tokenizer.ggml.padding_token_id = 120002`
- `tokenizer.ggml.separator_token_id = 120007`
- `tokenizer.ggml.pre = hunyuan-dense`

注意：**不要再自动加 BOS**；模板本身已经输出 BOS。

### 5.2 chat template 默认值与渲染

`<hymt3-workdir>/chat_template.jinja`：

- `reasoning_effort` 默认是 `no_think`：`chat_template.jinja:74-76`
- 无 tools 时，把 `<｜reasoning_mode｜>reasoning_effort:<effort>` 拼到 system prompt 后面：`chat_template.jinja:106-108`
- BOS 由模板输出：`chat_template.jinja:109`
- user token：`chat_template.jinja:149`
- assistant token：`chat_template.jinja:173`
- generation prompt：`chat_template.jinja:220-231`

对一个普通翻译请求（system + user，无 tools，默认 `reasoning_effort=no_think`），实际渲染为：

```text
<｜hy_begin▁of▁sentence｜>{system 内容}<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>{user 内容}<｜hy_Assistant｜> thinking
```

如果显式传 `reasoning_effort="high"`：

```text
<｜hy_begin▁of▁sentence｜>{system 内容}<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>{user 内容}<｜hy_Assistant｜> thinking
```

我实测用 HF tokenizer 渲染示例 system+user，得到 32 tokens，首 token 为 `120000`，末 tokens 为 `[120007, 120029, 120030]`。没有前导 `\n\n`：Transformers 的 chat template 使用 `trim_blocks=True, lstrip_blocks=True`（`transformers/utils/chat_template_utils.py:496`），llama.cpp 的 minja 也采用同样默认（`common/minja/lexer.cpp:132-138`），因此两者输出一致。

补充：

- 即使没有 system message，模板仍会输出 `<｜reasoning_mode｜>reasoning_effort:no_think`（因为默认变量参与拼接）；这对翻译请求是正常的。
- 有 tools 时，模板改为 tools 块并在末尾处理 `reasoning_effort`，不适用上面的简单格式。
- `reasoning_effort` 只接受 `high`、`low`、`no_think`；传其他值会被模板重置为 `no_think`（`chat_template.jinja:74-76`）。

### 5.3 输出停止条件

- **主停止 token：120025 `<eos:6124c78e>`**。
- `tokenizer.ggml.eos_token_id=120025`，但 llama.cpp 会打印警告 `special_eos_id is not in special_eog_ids - the tokenizer config may be incorrect`；随后在 `llama-vocab.cpp:3322-3324` 的 sanity check 中仍把它加入 EOG，所以实际会停止。
- `<｜hy_EOT｜>`（120008）在 GGUF 中是 CONTROL，但不是默认 EOG；若你的引擎需要把 EOT 当 turn end，可额外加入 stop，但模板/参考用法以 120025 为准。
- `eod_token_id=120026` 是 `<｜hy_place▁holder▁no▁8｜>` 占位 token，不是 EOS；不要把它当停止 token。

### 5.4 与 llama.cpp GGUF 内置模板是否一致

**逐字节一致**：

- GGUF `tokenizer.chat_template` 长度 11083
- `<hymt3-workdir>/chat_template.jinja` 长度 11083
- SHA256 均为 `53e11a67caa40e918de4930d836829024973da39b357cec4f4bf5aa2da96717f`
- Python `==` 比较为 `True`

但有一个重要 llama.cpp 行为：`llm_chat_detect_template` 会把该模板识别成 `LLM_CHAT_TEMPLATE_HUNYUAN_VL`（因为同时含 `<｜hy_Assistant｜>` 和 `<｜hy_begin▁of▁sentence｜>`，`llama-chat.cpp:224`）。只有 `--no-jinja` / legacy 路径才会使用这个错误的内置模板；`llama-server` 默认 `use_jinja=true`（`common/common.h:675`），`llama-completion` 默认关闭 Jinja（`common/arg.cpp:1381-1383`）。**请使用 `llama-server` 或显式 `--jinja`，否则会得到不同 prompt。**

---

## 6. 数值陷阱与 Flint/Qwen 差异

### 6.1 数值陷阱清单

1. **RoPE 是 NeoX（half-split），不是 GPT-J 交错式**  
   `llama_model_rope_type()` 对 `LLM_ARCH_HY_V3` 返回 `LLAMA_ROPE_TYPE_NEOX`：`llama-model.cpp:4010`。  
   ggml 中 NeoX 使用 `rotate_pairs(n_dims, n_dims/2)`，即配对 `(x[i], x[i+64])`：`ggml-cpu/ops.cpp:6565-6572`、`6423-6438`。  
   若按相邻 `(x[2i],x[2i+1])` 实现，结果错误。

2. **QK norm 必须在 RoPE 之前，按 head 的 128 维做**  
   `hy-v3.cpp:125-129`：先 `q_norm`/`k_norm` 再 `build_rope`。  
   SGLang 也明确 `qk_norm_policy=2`（QK-Norm before RoPE）：`sglang/srt/models/hunyuan_v3.py:340`。  
   norm weight shape `[128]`，不是 `[4096]`；eps=1e-5。若在 RoPE 后做，或对整 Q 向量做，都会破坏结果。

3. **router 是 sigmoid，不是 softmax；bias 只用于选专家；权重来自未加 bias 的 probs**  
   `llama-graph.cpp:2413`（sigmoid）、`:2432`（`probs + exp_probs_b`）、`:2475`（top-k on biased）、`:2489`（`get_rows(probs, ids)`）。  
   如果直接复用 Qwen3-MoE 的 softmax 路径，路由会完全错误。

4. **route norm 的顺序与 epsilon/clamp**  
   先 top-8 取 `p[I]`，再除以 top-8 的 sum，再乘 2.826：`llama-graph.cpp:2500-2529`。  
   `expert_weights_norm_eps=0` 时 sum 被 clamp 到 `6.103515625e-5`；不是加 `1e-20`。SGLang 用 `1e-20`（`topk.py:119,1114`），极端低概率时会有极小差异。

5. **共享专家没有 gate**  
   `y = y_routed + y_shared`，共享专家不乘任何 router 权重：`hy-v3.cpp:175-183`。  
   `ffn_gate_shexp` 是 SwiGLU 的 gate，不是 MoE router gate；不要误用 sigmoid/softmax。

6. **embedding/output 不 tied；lm_head 精度有参考配置**  
   `config.json:176` `tie_word_embeddings=false`，GGUF 有独立 `output.weight`。  
   HF config `enable_lm_head_fp32=true`（`config.json:11`）；SGLang 的 `LogitsProcessor` 会读取该字段（`sglang/srt/layers/logits_processor.py:520`）。llama.cpp 不读取该字段，但它的 matmul 输出/累加通常是 F32；若你的引擎按 BF16 做 lm_head，logits 会有差异。

7. **所有 norm 权重是 F32，RMSNorm 无 bias**  
   GGUF 实测 48 层 `attn_norm/ffn_norm/attn_q_norm/attn_k_norm` 全为 F32，`output_norm` F32。  
   `ggml_rms_norm` 公式为 `x/sqrt(mean(x²)+eps)*w`：`ggml-cpu/ops.cpp:4263-4268`。

8. **GGUF 反量化 activation 精度是 q8_1**  
   CUDA MMQ/MMVQ 路径会把 F32 activation 量化为 `block_q8_1`（32 元素，8-bit + per-block scale/sum）再做 quantized dot：`ggml-cuda/mmq.cu:115,244-291`、`ggml-common.h:258-268`。  
   因此量化 GGUF 与 BF16/W4A16 参考实现不可能逐 bit 相同；要做严格数值对比，应使用 F16/BF16 或 F32 GGUF。

9. **attention 的 FA 路径会把 F32 的 K/V cast 成 F16**  
   `llama-graph.cpp:3177-3184`；FA 累加为 F32（`:3198`）。非 FA 路径用 F32 `soft_max_ext`。若你的引擎使用 BF16 KV 或不同 KV cache dtype，长上下文 attention 会有差异。

10. **Q 投影输出是 4096，不是 hidden 2048**  
    因为 `head_dim=128 × n_head=32 = 4096`；`attn_output.weight` 输入也是 4096。不要按 `hidden_size` 建 q_proj/o_proj。

11. **MTP 的 `h_nextn` 是 post-final-norm，不是 pre-norm**  
    `hy-v3.cpp:194-200` 在 `output_norm` 之后保存 `h_nextn`；`graph_mtp` 直接对它做 `hnorm`：`hy-v3.cpp:260-266`。  
    如果拿最后一层 pre-norm hidden 喂 MTP，会与参考不一致。

12. **MTP concat 顺序是 `[e_norm, h_norm]`**  
    `hy-v3.cpp:266`；顺序反了 `eh_proj` 的 4096 输入对应关系就错了。

13. **dense/MoE 分支看 tensor 存在性，不看层号**  
    `hy-v3.cpp:148`；如果自建 GGUF 时给 layer0 写了 `ffn_gate_inp`，llama.cpp 会把它当 MoE。反过来，如果 layer1 缺少 `ffn_gate_inp`，会走 dense 并因为缺少 `ffn_gate/up/down` 失败。

14. **`ffn_gate_exps` / `ffn_up_exps` 不要与 `ffn_gate_shexp` 混淆**  
    前者是 128 个 routed experts 的 3D 堆叠；后者是单个共享专家的 2D SwiGLU gate。`build_moe_ffn` 的参数顺序是 `up_exps, gate_exps, down_exps`（`hy-v3.cpp:161-163`），不是字母顺序；调用时不要交换 gate/up。

### 6.2 与 Flint / Qwen3-MoE 的关键不同

| 维度 | HYV3 | Qwen3-MoE | Flint |
|---|---|---|---|
| router | **sigmoid + exp_probs_b** | **softmax**，无 bias | 走同一 `build_moe_ffn`，由 metadata 决定 gating；有 `ffn_exp_probs_b` 可选 |
| top-k 权重 | 取未加 bias 的 `p[I]`，可选 renorm + 2.826 scale | softmax 权重，`norm_w=true` 硬编码 | 同 `build_moe_ffn` 参数 |
| 共享专家 | **有，1×768，直接相加** | 无 | 有，`ffn_gate_shexp/up/down` |
| dense layer0 | **有，6912 intermediate** | 无（Qwen3-MoE 全层 MoE） | 有（`n_layer_dense_lead`） |
| attention sink | **无** | 无 | **有 `attn_sinks`**：`flint.cpp:41,128-130` |
| SWA | **无，全 full attention** | 无 | 有 sliding-window pattern：`flint.cpp` 的 `load_arch_hparams`/`get_rope_params` |
| QK norm | RMSNorm 128 维，RoPE 前 | 同样 RoPE 前（`qwen3moe.cpp:104-113`） | 同样 RoPE 前 |
| `exp_probs_b` | F32 [128]，选择偏置 | 无 | 可选 |
| expert down bf16 amax | 无（`llm_arch_mmid_down_bf16(HY_V3)=false`） | 无 | 有（`llama-arch.cpp:1595-1601` 列出 `LLM_ARCH_FLINT`） |

参考代码位置：

- Qwen3-MoE 的 softmax 路由与 `norm_w=true`：`models/qwen3moe.cpp:129-139`
- Flint 的 attention sink：`models/flint.cpp:41,128-130`
- Flint 的 `ffn_exp_probs_b` 与 `build_moe_ffn`：`models/flint.cpp:151-156`
- `llm_arch_mmid_down_bf16` 包含 `LLM_ARCH_FLINT`：`llama-arch.cpp:1595-1601`

---

## 7. 给复现引擎的最小检查清单

1. `q_proj` 输出必须是 **4096**，`k_proj/v_proj` 输出 **512**，`o_proj` 输入 **4096**。
2. 所有 norm 用 RMSNorm，eps=`1e-5`，无 bias；QK norm 在 RoPE **之前**，按 128 维 head。
3. RoPE 用 **NeoX half-split**，θ=`11158840`，旋转全部 128 维。
4. Router：`sigmoid(W_router x)` → `+ exp_probs_b` 选 top-8 → 用未加 bias 的 sigmoid 值做权重 → 除以 top-8 sum（clamp `6.1035e-5`）→ 乘 `2.826`。
5. 共享专家：`down(silu(gate(x))*up(x))`，**无 gate**，直接加到 routed 输出。
6. layer0 用 6912 dense；layer1–47 用 128 experts ×768 + shared 768。
7. embedding/output 不 tied；`output.weight` 不能省略。
8. MTP 若启用：`[enorm(embed), hnorm(post-final-norm)]` → `eh_proj` → decoder block → `shared_head_norm` → 共享 `output`；`h_nextn` 是 post-final-norm。
9. 当前三个 GGUF 无 MTP，投机解码只能用 ngram/上下文查找。
10. 量化 GGUF 的 q8_1 activation 反量化与 BF16 参考不是 bit-exact；严格对齐时使用 F16/BF16/F32 权重或单独验证量化误差。