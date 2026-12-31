"""HY-MT3 (HYV3ForCausalLM) from llama.cpp's mixed IQ2 GGUF.

The text model keeps the stored blocks and direct BF16/FP32 values. The two routed
input banks become [expert, gate/up, row, column], read a chunk of rows at a time.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import numpy as np
import torch

from .gguf_blocks import bf16_source, block_format, block_source, dequantize_blocks
from .methods import cast_direct, import_encoded
from .model import Model, Parameter
from .resources import token_domain
from .sources.gguf import GGUFFile
from .sources.logical import EncodedRows, LogicalSource, array_source
from .ternary import _flat, rows

ARCHITECTURES = ("HYV3ForCausalLM",)
RESOURCES = (
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"
)
LAYERS = 48
HIDDEN = 2048
WIDTH = 768
EXPERTS = 128
VOCAB = 120832
TOKEN_COUNT = 120818
BOS = 120000
EOS = 120025
PAD = 120002


def text_config(source: dict) -> dict:
    if source.get("architectures") != list(ARCHITECTURES) or source.get("model_type") != "hy_v3":
        raise ValueError("expected HYV3ForCausalLM / hy_v3")
    expected = {
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "num_hidden_layers": LAYERS,
        "max_position_embeddings": 262144,
        "intermediate_size": 6912,
        "moe_intermediate_size": WIDTH,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "first_k_dense_replace": 1,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 8,
        "expert_hidden_dim": WIDTH,
        "num_shared_experts": 1,
        "eos_token_id": EOS,
    }
    for key, value in expected.items():
        if type(source.get(key)) is not int or source[key] != value:
            raise ValueError(f"HYV3 {key} unsupported: {source.get(key)!r}")
    for key, value in (("bos_token_id", BOS), ("pad_token_id", PAD), ("tokenizer_vocab_size", TOKEN_COUNT)):
        if key in source and (type(source[key]) is not int or source[key] != value):
            raise ValueError(f"HYV3 {key} unsupported: {source[key]!r}")
    if source.get("mlp_layer_types") != ["dense"] + ["sparse"] * (LAYERS - 1):
        raise ValueError("HYV3 requires one dense then 47 sparse layers")
    if source.get("enable_lm_head_fp32") is not True:
        raise ValueError("HYV3 requires the release's FP32 output projection")
    switches = {
        "attention_bias": False,
        "qk_norm": True,
        "tie_word_embeddings": False,
        "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True,
        "route_norm": True,
    }
    if source.get("hidden_act") != "silu" or any(source.get(k) is not v for k, v in switches.items()):
        raise ValueError("unsupported HYV3 attention/MoE semantics")
    rope = source.get("rope_parameters")
    if not isinstance(rope, dict) or rope.get("rope_type") != "default":
        raise ValueError("HYV3 requires default RoPE")
    theta = rope.get("rope_theta")
    eps = source.get("rms_norm_eps")
    scale = source.get("router_scaling_factor")
    for value in (theta, eps, scale):
        if type(value) not in (int, float) or not 0 < value <= float(np.finfo(np.float32).max):
            raise ValueError("invalid HYV3 numeric config")
        if np.float32(value) == 0:
            raise ValueError("HYV3 numeric config underflows FP32")
    return {
        **expected,
        **switches,
        "model_type": "hy_v3",
        "architectures": list(ARCHITECTURES),
        "mlp_layer_types": list(source["mlp_layer_types"]),
        "hidden_act": "silu",
        "rms_norm_eps": eps,
        "router_scaling_factor": scale,
        "rope_parameters": {"rope_type": "default", "rope_theta": theta},
        "bos_token_id": BOS,
        "tokenizer_vocab_size": TOKEN_COUNT,
    }


@dataclass(frozen=True, slots=True)
class _Weight:
    """One logical operand and the original GGUF shape of each source tensor.

    ``kinds`` holds every GGUF storage the releases use for the operand. The exact type of each
    tensor is read from the file: a release may keep any of these in one file, one layer range at
    a time, as the APEX builds do.
    """

    name: str
    tensor: str
    shape: tuple[int, ...]
    kinds: tuple[str, ...]
    activation: str | None = None
    up: str | None = None


def _weights() -> Iterator[_Weight]:
    # The IQ2 release keeps the token table and output head BF16. The APEX releases store the
    # table as Q3_K/Q4_K and the head as Q6_K blocks.
    yield _Weight("text/token_embedding", "token_embd.weight", (VOCAB, HIDDEN),
                  ("BF16", "Q3_K", "Q4_K"))
    yield _Weight("text/output_head", "output.weight", (VOCAB, HIDDEN), ("BF16", "Q6_K"),
                  "text/final_hidden")
    yield _Weight("text/final_norm", "output_norm.weight", (HIDDEN,), ("F32",))
    for layer in range(LAYERS):
        root = f"text/layers/{layer}/"
        block = f"blk.{layer}."
        attn = root + "attention/"
        for name, tensor, width, kinds in (
            ("query", "attn_q", 4096, ("Q6_K", "Q4_K", "Q3_K")),
            ("key", "attn_k", 512, ("Q8_0", "Q4_K", "Q3_K")),
            ("value", "attn_v", 512, ("Q8_0", "Q4_K", "Q3_K")),
        ):
            yield _Weight(attn + name, block + tensor + ".weight", (width, HIDDEN), kinds,
                          root + "mixer_input")
        yield _Weight(attn + "output", block + "attn_output.weight", (HIDDEN, 4096),
                      ("Q6_K", "Q4_K", "Q3_K"), root + "attention_output")
        yield _Weight(attn + "query_norm", block + "attn_q_norm.weight", (128,), ("F32",))
        yield _Weight(attn + "key_norm", block + "attn_k_norm.weight", (128,), ("F32",))
        yield _Weight(root + "input_norm", block + "attn_norm.weight", (HIDDEN,), ("F32",))
        yield _Weight(root + "ffn_norm", block + "ffn_norm.weight", (HIDDEN,), ("F32",))
        if layer == 0:
            for name in ("gate", "up"):
                yield _Weight(root + "mlp/" + name, block + f"ffn_{name}.weight", (6912, HIDDEN),
                              ("BF16", "Q5_K", "Q4_K", "Q6_K"), root + "mlp_input")
            yield _Weight(root + "mlp/down", block + "ffn_down.weight", (HIDDEN, 6912),
                          ("BF16", "Q5_K", "Q4_K", "Q6_K"), root + "mlp_product")
            continue
        moe = root + "moe/"
        yield _Weight(moe + "router", block + "ffn_gate_inp.weight", (EXPERTS, HIDDEN), ("F32",))
        yield _Weight(moe + "router_bias", block + "exp_probs_b", (EXPERTS,), ("F32",))
        yield _Weight(moe + "gate_up", block + "ffn_gate_exps.weight", (EXPERTS, WIDTH, HIDDEN),
                      ("IQ2_S", "Q3_K", "Q4_K", "Q5_K", "Q6_K"), moe + "input",
                      up=block + "ffn_up_exps.weight")
        yield _Weight(moe + "down", block + "ffn_down_exps.weight", (EXPERTS, HIDDEN, WIDTH),
                      ("IQ2_S", "IQ3_S", "Q3_K", "Q4_K", "Q5_K", "Q6_K"), moe + "product")
        for name in ("gate", "up"):
            yield _Weight(moe + "shared_" + name, block + f"ffn_{name}_shexp.weight",
                          (WIDTH, HIDDEN), ("BF16", "Q5_K", "Q4_K", "Q6_K"), moe + "input")
        yield _Weight(moe + "shared_down", block + "ffn_down_shexp.weight", (HIDDEN, WIDTH),
                      ("BF16", "Q5_K", "Q4_K", "Q6_K"), moe + "shared_product")


def validate(gguf: GGUFFile, config: dict) -> None:
    expected = {
        "general.architecture": "hy_v3",
        "hy_v3.block_count": LAYERS,
        "hy_v3.context_length": config["max_position_embeddings"],
        "hy_v3.embedding_length": HIDDEN,
        "hy_v3.feed_forward_length": config["intermediate_size"],
        "hy_v3.attention.head_count": config["num_attention_heads"],
        "hy_v3.attention.head_count_kv": config["num_key_value_heads"],
        "hy_v3.attention.key_length": config["head_dim"],
        "hy_v3.attention.value_length": config["head_dim"],
        "hy_v3.expert_count": EXPERTS,
        "hy_v3.expert_used_count": config["num_experts_per_tok"],
        "hy_v3.expert_feed_forward_length": WIDTH,
        "hy_v3.expert_shared_feed_forward_length": WIDTH,
        "hy_v3.expert_gating_func": 2,
        "hy_v3.expert_weights_norm": True,
        "tokenizer.ggml.bos_token_id": BOS,
        "tokenizer.ggml.eos_token_id": EOS,
        "tokenizer.ggml.padding_token_id": PAD,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
    }
    for key, value in expected.items():
        actual = gguf.kv.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{key} mismatch: {actual!r} != {value!r}")
    # GGUF stores FP32. Compare at the exact precision the native model consumes.
    numeric = {
        "hy_v3.rope.freq_base": config["rope_parameters"]["rope_theta"],
        "hy_v3.attention.layer_norm_rms_epsilon": config["rms_norm_eps"],
        "hy_v3.expert_weights_scale": config["router_scaling_factor"],
    }
    for key, value in numeric.items():
        actual = gguf.kv.get(key)
        if type(actual) not in (float, int) or np.float32(actual) != np.float32(value):
            raise ValueError(f"{key} mismatch: {actual!r} != {value!r}")

    # Validate coverage before reading even the small direct tensors. A routed
    # gate/up binding consumes two complete GGUF banks with matching geometries.
    tensors = {}
    for weight in _weights():
        tensors[weight.tensor] = weight
        if weight.up is not None:
            tensors[weight.up] = weight
    if tensors.keys() != gguf.tensors.keys():
        missing = sorted(tensors.keys() - gguf.tensors.keys())
        extra = sorted(gguf.tensors.keys() - tensors.keys())
        raise ValueError(
            f"GGUF tensor coverage mismatch: missing {missing[:5]}, unexpected {extra[:5]}"
        )
    end = 0
    for info in sorted(gguf.tensors.values(), key=lambda item: item.offset):
        weight = tensors[info.name]
        if info.type_name not in weight.kinds:
            raise ValueError(
                f"{info.name}: expected {' or '.join(weight.kinds)}, got {info.type_name}"
            )
        if weight.up is not None and info.name == weight.tensor:
            up = gguf.info(weight.up)
            if up.type_id != info.type_id:
                raise ValueError(
                    f"{weight.tensor} and {weight.up}: the routed gate and up banks must share "
                    f"one GGUF format, got {info.type_name} and {up.type_name}"
                )
        if tuple(info.shape) != weight.shape:
            raise ValueError(f"{info.name}: expected shape {weight.shape}, got {info.shape}")
        if info.offset < end:
            raise ValueError(f"{info.name}: overlapping GGUF tensor data")
        end = info.offset + info.nbytes
    if gguf.data_bytes_available < end:
        raise ValueError(
            f"{gguf.path}: GGUF tensor data is truncated ({gguf.data_bytes_available} < {end})"
        )


def _tokenizer(gguf: GGUFFile, payloads: dict[str, bytes]) -> tuple[int, tuple[int, ...]]:
    tokenizer = json.loads(payloads["resource/text/tokenizer.json"])
    config = json.loads(payloads["resource/text/tokenizer_config.json"])
    generation = json.loads(payloads["resource/text/generation_config.json"])
    count, special = token_domain(tokenizer, config, VOCAB)
    if count != TOKEN_COUNT:
        raise ValueError(f"expected {TOKEN_COUNT} tokenizer IDs, got {count}")
    tokens = gguf.kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or len(tokens) != VOCAB:
        raise ValueError(f"expected {VOCAB} GGUF token rows, including padding")

    # The last fourteen GGUF rows are padding. The deployment sidecar owns special
    # flags (some tool markers are ordinary tokens there), while every ID must agree.
    def check_token(index: int, content: str) -> None:
        if tokens[index] != content:
            raise ValueError(f"GGUF token {index} differs from sidecar")

    model = tokenizer["model"]
    for content, index in model["vocab"].items():
        check_token(index, content)
    for entry in tokenizer.get("added_tokens", []):
        check_token(entry["id"], entry["content"])
    for index, entry in config.get("added_tokens_decoder", {}).items():
        check_token(int(index), entry["content"])
    for role, index in (("bos", BOS), ("eos", EOS), ("pad", PAD)):
        if generation.get(role + "_token_id") != index or config.get(role + "_token") != tokens[index]:
            raise ValueError(f"HYV3 {role} token disagrees with the deployment resources")
    merges = model.get("merges")
    if model.get("type") != "BPE" or not isinstance(merges, list):
        raise ValueError("HYV3 requires a BPE tokenizer with merge rules")
    rules = [" ".join(m) if isinstance(m, list) else m for m in merges]
    if rules != gguf.kv.get("tokenizer.ggml.merges"):
        raise ValueError("GGUF BPE merge rules differ from sidecar")
    template = gguf.kv.get("tokenizer.chat_template")
    sidecar = payloads["resource/text/chat_template.jinja"]
    if not isinstance(template, str) or template.encode() != sidecar:
        raise ValueError("GGUF template differs from sidecar")
    return count, special


def _gate_up(gguf: GGUFFile, gate: str, up: str) -> LogicalSource:
    """Map flattened [expert, gate/up, row] ranges to the two original GGUF banks."""
    if gguf.info(gate).type_id != gguf.info(up).type_id:
        raise ValueError(
            f"{gate} and {up}: the routed gate and up banks must share one GGUF format"
        )
    fmt = block_format(gguf, gate)
    empty = torch.empty(0, dtype=torch.float16)

    def blocks(begin: int, end: int) -> np.ndarray:
        parts = []
        while begin < end:
            bank, row = divmod(begin, WIDTH)
            expert, side = divmod(bank, 2)
            count = min(end - begin, WIDTH - row)
            first = expert * WIDTH + row
            parts.append(gguf.read_blocks(up if side else gate, first, first + count))
            begin += count
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def encoded(begin: int, end: int) -> EncodedRows:
        return EncodedRows(fmt, torch.from_numpy(blocks(begin, end)), empty)

    def values(begin: int, end: int) -> torch.Tensor:
        return dequantize_blocks(gguf.info(gate).type_id, blocks(begin, end))

    return LogicalSource((EXPERTS * 2 * WIDTH, HIDDEN), f"{gate}+{up}", _flat(values, HIDDEN), encoded)


def _parameter(gguf: GGUFFile, weight: _Weight) -> Parameter:
    """The logical source of the stored type the file actually holds."""
    kind = gguf.info(weight.tensor).type_name
    if kind not in weight.kinds:
        raise ValueError(
            f"{weight.tensor}: expected {' or '.join(weight.kinds)}, got {kind}"
        )
    direct_format = "bf16"
    if kind == "F32":
        direct_format = "fp32"
        source = array_source(torch.from_numpy(gguf.read_direct(weight.tensor)), weight.tensor)
    elif kind == "BF16":
        source = bf16_source(gguf, weight.tensor, weight.shape)
    elif weight.up is not None:
        source = _gate_up(gguf, weight.tensor, weight.up)
    else:
        shape = (prod(weight.shape[:-1]), weight.shape[-1])
        source = block_source(gguf, weight.tensor, shape, rows())
    inputs = (weight.activation,) if weight.activation else ()
    return Parameter(weight.name, source.shape, source, inputs=inputs, direct_format=direct_format)


def build_model(base, gguf: GGUFFile, *, resource_overrides=None) -> Model:
    config = text_config(base.config)
    validate(gguf, config)
    refs = {role: f"resource/text/{role}" for role in RESOURCES}
    payloads = {}
    for role, object_id in refs.items():
        path = Path((resource_overrides or {}).get(role, base.root / role))
        payloads[object_id] = path.read_bytes()
        if not payloads[object_id]:
            raise ValueError(f"{path}: empty resource")
    count, special = _tokenizer(gguf, payloads)
    model = Model(
        {"text": {"config": config, "resources": refs}},
        resources=payloads,
        token_count=count,
        special_token_ids=special,
    )
    for weight in _weights():
        model.add(_parameter(gguf, weight))
    return model


def hyv3_gguf(model: Model, recipe, sources) -> None:
    """Import the original GGML blocks and group direct gate/up pairs by input."""
    if model.config.get("architectures") != list(ARCHITECTURES):
        raise ValueError("hyv3_gguf requires HYV3")
    formats = {}
    for name, parameter in model.parameters.items():
        source = parameter.source
        if source.read_encoded is None:
            formats[name] = parameter.direct_format
            recipe.assign(name, format=parameter.direct_format, method=cast_direct, source=source)
        else:
            fmt = source.read_encoded(0, 1).format
            formats[name] = fmt
            recipe.assign(name, format=fmt, method=import_encoded, source=source,
                          activation_policy="AllowA8" if parameter.projection else None)
    for layer in range(LAYERS):
        root = f"text/layers/{layer}/"
        projections = [root + "attention/" + name for name in ("query", "key", "value")]
        if len({formats[name] for name in projections}) == 1:
            recipe.group(projections)
        prefix = root + ("mlp/" if layer == 0 else "moe/shared_")
        pair = [prefix + "gate", prefix + "up"]
        if formats[pair[0]] == formats[pair[1]]:
            recipe.group(pair)


RECIPES = {"hyv3_gguf": hyv3_gguf}
