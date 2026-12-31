from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.convert.hyv3 import build_model, hyv3_gguf, text_config, validate
from tools.convert.recipe import Recipe
from tools.convert.sources.gguf import GGUFFile, TYPE_IDS, TensorInfo


def _config(**updates):
    value = {
        "architectures": ["HYV3ForCausalLM"], "model_type": "hy_v3",
        "hidden_size": 2048, "vocab_size": 120832, "num_hidden_layers": 48,
        "max_position_embeddings": 262144, "intermediate_size": 6912, "moe_intermediate_size": 768,
        "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
        "first_k_dense_replace": 1, "num_experts": 128, "num_experts_per_tok": 8,
        "expert_hidden_dim": 768, "eos_token_id": 120025,
        "mlp_layer_types": ["dense"] + ["sparse"] * 47, "hidden_act": "silu",
        "attention_bias": False, "qk_norm": True, "tie_word_embeddings": False,
        "moe_router_use_sigmoid": True, "moe_router_enable_expert_bias": True,
        "route_norm": True, "num_shared_experts": 1, "enable_lm_head_fp32": True,
        "rope_parameters": {"rope_type": "default", "rope_theta": 11158840.0},
        "rms_norm_eps": 1e-5, "router_scaling_factor": 2.826,
    }
    value.update(updates)
    return value


def test_hyv3_config_keeps_model_vocab_and_token_domain_distinct():
    source = _config()
    parsed = json.loads(json.dumps(text_config(source)))
    assert source.pop("enable_lm_head_fp32") is True  # fixed for the entire architecture
    assert parsed == {**source, "tokenizer_vocab_size": 120818, "bos_token_id": 120000}


@pytest.mark.parametrize("updates", [
    {"bos_token_id": 120001},
    {"pad_token_id": 0},
    {"tokenizer_vocab_size": 120832},
    {"eos_token_id": 120026},
    {"head_dim": 256},
    {"num_shared_experts": True},
    {"rope_parameters": None},
    {"rope_parameters": {"rope_type": "default"}},
    {"moe_router_enable_expert_bias": False},
    {"enable_lm_head_fp32": False},
    {"rms_norm_eps": 1e-80},
    {"router_scaling_factor": 1e80},
    {"router_scaling_factor": float("nan")},
    {"mlp_layer_types": ["sparse"] * 48},
    {"rope_parameters": {"rope_type": "llama3", "rope_theta": 11158840.0}},
])
def test_hyv3_config_rejects_semantic_mismatch(updates):
    with pytest.raises(ValueError):
        text_config(_config(**updates))


class _FixtureGGUF(GGUFFile):
    """Real geometry with a synthetic row address in each expert block, no large files."""

    def kind(self, role: str, layer: int = -1) -> str:
        """Stored GGUF type of one tensor group; subclasses provide other releases."""
        if role == "down":
            return "Q4_K" if layer <= 3 or layer >= 28 else "IQ3_S"
        return {
            "embedding": "BF16",
            "output": "BF16",
            "query": "Q6_K",
            "key": "Q8_0",
            "value": "Q8_0",
            "attention_output": "Q6_K",
            "dense": "BF16",
            "shared": "BF16",
            "gate_up": "IQ2_S",
        }[role]

    def __init__(self):
        self.path = "fixture.gguf"
        self.kv = {
            "general.architecture": "hy_v3",
            "hy_v3.block_count": 48,
            "hy_v3.context_length": 262144,
            "hy_v3.embedding_length": 2048,
            "hy_v3.feed_forward_length": 6912,
            "hy_v3.attention.head_count": 32,
            "hy_v3.attention.head_count_kv": 4,
            "hy_v3.attention.key_length": 128,
            "hy_v3.attention.value_length": 128,
            "hy_v3.expert_count": 128,
            "hy_v3.expert_used_count": 8,
            "hy_v3.expert_feed_forward_length": 768,
            "hy_v3.expert_shared_feed_forward_length": 768,
            "hy_v3.expert_gating_func": 2,
            "hy_v3.expert_weights_norm": True,
            "hy_v3.rope.freq_base": 11158840.0,
            "hy_v3.attention.layer_norm_rms_epsilon": 9.999999747378752e-06,
            "hy_v3.expert_weights_scale": 2.8259999752044678,
            "tokenizer.ggml.bos_token_id": 120000,
            "tokenizer.ggml.eos_token_id": 120025,
            "tokenizer.ggml.padding_token_id": 120002,
            "tokenizer.ggml.add_bos_token": False,
            "tokenizer.ggml.add_eos_token": False,
            "tokenizer.ggml.merges": ["a b", "c d"],
            "tokenizer.chat_template": "{{ messages }}",
        }
        self.tensors = {}
        self.data_offset = self.file_bytes = 0

        def tensor(name, kind, *shape):
            info = TensorInfo(name, shape, TYPE_IDS[kind], self.file_bytes)
            self.tensors[name] = info
            self.file_bytes += info.nbytes

        tensor("token_embd.weight", self.kind("embedding"), 120832, 2048)
        tensor("output.weight", self.kind("output"), 120832, 2048)
        tensor("output_norm.weight", "F32", 2048)
        for layer in range(48):
            p = f"blk.{layer}."
            tensor(p + "attn_q.weight", self.kind("query", layer), 4096, 2048)
            tensor(p + "attn_k.weight", self.kind("key", layer), 512, 2048)
            tensor(p + "attn_v.weight", self.kind("value", layer), 512, 2048)
            tensor(p + "attn_output.weight", self.kind("attention_output", layer), 2048, 4096)
            for name in ("attn_q_norm", "attn_k_norm"):
                tensor(p + name + ".weight", "F32", 128)
            for name in ("attn_norm", "ffn_norm"):
                tensor(p + name + ".weight", "F32", 2048)
            if layer == 0:
                tensor(p + "ffn_gate.weight", self.kind("dense", layer), 6912, 2048)
                tensor(p + "ffn_up.weight", self.kind("dense", layer), 6912, 2048)
                tensor(p + "ffn_down.weight", self.kind("dense", layer), 2048, 6912)
                continue
            tensor(p + "ffn_gate_inp.weight", "F32", 128, 2048)
            tensor(p + "exp_probs_b", "F32", 128)
            for name in ("gate", "up"):
                tensor(p + f"ffn_{name}_exps.weight", self.kind("gate_up", layer), 128, 768, 2048)
                tensor(p + f"ffn_{name}_shexp.weight", self.kind("shared", layer), 768, 2048)
            tensor(p + "ffn_down_exps.weight", self.kind("down", layer), 128, 2048, 768)
            tensor(p + "ffn_down_shexp.weight", self.kind("shared", layer), 2048, 768)

    def tensor_bytes(self, name, byte_begin=0, byte_end=None):
        info = self.info(name)
        end = info.nbytes if byte_end is None else byte_end
        assert 0 <= byte_begin <= end <= info.nbytes
        assert end - byte_begin <= 4 << 20, "unexpected eager materialization"
        data = np.zeros(end - byte_begin, dtype=np.uint8)
        if info.type_name == "IQ2_S":
            # Every block includes a bank tag and a flattened row, including the last block.
            row_bytes = info.nbytes // int(np.prod(info.shape[:-1]))
            matrix = data.reshape(-1, row_bytes // 82, 82)
            matrix[:, :, 0] = 2 if "_up_" in name else 1
            indices = np.arange(byte_begin // row_bytes, end // row_bytes, dtype="<u4")
            matrix[:, :, -4:] = indices.view(np.uint8).reshape(-1, 1, 4)
        return data


class _ApexMiniGGUF(_FixtureGGUF):
    """APEX-I Mini's stored types: Q3_K/Q4_K/Q5_K/Q6_K and IQ2_S routed banks."""

    def kind(self, role: str, layer: int = -1) -> str:
        if role == "embedding":
            return "Q3_K"
        if role == "output":
            return "Q6_K"
        if role in ("query", "key", "value", "attention_output"):
            return "Q4_K" if layer <= 2 or layer >= 45 else "Q3_K"
        if role == "dense":
            return "Q5_K"
        if role == "shared":
            return "Q5_K" if layer <= 4 or layer >= 43 else "Q4_K"
        if role in ("gate_up", "down"):
            return "Q3_K" if layer <= 9 or layer >= 38 else "IQ2_S"
        return super().kind(role, layer)


class _ApexCompactGGUF(_FixtureGGUF):
    """APEX-I Compact's stored types: Q3_K/Q4_K/Q6_K."""

    def kind(self, role: str, layer: int = -1) -> str:
        if role == "embedding":
            return "Q4_K"
        if role == "output":
            return "Q6_K"
        if role in ("query", "key", "value", "attention_output"):
            return "Q4_K"
        if role in ("dense", "shared"):
            return "Q6_K"
        if role in ("gate_up", "down"):
            return "Q4_K" if layer <= 4 or layer >= 43 else "Q3_K"
        return super().kind(role, layer)


def _resources(gguf, root):
    tokens = [str(i) for i in range(120832)]
    gguf.kv["tokenizer.ggml.tokens"] = tokens
    tokenizer = {
        "model": {"type": "BPE", "vocab": {str(i): i for i in range(120000)},
                  "merges": [["a", "b"], ["c", "d"]]},
        "added_tokens": [
            {"id": i, "content": str(i), "special": i != 120044} for i in range(120000, 120818)
        ],
    }
    files = {
        "tokenizer.json": tokenizer,
        "tokenizer_config.json": {"bos_token": "120000", "eos_token": "120025", "pad_token": "120002"},
        "generation_config.json": {"bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002},
    }
    for name, value in files.items():
        (root / name).write_text(json.dumps(value), encoding="utf-8")
    (root / "chat_template.jinja").write_bytes(b"{{ messages }}")
    return SimpleNamespace(config=_config(), root=root)


@pytest.fixture
def gguf_resources(tmp_path):
    gguf = _FixtureGGUF()
    return _resources(gguf, tmp_path), gguf


_APEX_MINI_FORMATS = {
    "text/token_embedding": "gguf_q3_k",
    "text/output_head": "gguf_q6_k",
    "text/layers/0/mlp/gate": "gguf_q5_k",
    "text/layers/0/mlp/up": "gguf_q5_k",
    "text/layers/0/mlp/down": "gguf_q5_k",
    "text/layers/0/attention/query": "gguf_q4_k",
    "text/layers/0/attention/output": "gguf_q4_k",
    "text/layers/3/attention/query": "gguf_q3_k",
    "text/layers/3/attention/output": "gguf_q3_k",
    "text/layers/4/moe/shared_gate": "gguf_q5_k",
    "text/layers/4/moe/shared_down": "gguf_q5_k",
    "text/layers/10/moe/gate_up": "gguf_iq2_s",
    "text/layers/10/moe/down": "gguf_iq2_s",
    "text/layers/30/moe/shared_gate": "gguf_q4_k",
    "text/layers/30/moe/shared_down": "gguf_q4_k",
    "text/layers/44/moe/gate_up": "gguf_q3_k",
    "text/layers/44/moe/down": "gguf_q3_k",
    "text/layers/44/moe/shared_gate": "gguf_q5_k",
    "text/layers/45/attention/query": "gguf_q4_k",
}

_APEX_COMPACT_FORMATS = {
    "text/token_embedding": "gguf_q4_k",
    "text/output_head": "gguf_q6_k",
    "text/layers/0/mlp/gate": "gguf_q6_k",
    "text/layers/0/mlp/up": "gguf_q6_k",
    "text/layers/0/mlp/down": "gguf_q6_k",
    "text/layers/0/attention/query": "gguf_q4_k",
    "text/layers/30/attention/query": "gguf_q4_k",
    "text/layers/30/attention/output": "gguf_q4_k",
    "text/layers/4/moe/gate_up": "gguf_q4_k",
    "text/layers/4/moe/down": "gguf_q4_k",
    "text/layers/5/moe/gate_up": "gguf_q3_k",
    "text/layers/5/moe/down": "gguf_q3_k",
    "text/layers/30/moe/shared_gate": "gguf_q6_k",
    "text/layers/30/moe/shared_down": "gguf_q6_k",
    "text/layers/43/moe/gate_up": "gguf_q4_k",
}

_APEX_PROFILES = [
    pytest.param((_ApexMiniGGUF, _APEX_MINI_FORMATS), id="mini"),
    pytest.param((_ApexCompactGGUF, _APEX_COMPACT_FORMATS), id="compact"),
]


@pytest.fixture(params=_APEX_PROFILES)
def apex_gguf_resources(request, tmp_path):
    factory, expected = request.param
    gguf = factory()
    return _resources(gguf, tmp_path), gguf, expected


def _retype(gguf, name, kind):
    """Change one fixture tensor's type and re-lay its synthetic offsets for the new size."""
    gguf.tensors[name] = replace(gguf.info(name), type_id=TYPE_IDS[kind])
    offset = 0
    for tensor_name in list(gguf.tensors):
        info = gguf.tensors[tensor_name]
        gguf.tensors[tensor_name] = replace(info, offset=offset)
        offset += info.nbytes
    gguf.file_bytes = offset


def _binding_object(binding):
    return binding["object"] if "object" in binding else binding["parts"][0]["object"]


def test_hyv3_mixed_recipe_and_interleaved_expert_banks(gguf_resources):
    base, gguf = gguf_resources
    model = build_model(base, gguf)
    assert model.token_count == 120818 and 120044 not in model.special_token_ids
    recipe = Recipe(model)
    hyv3_gguf(model, recipe, {"gguf": gguf})
    plan = recipe.prepare(device="cpu")
    assert (len(gguf.tensors), len(plan.bindings), len(plan.weights)) == (766, 719, 671)
    specs = {job.spec.id: job.spec for job in plan.weights}
    for prefix, width in (("0/mlp/", 6912), ("1/moe/shared_", 768)):
        gate, up = [plan.bindings["text/layers/" + prefix + name]["parts"][0] for name in ("gate", "up")]
        assert gate["object"] == up["object"]
        assert specs[gate["object"]].format == "bf16"
        assert tuple(gate["range"]) == (0, width * 2048)
        assert tuple(up["range"]) == (width * 2048, 2 * width * 2048)
    for layer, fmt in ((3, "gguf_q4_k"), (4, "gguf_iq3_s"), (27, "gguf_iq3_s"), (28, "gguf_q4_k")):
        down = plan.bindings[f"text/layers/{layer}/moe/down"]["object"]
        assert specs[down].format == fmt
    uses = {item["parameter"]: item["activation_policy"] for item in plan.uses}
    assert uses["text/layers/0/mlp/up"] == "A16Only"
    assert uses["text/layers/1/moe/gate_up"] == "AllowA8"
    source = model.parameters["text/layers/1/moe/gate_up"].source
    assert source.shape == (196608, 2048)
    for begin, end in ((0, 1), (767, 770), (1534, 1540), (2275, 4552), (196604, 196608)):
        encoded = source.read_encoded(begin, end)
        assert encoded.format == "gguf_iq2_s"
        blocks = encoded.codes.numpy().reshape(end - begin, 8, 82)
        expected = np.zeros_like(blocks)
        for row, index in enumerate(range(begin, end)):
            expert, local = divmod(index, 1536)
            expected[row, :, 0] = 1 if local < 768 else 2
            raw = expert * 768 + local % 768
            expected[row, :, -4:] = list(raw.to_bytes(4, "little"))
        np.testing.assert_array_equal(blocks, expected)


def test_hyv3_apex_formats_build_and_plan(apex_gguf_resources):
    base, gguf, expected = apex_gguf_resources
    validate(gguf, text_config(base.config))
    model = build_model(base, gguf)
    assert len(model.parameters) == 719
    recipe = Recipe(model)
    hyv3_gguf(model, recipe, {"gguf": gguf})
    plan = recipe.prepare(device="cpu")
    assert (len(gguf.tensors), len(plan.bindings), len(plan.weights)) == (766, 719, 575)
    specs = {job.spec.id: job.spec for job in plan.weights}
    for name, expected_format in expected.items():
        assert specs[_binding_object(plan.bindings[name])].format == expected_format, name
    for layer in (0, 30):
        attention = [
            _binding_object(plan.bindings[f"text/layers/{layer}/attention/{role}"])
            for role in ("query", "key", "value")
        ]
        assert attention[0] == attention[1] == attention[2]
        prefix = "mlp/" if layer == 0 else "moe/shared_"
        gate = _binding_object(plan.bindings[f"text/layers/{layer}/{prefix}gate"])
        up = _binding_object(plan.bindings[f"text/layers/{layer}/{prefix}up"])
        assert gate == up


@pytest.mark.parametrize("field, bad", [
    ("hy_v3.expert_weights_norm", 1),
    ("hy_v3.attention.layer_norm_rms_epsilon", 1.0001e-5),
    ("tokenizer.ggml.eos_token_id", 120026),
    ("tokenizer.ggml.add_bos_token", True),
])
def test_hyv3_gguf_header_must_agree_with_source(field, bad):
    gguf = _FixtureGGUF()
    gguf.kv[field] = bad
    with pytest.raises(ValueError, match=field):
        validate(gguf, text_config(_config()))


@pytest.mark.parametrize("problem", ["missing", "unexpected", "shape", "type", "overlapping", "truncated"])
def test_hyv3_rejects_bad_inventory_before_reading_weights(problem):
    gguf = _FixtureGGUF()
    name = "blk.4.ffn_down_exps.weight"
    info = gguf.info(name)
    if problem == "missing":
        del gguf.tensors["blk.47.exp_probs_b"]
    elif problem == "unexpected":
        gguf.tensors["nextn.weight"] = info
    elif problem == "shape":
        gguf.tensors[name] = replace(info, shape=(128, 768, 2048))  # Same number of elements.
    elif problem == "type":
        # BF16 is the only legal type of the last shared down projection; IQ2_S is not.
        name = "blk.47.ffn_down_shexp.weight"
        info = gguf.info(name)
        gguf.tensors[name] = replace(info, type_id=TYPE_IDS["IQ2_S"])
    elif problem == "overlapping":
        gguf.tensors[name] = replace(info, offset=0)
    else:
        gguf.file_bytes -= 1
    with pytest.raises(ValueError, match="expected BF16" if problem == "type" else problem):
        validate(gguf, text_config(_config()))


@pytest.mark.parametrize("factory, gate, up, first, second", [
    pytest.param(_ApexMiniGGUF, "blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight",
                 "Q3_K", "IQ2_S", id="mini"),
    pytest.param(_ApexCompactGGUF, "blk.4.ffn_gate_exps.weight", "blk.4.ffn_up_exps.weight",
                 "Q4_K", "Q3_K", id="compact"),
])
def test_hyv3_rejects_gate_up_format_mismatch(factory, gate, up, first, second):
    gguf = factory()
    assert gguf.info(gate).type_name == gguf.info(up).type_name == first
    _retype(gguf, up, second)
    # Geometry, coverage and data extents stay valid; only the pair's formats disagree.
    with pytest.raises(
        ValueError,
        match=("the routed gate and up banks must share one GGUF format, "
               f"got {first} and {second}"),
    ):
        validate(gguf, text_config(_config()))


@pytest.mark.parametrize("factory", [_ApexMiniGGUF, _ApexCompactGGUF])
def test_hyv3_rejects_format_outside_the_allowed_set(factory):
    gguf = factory()
    _retype(gguf, "token_embd.weight", "F16")
    with pytest.raises(
        ValueError, match=r"token_embd\.weight: expected BF16 or Q3_K or Q4_K, got F16"
    ):
        validate(gguf, text_config(_config()))


@pytest.mark.parametrize("factory", [_ApexMiniGGUF, _ApexCompactGGUF])
def test_hyv3_rejects_apex_shape_mismatch(factory):
    gguf = factory()
    name = "blk.10.ffn_gate_exps.weight"
    info = gguf.info(name)
    gguf.tensors[name] = replace(info, shape=(128, 512, 3072))  # Same number of elements.
    with pytest.raises(
        ValueError,
        match=r"blk\.10\.ffn_gate_exps\.weight: expected shape \(128, 768, 2048\), "
              r"got \(128, 512, 3072\)",
    ):
        validate(gguf, text_config(_config()))


@pytest.mark.parametrize("problem", ["token 7", "token 120025", "BPE merge", "template", "eos token"])
def test_hyv3_rejects_sidecar_drift_even_when_vocab_size_matches(gguf_resources, problem):
    base, gguf = gguf_resources
    if problem.startswith("token "):
        gguf.kv["tokenizer.ggml.tokens"][int(problem.split()[1])] = "different"
    elif problem == "BPE merge":
        gguf.kv["tokenizer.ggml.merges"].reverse()
    elif problem == "template":
        gguf.kv["tokenizer.chat_template"] = "other"
    else:
        path = base.root / "generation_config.json"
        generation = json.loads(path.read_bytes())
        generation["eos_token_id"] = 120026
        path.write_text(json.dumps(generation), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        build_model(base, gguf)
