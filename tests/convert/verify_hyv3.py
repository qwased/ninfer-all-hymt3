"""Byte-compare a HY-MT3 GGUF (IQ2 or APEX) with the weights of its converted v3 artifact.

Run with python -m tests.convert.verify_hyv3 --gguf PATH --artifact PATH --manifest PATH.
The expected binding names and row ordering are independent of the converter. GGML blocks
are compared whole, including their stored scales, without expanding either model in RAM.
Every stored format the releases use is accepted; a parameter shared with another (a packed
dense gate/up object, or a grouped q/k/v object) is compared at its own element range.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path

import numpy as np

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject, binding_parts
from tools.convert.sources.gguf import GGUFFile


def _bindings():
    """Map each GGUF tensor to one complete binding or one side of a routed pair."""
    yield "token_embd.weight", "text/token_embedding", None
    yield "output.weight", "text/output_head", None
    yield "output_norm.weight", "text/final_norm", None
    for layer in range(48):
        block = f"blk.{layer}."
        prefix = f"text/layers/{layer}/"
        for tensor, target in (
            ("attn_q", "attention/query"),
            ("attn_k", "attention/key"),
            ("attn_v", "attention/value"),
            ("attn_output", "attention/output"),
            ("attn_q_norm", "attention/query_norm"),
            ("attn_k_norm", "attention/key_norm"),
            ("attn_norm", "input_norm"),
            ("ffn_norm", "ffn_norm"),
        ):
            yield block + tensor + ".weight", prefix + target, None
        if layer == 0:
            for name in ("gate", "up", "down"):
                yield block + f"ffn_{name}.weight", prefix + "mlp/" + name, None
            continue
        moe = prefix + "moe/"
        yield block + "ffn_gate_inp.weight", moe + "router", None
        yield block + "exp_probs_b", moe + "router_bias", None
        yield block + "ffn_gate_exps.weight", moe + "gate_up", 0
        yield block + "ffn_up_exps.weight", moe + "gate_up", 1
        yield block + "ffn_down_exps.weight", moe + "down", None
        for name in ("gate", "up", "down"):
            yield block + f"ffn_{name}_shexp.weight", moe + "shared_" + name, None


def _row_shape(info) -> tuple[int, int, int]:
    """Elements per block, block bytes and bytes per row of one stored GGUF tensor."""
    if info.type_name == "F32":
        per, size = 1, 4
    elif info.type_name == "BF16":
        per, size = 1, 2
    else:
        block = GGUF_FORMATS_BY_TYPE[info.type_id]
        per, size = block.block_elements, block.block_bytes
    k = info.shape[-1]
    if k % per:
        raise ValueError(f"{info.name}: columns {k} are not whole {per}-value blocks")
    return per, size, k // per * size


def _compare(gguf: GGUFFile, artifact: Artifact, name: str, target: str, side: int | None) -> dict:
    info = gguf.info(name)
    binding = artifact.directory.bindings[target]
    parts = binding_parts(binding, artifact.by_id, target)
    if len(parts) != 1:
        raise ValueError(f"{target}: expected one contiguous binding")
    object_id, begin, end = parts[0]
    obj = artifact.object(object_id)
    fmt = {"F32": "fp32", "BF16": "bf16"}.get(info.type_name, "gguf_" + info.type_name.lower())
    layout = "gguf_blocks_v1" if fmt.startswith("gguf_") else "contiguous_le_v1"
    if not isinstance(obj, TensorObject) or (obj.format, obj.layout) != (fmt, layout):
        raise ValueError(f"{name} -> {target}: expected {fmt} in {layout}, got {obj}")
    per, size, row_bytes = _row_shape(info)
    if obj.shape[-1] != info.shape[-1] or obj.bytes != prod(obj.shape) // per * size:
        raise ValueError(f"{name} -> {target}: {obj.shape} is not a matrix of K={info.shape[-1]}")
    if len(info.shape) == 1:
        if tuple(obj.shape) != tuple(info.shape) or (begin, end) != (0, info.elements):
            raise ValueError(f"{name} -> {target}: vector binding differs from its tensor")
        raw = gguf.tensor_bytes(name, 0, info.nbytes)
        actual = np.frombuffer(artifact.read_range(obj.offset, info.nbytes), dtype=np.uint8)
        if not np.array_equal(raw, actual):
            i = int(np.argmax(raw != actual))
            raise ValueError(f"{name} byte {i} -> {target} payload byte {obj.offset + i}: "
                             f"expected {raw[i]}, got {actual[i]}")
        return {"source": name, "shape": info.shape, "type": info.type_name, "bytes": info.nbytes,
                "binding": target, "object": obj.id, "stored_shape": obj.shape,
                "format": obj.format, "elements": [begin, end], "expert_half": None,
                "sha256": sha256(raw.tobytes()).hexdigest()}

    # Dense and shared gates and ups share one packed object, gate rows then up rows. The two
    # routed banks instead form ONE binding, interleaved at expert boundaries.
    pair = target.endswith(("/mlp/gate", "/mlp/up", "/shared_gate", "/shared_up"))
    if pair or side is not None:
        shape = (prod(info.shape[:-1]) * 2, info.shape[-1])
        if obj.shape != shape or obj.bytes != info.nbytes * 2:
            raise ValueError(f"{name} -> {target}: expected packed shape {shape}, "
                             f"{info.nbytes * 2} bytes")
    start = begin
    count = info.elements * (2 if side is not None else 1)
    if end - begin != count:
        raise ValueError(f"{name} -> {target}: binding covers [{begin}, {end}), not {count} elements")

    digest = sha256()
    chunk = 8 << 20
    if side is not None:
        if info.shape != (128, 768, 2048):
            raise ValueError(f"{name}: unexpected expert bank shape {info.shape}")
        experts = 128
        stride = info.nbytes // experts
        if stride % row_bytes:
            raise ValueError(f"{name}: expert stride {stride} is not whole rows of {row_bytes}")
        rows = stride // row_bytes
        for expert in range(experts):
            row = 2 * expert + side
            for offset in range(0, stride, chunk):
                size_chunk = min(chunk, stride - offset)
                source_at = expert * stride + offset
                target_at = obj.offset + row * stride + offset
                raw = gguf.tensor_bytes(name, source_at, source_at + size_chunk)
                actual = np.frombuffer(artifact.read_range(target_at, size_chunk), dtype=np.uint8)
                if not np.array_equal(raw, actual):
                    i = int(np.argmax(raw != actual))
                    raise ValueError(
                        f"{name} byte {source_at + i} -> {target} payload byte {target_at + i}: "
                        f"expected {raw[i]}, got {actual[i]}"
                    )
                digest.update(raw)
    else:
        if begin % info.shape[-1]:
            raise ValueError(f"{name} -> {target}: binding does not start on a row")
        target_at = obj.offset + begin // info.shape[-1] * row_bytes
        for offset in range(0, info.nbytes, chunk):
            size_chunk = min(chunk, info.nbytes - offset)
            raw = gguf.tensor_bytes(name, offset, offset + size_chunk)
            actual = np.frombuffer(artifact.read_range(target_at + offset, size_chunk),
                                   dtype=np.uint8)
            if not np.array_equal(raw, actual):
                i = int(np.argmax(raw != actual))
                raise ValueError(
                    f"{name} byte {offset + i} -> {target} payload byte {target_at + offset + i}: "
                    f"expected {raw[i]}, got {actual[i]}"
                )
            digest.update(raw)
    return {
        "source": name, "shape": info.shape, "type": info.type_name, "bytes": info.nbytes,
        "binding": target, "object": obj.id, "stored_shape": obj.shape, "format": obj.format,
        "elements": [start, start + count], "expert_half": side, "sha256": digest.hexdigest(),
    }


def verify(gguf: GGUFFile, artifact: Artifact) -> dict:
    mapping = list(_bindings())
    names = {name for name, _, _ in mapping}
    targets = {target for _, target, _ in mapping}
    if names != gguf.tensors.keys() or len(names) != len(mapping):
        raise ValueError(f"unexpected GGUF inventory: {names ^ gguf.tensors.keys()}")
    if targets != artifact.directory.bindings.keys():
        raise ValueError(f"unexpected v3 bindings: {targets ^ artifact.directory.bindings.keys()}")
    entries = [_compare(gguf, artifact, *item) for item in mapping]
    tensors = {obj.id: obj.bytes for obj in artifact.objects if isinstance(obj, TensorObject)}
    covered = Counter()
    for item in entries:
        covered[item["object"]] += item["bytes"]
    if covered != tensors:
        raise ValueError("the compared source ranges do not cover every stored weight exactly")
    return {
        "gguf": str(gguf.path.resolve()), "artifact": str(artifact.path.resolve()),
        "gguf_file_bytes": gguf.file_bytes, "artifact_file_bytes": artifact.file_bytes,
        "source_tensors": len(entries), "bindings": len(targets), "weight_objects": len(tensors),
        "matched_bytes": sum(tensors.values()),
        "formats": dict(Counter(entry["type"] for entry in entries)), "tensors": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.manifest.resolve() in (args.gguf.resolve(), args.artifact.resolve()):
        parser.error("the manifest must have its own output path")
    with GGUFFile(args.gguf) as source, Artifact(args.artifact) as artifact:
        report = verify(source, artifact)
    args.manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "tensors"}, indent=2))


if __name__ == "__main__":
    main()
