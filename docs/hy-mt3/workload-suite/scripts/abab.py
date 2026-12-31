#!/usr/bin/env python3
"""HY-MT3 A/B paired real-workload replay harness.

Each pair runs A and B back-to-back in alternating order (pair 1: A -> B,
pair 2: B -> A, ...).  Every run starts its own NInfer server through
``ninfer_suite`` and keeps ``bench.json``, ``per_request.json`` and the server
logs under its own ``aN`` / ``bN`` directory.

The report uses the exact NInfer counter names archived in ``bench.json``:

    metrics_delta.counters["llamacpp:prompt_seconds_total"]
    metrics_delta.counters["llamacpp:tokens_predicted_seconds_total"]

Those keys are mandatory.  A missing key is a hard error; this harness never
writes ``null`` for a counter it failed to read.

All deltas are B relative to A:
    delta_pct = (B / A - 1) * 100
so a negative wall/decode/prefill delta means B is faster.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import math
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ninfer_suite as suite  # noqa: E402  (needs SCRIPT_DIR on sys.path)


PREFILL_COUNTER = "llamacpp:prompt_seconds_total"
DECODE_COUNTER = "llamacpp:tokens_predicted_seconds_total"
COMPLETION_GAP_LIMIT_PCT = 1.0


class BenchFormatError(RuntimeError):
    """bench.json is missing a field required for a correct A/B report."""


def _log(message: str) -> None:
    print(message, flush=True)


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _pct_delta(a: float, b: float, what: str) -> float:
    if a == 0:
        raise BenchFormatError(f"{what} 的 A 值为 0，无法计算百分比差")
    return (b / a - 1.0) * 100.0


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": _round(statistics.median(values)),
        "mean": _round(statistics.mean(values)),
        "std": _round(statistics.stdev(values)) if len(values) >= 2 else None,
        "min": _round(min(values)),
        "max": _round(max(values)),
    }


def _require_dict(data: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise BenchFormatError(f"{path}: 缺少对象字段 {key!r}")
    return value


def _require_int(data: dict[str, Any], key: str, path: Path) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BenchFormatError(f"{path}: 缺少整数字段 {key!r}（实际 {value!r}）")
    return value


def _require_number(data: dict[str, Any], key: str, path: Path) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchFormatError(f"{path}: 缺少数值字段 {key!r}（实际 {value!r}）")
    number = float(value)
    if not math.isfinite(number):
        raise BenchFormatError(f"{path}: 字段 {key!r} 不是有限数值（实际 {value!r}）")
    return number


def _optional_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _require_counter(counters: dict[str, Any], key: str, path: Path) -> float:
    if key not in counters:
        actual = ", ".join(sorted(counters)) or "<空>"
        raise BenchFormatError(
            f"{path}: metrics_delta.counters 缺少必需键 {key!r}；实际键: {actual}"
        )
    value = counters[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchFormatError(f"{path}: counter {key!r} 不是数值（实际 {value!r}）")
    number = float(value)
    if not math.isfinite(number):
        raise BenchFormatError(f"{path}: counter {key!r} 不是有限数值（实际 {value!r}）")
    return number


def _load_bench(path: Path) -> dict[str, Any]:
    """Parse one bench.json and validate every field used by the report."""
    if not path.is_file():
        raise BenchFormatError(f"bench.json 不存在: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise BenchFormatError(f"无法解析 {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BenchFormatError(f"{path}: 顶层不是 JSON 对象")

    wall_s = _require_number(data, "wall_s", path)
    total_prompt = _require_int(data, "total_prompt_tokens", path)
    total_completion = _require_int(data, "total_completion_tokens", path)
    failed = _require_int(data, "failed", path)
    attempted = _require_int(data, "attempted", path)
    count = _require_int(data, "count", path)
    agg_decode = _require_number(data, "agg_decode_tok_s", path)

    finish_raw = data.get("finish_reasons")
    if not isinstance(finish_raw, dict):
        raise BenchFormatError(f"{path}: 缺少 finish_reasons 对象")
    finish_reasons: dict[str, int] = {}
    for reason, amount in finish_raw.items():
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise BenchFormatError(
                f"{path}: finish_reasons[{reason!r}] 不是整数（实际 {amount!r}）"
            )
        finish_reasons[str(reason)] = amount

    metrics = _require_dict(data, "metrics_delta", path)
    counters = _require_dict(metrics, "counters", path)
    gauges = metrics.get("gauges")
    if not isinstance(gauges, dict):
        gauges = {}
    prefill_s = _require_counter(counters, PREFILL_COUNTER, path)
    decode_s = _require_counter(counters, DECODE_COUNTER, path)
    if prefill_s <= 0:
        raise BenchFormatError(f"{path}: {PREFILL_COUNTER} 必须 > 0（实际 {prefill_s}）")
    if decode_s <= 0:
        raise BenchFormatError(f"{path}: {DECODE_COUNTER} 必须 > 0（实际 {decode_s}）")
    if total_completion <= 0:
        raise BenchFormatError(f"{path}: total_completion_tokens 必须 > 0（实际 {total_completion}）")

    return {
        "wall_s": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "finish_reasons": finish_reasons,
        "failed": failed,
        "attempted": attempted,
        "count": count,
        "agg_decode_tok_s": agg_decode,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "power_w_avg": _optional_number(data.get("power_w_avg")),
        "power_w_max": _optional_number(data.get("power_w_max")),
        "vram_max_mib": _optional_number(data.get("vram_max_mib")),
        "gpu_sm_clock_mhz": _optional_number(gauges.get("ninfer:gpu_sm_clock_mhz")),
        "gpu_memory_clock_mhz": _optional_number(gauges.get("ninfer:gpu_memory_clock_mhz")),
        "counters": {
            PREFILL_COUNTER: prefill_s,
            DECODE_COUNTER: decode_s,
        },
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _server_extra_args(args: argparse.Namespace, arm: str) -> list[str]:
    """Per-arm extra server flags, each occurrence split like a shell word list."""
    raw = args.server_arg_a if arm == "A" else args.server_arg_b
    extra: list[str] = []
    for item in raw:
        extra.extend(shlex.split(item, posix=True))
    return extra


def _suite_namespace(server: Path, args: argparse.Namespace, label: str) -> argparse.Namespace:
    """Arguments consumed by ninfer_suite._start_server / _run_bench."""
    return argparse.Namespace(
        server=str(server),
        model=str(args.model),
        config=str(args.config),
        host=args.host,
        startup_timeout=args.startup_timeout,
        cors=args.cors,
        count=args.count,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        label=label,
        allow_non_stop=False,
        top_k=args.top_k,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
    )


def _bench_command(
    base_url: str,
    source: Path,
    model_id: str,
    suite_args: argparse.Namespace,
    bench_sampling: dict[str, Any],
    run_dir: Path,
) -> list[str]:
    """The command ninfer_suite._run_bench executes (used by --dry-run)."""
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(suite.SUITE_ROOT / "recorder" / "bench_throughput.py"),
        "--base-url",
        base_url,
        "--source",
        str(source),
        "--model",
        model_id,
        "--count",
        str(suite_args.count),
        "--concurrency",
        str(suite_args.concurrency),
        "--max-tokens",
        str(suite_args.max_tokens),
        "--temperature",
        str(bench_sampling["temperature"]),
        "--top-p",
        str(bench_sampling["top_p"]),
        "--top-k",
        str(suite_args.top_k),
        "--min-p",
        str(bench_sampling["min_p"]),
        "--repeat-penalty",
        "1.0",
        "--metrics-url",
        f"{base_url}/metrics",
        "--label",
        suite_args.label,
        "--dump-per-request",
        str(run_dir / "per_request.json"),
    ]
    if not suite_args.allow_non_stop:
        command.append("--only-stop")
    return command


def _run_one(
    server: Path,
    arm: str,
    pair_index: int,
    step_index: int,
    run_name: str,
    run_root: Path,
    args: argparse.Namespace,
    source: Path,
    model_id: str,
    server_sampling: dict[str, Any],
    bench_sampling: dict[str, Any],
    sampling_info: dict[str, Any],
) -> dict[str, Any]:
    run_dir = run_root / run_name
    run_dir.mkdir(parents=False, exist_ok=False)
    suite_args = _suite_namespace(server, args, f"{args.label}-{run_name}")
    suite_args.server_args = _server_extra_args(args, arm)
    port = suite._free_port(suite._local_host(args.host))
    base_url = f"http://{suite._local_host(args.host)}:{port}"
    proc: subprocess.Popen | None = None
    command: list[str] | None = None
    started = time.monotonic()
    exit_code = 1

    _log(
        f"[abab] pair {pair_index}/{args.pairs} step {step_index} "
        f"{arm} -> {run_name} (port {port})"
    )
    try:
        proc, base_url, command, props = suite._start_server(
            suite_args, run_dir, port, model_id, server_sampling
        )
        suite._write_json(
            run_dir / "server_info.json",
            {
                "props": props,
                "server": str(server),
                "command": command,
                "server_args": _server_extra_args(args, arm),
                "source": str(source),
                "sampling": sampling_info,
            },
        )
        try:
            (run_dir / "before.metrics").write_bytes(suite._get(f"{base_url}/metrics"))
        except Exception:
            pass

        exit_code = suite._run_bench(
            suite_args,
            run_dir,
            base_url,
            model_id,
            bench_sampling,
            source,
            None,
        )
        bench = _load_bench(run_dir / "bench.json")
    finally:
        if proc is not None and proc.poll() is None and base_url:
            try:
                (run_dir / "after.metrics").write_bytes(
                    suite._get(f"{base_url}/metrics", timeout=2)
                )
            except Exception:
                pass
        suite._stop_proc(proc, graceful=True)

    harness_s = time.monotonic() - started
    record: dict[str, Any] = {
        "label": run_name,
        "arm": arm,
        "pair": pair_index,
        "step": step_index,
        "server": str(server),
        "run_dir": str(run_dir),
        "command": command,
        "server_args": _server_extra_args(args, arm),
        "bench_exit_code": exit_code,
        "wall_s": _round(bench["wall_s"], 3),
        "total_prompt_tokens": bench["total_prompt_tokens"],
        "total_completion_tokens": bench["total_completion_tokens"],
        "finish_reasons": bench["finish_reasons"],
        "failed": bench["failed"],
        "attempted": bench["attempted"],
        "count": bench["count"],
        "agg_decode_tok_s": bench["agg_decode_tok_s"],
        "prefill_s": _round(bench["prefill_s"], 6),
        "decode_s": _round(bench["decode_s"], 6),
        "power_w_avg": _round(bench["power_w_avg"], 2),
        "power_w_max": _round(bench["power_w_max"], 2),
        "vram_max_mib": bench["vram_max_mib"],
        "gpu_sm_clock_mhz": bench["gpu_sm_clock_mhz"],
        "gpu_memory_clock_mhz": bench["gpu_memory_clock_mhz"],
        "counters": {
            PREFILL_COUNTER: _round(bench["counters"][PREFILL_COUNTER], 6),
            DECODE_COUNTER: _round(bench["counters"][DECODE_COUNTER], 6),
        },
        "harness_s": _round(harness_s, 3),
    }
    suite._write_json(run_dir / "run.json", record)
    _log(
        f"[abab] {run_name}: wall={record['wall_s']} s, "
        f"completion={record['total_completion_tokens']}, "
        f"prefill={record['prefill_s']} s, decode={record['decode_s']} s, "
        f"failed={record['failed']}/{record['attempted']}"
    )
    return record


def _build_pair(pair_index: int, order: list[str], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    a = records["A"]
    b = records["B"]
    a_completion = int(a["total_completion_tokens"])
    b_completion = int(b["total_completion_tokens"])
    a_wall = float(a["wall_s"])
    b_wall = float(b["wall_s"])
    a_decode = float(a["decode_s"])
    b_decode = float(b["decode_s"])
    a_prefill = float(a["prefill_s"])
    b_prefill = float(b["prefill_s"])

    a_wall_ms_tok = 1000.0 * a_wall / a_completion
    b_wall_ms_tok = 1000.0 * b_wall / b_completion
    a_decode_ms_tok = 1000.0 * a_decode / a_completion
    b_decode_ms_tok = 1000.0 * b_decode / b_completion

    return {
        "pair": pair_index,
        "order": "A→B" if order == ["A", "B"] else "B→A",
        "a_run": a["label"],
        "b_run": b["label"],
        "a_wall_s": _round(a_wall, 3),
        "b_wall_s": _round(b_wall, 3),
        "wall_delta_s": _round(b_wall - a_wall, 3),
        "wall_delta_pct": _round(_pct_delta(a_wall, b_wall, "wall"), 4),
        "a_decode_s": _round(a_decode, 6),
        "b_decode_s": _round(b_decode, 6),
        "decode_delta_s": _round(b_decode - a_decode, 6),
        "decode_delta_pct": _round(_pct_delta(a_decode, b_decode, "decode"), 4),
        "a_prefill_s": _round(a_prefill, 6),
        "b_prefill_s": _round(b_prefill, 6),
        "prefill_delta_s": _round(b_prefill - a_prefill, 6),
        "prefill_delta_pct": _round(_pct_delta(a_prefill, b_prefill, "prefill"), 4),
        "a_wall_ms_per_token": _round(a_wall_ms_tok, 4),
        "b_wall_ms_per_token": _round(b_wall_ms_tok, 4),
        "wall_ms_per_token_delta_pct": _round(
            _pct_delta(a_wall_ms_tok, b_wall_ms_tok, "wall ms/token"), 4
        ),
        "a_decode_ms_per_token": _round(a_decode_ms_tok, 4),
        "b_decode_ms_per_token": _round(b_decode_ms_tok, 4),
        "decode_ms_per_token_delta_pct": _round(
            _pct_delta(a_decode_ms_tok, b_decode_ms_tok, "decode ms/token"), 4
        ),
        "a_completion_tokens": a_completion,
        "b_completion_tokens": b_completion,
        "completion_token_delta": b_completion - a_completion,
        "completion_token_delta_pct": _round(
            (b_completion / a_completion - 1.0) * 100.0, 4
        ),
    }


def _arm_summary(records: list[dict[str, Any]], arm: str, expected: int) -> dict[str, Any]:
    selected = [record for record in records if record["arm"] == arm]
    finish: Counter[str] = Counter()
    for record in selected:
        finish.update(record["finish_reasons"])
    attempted = sum(int(record["attempted"]) for record in selected)
    completed = sum(int(record["count"]) for record in selected)
    failed = sum(int(record["failed"]) for record in selected)
    stop = int(finish.get("stop", 0))
    return {
        "runs": len(selected),
        "attempted": attempted,
        "completed": completed,
        "failed": failed,
        "stop": stop,
        "other_finish": {
            reason: amount for reason, amount in sorted(finish.items()) if reason != "stop"
        },
        "finish_reasons": dict(sorted(finish.items())),
        "total_prompt_tokens": sum(int(record["total_prompt_tokens"]) for record in selected),
        "total_completion_tokens": sum(
            int(record["total_completion_tokens"]) for record in selected
        ),
        "all_requests_completed": failed == 0 and completed == expected and attempted == expected,
        "all_stop": stop == expected,
    }


def _build_summary(
    args: argparse.Namespace,
    run_dir: Path,
    source: Path,
    records: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    sampling_info: dict[str, Any],
    server_hashes: dict[str, str],
    started: dt.datetime,
    completed: bool,
) -> dict[str, Any]:
    expected = args.count * args.pairs
    arm_a = _arm_summary(records, "A", expected)
    arm_b = _arm_summary(records, "B", expected)
    stats = {
        "a_wall_s": _stats([float(pair["a_wall_s"]) for pair in pairs]),
        "b_wall_s": _stats([float(pair["b_wall_s"]) for pair in pairs]),
        "pair_wall_delta_pct": _stats([float(pair["wall_delta_pct"]) for pair in pairs]),
        "pair_decode_delta_pct": _stats([float(pair["decode_delta_pct"]) for pair in pairs]),
        "pair_prefill_delta_pct": _stats([float(pair["prefill_delta_pct"]) for pair in pairs]),
        "a_wall_ms_per_token": _stats(
            [float(pair["a_wall_ms_per_token"]) for pair in pairs]
        ),
        "b_wall_ms_per_token": _stats(
            [float(pair["b_wall_ms_per_token"]) for pair in pairs]
        ),
        "pair_wall_ms_per_token_delta_pct": _stats(
            [float(pair["wall_ms_per_token_delta_pct"]) for pair in pairs]
        ),
        "a_decode_ms_per_token": _stats(
            [float(pair["a_decode_ms_per_token"]) for pair in pairs]
        ),
        "b_decode_ms_per_token": _stats(
            [float(pair["b_decode_ms_per_token"]) for pair in pairs]
        ),
        "pair_decode_ms_per_token_delta_pct": _stats(
            [float(pair["decode_ms_per_token_delta_pct"]) for pair in pairs]
        ),
        "pair_completion_token_delta_pct": _stats(
            [float(pair["completion_token_delta_pct"]) for pair in pairs]
        ),
    }

    def _telemetry(arm: str) -> dict[str, Any]:
        selected = [record for record in records if record["arm"] == arm]

        def values(key: str) -> list[float]:
            return [float(record[key]) for record in selected if record.get(key) is not None]

        power = values("power_w_avg")
        vram = values("vram_max_mib")
        sm_clock = values("gpu_sm_clock_mhz")
        mem_clock = values("gpu_memory_clock_mhz")
        return {
            "power_w_avg": _round(statistics.mean(power), 2) if power else None,
            "vram_max_mib": max(vram) if vram else None,
            "gpu_sm_clock_mhz": sorted(set(sm_clock)) if sm_clock else [],
            "gpu_memory_clock_mhz": sorted(set(mem_clock)) if mem_clock else [],
        }

    telemetry = {"A": _telemetry("A"), "B": _telemetry("B")}

    a_completion = int(arm_a["total_completion_tokens"])
    b_completion = int(arm_b["total_completion_tokens"])
    if a_completion > 0:
        completion_gap_signed_pct = (b_completion - a_completion) / a_completion * 100.0
        completion_gap_pct = abs(completion_gap_signed_pct)
    else:
        completion_gap_signed_pct = None
        completion_gap_pct = None
    completion_gap_ok = (
        completion_gap_pct is not None and completion_gap_pct <= COMPLETION_GAP_LIMIT_PCT
    )
    prompt_tokens_match = (
        arm_a["total_prompt_tokens"] == arm_b["total_prompt_tokens"]
        and arm_a["total_prompt_tokens"] > 0
    )

    reasons: list[str] = []
    if not pairs:
        reasons.append("没有完整配对可统计")
    if not arm_a["all_requests_completed"]:
        reasons.append(
            f"A 臂未 100% 完成：{arm_a['completed']}/{expected} 成功，"
            f"failed={arm_a['failed']}"
        )
    if not arm_b["all_requests_completed"]:
        reasons.append(
            f"B 臂未 100% 完成：{arm_b['completed']}/{expected} 成功，"
            f"failed={arm_b['failed']}"
        )
    if not arm_a["all_stop"]:
        reasons.append(
            f"A 臂存在非 stop 结束：{arm_a['stop']}/{expected} stop，"
            f"其他 finish={arm_a['other_finish'] or '—'}"
        )
    if not arm_b["all_stop"]:
        reasons.append(
            f"B 臂存在非 stop 结束：{arm_b['stop']}/{expected} stop，"
            f"其他 finish={arm_b['other_finish'] or '—'}"
        )
    if completion_gap_pct is not None and not completion_gap_ok:
        reasons.append(
            "两臂 completion token 总量差异 "
            f"{completion_gap_pct}% > {COMPLETION_GAP_LIMIT_PCT}%，结论不可用"
        )
    if not prompt_tokens_match:
        reasons.append(
            "两臂 prompt token 总量不一致："
            f"A={arm_a['total_prompt_tokens']}，B={arm_b['total_prompt_tokens']}"
        )

    wall_sigma = stats["pair_wall_delta_pct"]["std"]
    decode_sigma = stats["pair_decode_delta_pct"]["std"]
    warnings: list[str] = []
    if server_hashes.get("A") and server_hashes.get("A") == server_hashes.get("B"):
        warnings.append("A/B 两臂的 server SHA-256 相同；这是同二进制对照（null experiment）")
    if not completed:
        warnings.append("本次 harness 未完整跑完全部配对，统计只覆盖已完成的配对")

    validity = {
        "both_arms_complete": bool(
            arm_a["all_requests_completed"] and arm_b["all_requests_completed"]
        ),
        "both_arms_stop": bool(arm_a["all_stop"] and arm_b["all_stop"]),
        "arm_a_complete": arm_a["all_requests_completed"],
        "arm_b_complete": arm_b["all_requests_completed"],
        "completion_token_gap": {
            "a_total": a_completion,
            "b_total": b_completion,
            "diff": b_completion - a_completion,
            "diff_pct": _round(completion_gap_signed_pct),
            "abs_pct": _round(completion_gap_pct),
            "limit_pct": COMPLETION_GAP_LIMIT_PCT,
            "within_limit": completion_gap_ok,
        },
        "prompt_tokens_match": prompt_tokens_match,
        "detection_floor": {
            "wall_delta_pct": {
                "sigma": wall_sigma,
                "approx_2sigma": _round(2.0 * wall_sigma) if wall_sigma is not None else None,
            },
            "decode_delta_pct": {
                "sigma": decode_sigma,
                "approx_2sigma": _round(2.0 * decode_sigma) if decode_sigma is not None else None,
            },
        },
        "conclusion_usable": len(reasons) == 0,
        "reasons": reasons,
    }

    return {
        "harness": "abab.py",
        "label": args.label,
        "created": started.isoformat(timespec="seconds"),
        "completed": completed,
        "run_dir": str(run_dir),
        "source": str(source),
        "model": str(args.model),
        "config": str(args.config),
        "count": args.count,
        "concurrency": args.concurrency,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "pairs_requested": args.pairs,
        "n_pairs": len(pairs),
        "sampling": sampling_info,
        "servers": {
            "A": {"path": str(args.server_a), "sha256": server_hashes.get("A")},
            "B": {"path": str(args.server_b), "sha256": server_hashes.get("B")},
        },
        "arms": {"A": arm_a, "B": arm_b},
        "pairs": pairs,
        "records": records,
        "stats": stats,
        "telemetry": telemetry,
        "validity": validity,
        "warnings": warnings,
        # Compatibility aliases used by the earlier archived summary.
        "a_wall_median_s": stats["a_wall_s"]["median"],
        "b_wall_median_s": stats["b_wall_s"]["median"],
        "pair_wall_delta_pct_median": stats["pair_wall_delta_pct"]["median"],
        "pair_decode_delta_pct_median": stats["pair_decode_delta_pct"]["median"],
    }


def _fmt(value: Any, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value}{suffix}"
    return f"{float(value):.{digits}f}{suffix}"


def _summary_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# HY-MT3 ABAB 配对报告：{summary['label']}")
    lines.append("")
    lines.append(f"- 创建时间：{summary['created']}")
    lines.append(f"- 运行目录：`{summary['run_dir']}`")
    lines.append(f"- 源：`{summary['source']}`")
    lines.append(f"- 每臂条数：{summary['count']} × {summary['n_pairs']} 对")
    lines.append(f"- 并发：{summary['concurrency']}")
    lines.append(f"- temperature：{summary['temperature']}")
    lines.append(f"- max_tokens：{summary['max_tokens']}")
    lines.append(f"- A：`{summary['servers']['A']['path']}`")
    lines.append(f"  - SHA-256：`{summary['servers']['A']['sha256']}`")
    lines.append(f"- B：`{summary['servers']['B']['path']}`")
    lines.append(f"  - SHA-256：`{summary['servers']['B']['sha256']}`")
    lines.append("")
    lines.append("## 遥测（各 run `bench.json` 汇总）")
    lines.append("")
    for arm in ("A", "B"):
        item = summary["telemetry"][arm]
        lines.append(
            f"- {arm}：power_w_avg={_fmt(item['power_w_avg'], 2)} W，"
            f"vram_max={_fmt(item['vram_max_mib'])} MiB，"
            f"sm_clock={item['gpu_sm_clock_mhz'] or '—'} MHz，"
            f"mem_clock={item['gpu_memory_clock_mhz'] or '—'} MHz"
        )
    lines.append("")
    lines.append("## 逐对结果")
    lines.append("")
    lines.append(
        "Δ 均为 B 相对 A：`(B/A-1)×100%`；负值表示 B 更快/更少。"
    )
    lines.append("")
    lines.append(
        "| 对 | 顺序 | A wall (s) | B wall (s) | Δwall (s) | Δwall % | "
        "A decode (s) | B decode (s) | Δdecode % | A prefill (s) | B prefill (s) | "
        "Δprefill % | A ms/tok wall | B ms/tok wall | A ms/tok dec | B ms/tok dec | "
        "Δcompletion (B-A) |"
    )
    lines.append(
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|"
    )
    for pair in summary["pairs"]:
        lines.append(
            f"| {pair['pair']} | {pair['order']} | "
            f"{_fmt(pair['a_wall_s'])} | {_fmt(pair['b_wall_s'])} | "
            f"{_fmt(pair['wall_delta_s'])} | {_fmt(pair['wall_delta_pct'], 3)} | "
            f"{_fmt(pair['a_decode_s'])} | {_fmt(pair['b_decode_s'])} | "
            f"{_fmt(pair['decode_delta_pct'], 3)} | "
            f"{_fmt(pair['a_prefill_s'])} | {_fmt(pair['b_prefill_s'])} | "
            f"{_fmt(pair['prefill_delta_pct'], 3)} | "
            f"{_fmt(pair['a_wall_ms_per_token'])} | {_fmt(pair['b_wall_ms_per_token'])} | "
            f"{_fmt(pair['a_decode_ms_per_token'])} | {_fmt(pair['b_decode_ms_per_token'])} | "
            f"{pair['completion_token_delta']:+d} |"
        )
    lines.append("")

    lines.append("## 配对统计")
    lines.append("")
    lines.append("| 指标 | median | mean | std | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    stat_rows = [
        ("配对 Δwall %", "pair_wall_delta_pct"),
        ("配对 Δdecode %", "pair_decode_delta_pct"),
        ("配对 Δprefill %", "pair_prefill_delta_pct"),
        ("A wall ms/token", "a_wall_ms_per_token"),
        ("B wall ms/token", "b_wall_ms_per_token"),
        ("配对 Δwall ms/token %", "pair_wall_ms_per_token_delta_pct"),
        ("A decode ms/token", "a_decode_ms_per_token"),
        ("B decode ms/token", "b_decode_ms_per_token"),
        ("配对 Δdecode ms/token %", "pair_decode_ms_per_token_delta_pct"),
        ("配对 Δcompletion %", "pair_completion_token_delta_pct"),
    ]
    for title, key in stat_rows:
        row = summary["stats"][key]
        lines.append(
            f"| {title} | {_fmt(row['median'], 3)} | {_fmt(row['mean'], 3)} | "
            f"{_fmt(row['std'], 3)} | {_fmt(row['min'], 3)} | {_fmt(row['max'], 3)} | "
            f"{row['n']} |"
        )
    lines.append("")

    lines.append("## 完成性与有效性")
    lines.append("")
    lines.append("| 臂 | 完成/预期 | failed | stop | 其他 finish | completion tokens |")
    lines.append("|---|---:|---:|---:|---|---:|")
    expected = summary["count"] * summary["pairs_requested"]
    for arm in ("A", "B"):
        data = summary["arms"][arm]
        other = ", ".join(f"{k}={v}" for k, v in data["other_finish"].items()) or "—"
        lines.append(
            f"| {arm} | {data['completed']}/{expected} | {data['failed']} | "
            f"{data['stop']} | {other} | {data['total_completion_tokens']} |"
        )
    lines.append("")
    validity = summary["validity"]
    gap = validity["completion_token_gap"]
    wall_floor = validity["detection_floor"]["wall_delta_pct"]
    decode_floor = validity["detection_floor"]["decode_delta_pct"]
    lines.append(f"- 两臂均 100% 完成：{'是' if validity['both_arms_complete'] else '否'}")
    lines.append(f"- 两臂均为 stop：{'是' if validity['both_arms_stop'] else '否'}")
    lines.append(
        f"- 两臂 completion token 总量：A={gap['a_total']}，B={gap['b_total']}，"
        f"差={gap['diff']:+d}（{_fmt(gap['diff_pct'], 3)}%），"
        f"阈值 {gap['limit_pct']}% → {'通过' if gap['within_limit'] else '不可用'}"
    )
    lines.append(
        f"- 配对 Δwall 的 σ={_fmt(wall_floor['sigma'], 3)}%，"
        f"约 2σ={_fmt(wall_floor['approx_2sigma'], 3)}%"
    )
    lines.append(
        f"- 配对 Δdecode 的 σ={_fmt(decode_floor['sigma'], 3)}%，"
        f"约 2σ={_fmt(decode_floor['approx_2sigma'], 3)}%"
    )
    lines.append(
        "- 结论可用："
        + ("是" if validity["conclusion_usable"] else "否")
    )
    if validity["reasons"]:
        lines.append("")
        lines.append("不可用原因：")
        for reason in validity["reasons"]:
            lines.append(f"- {reason}")
    if summary["warnings"]:
        lines.append("")
        lines.append("警告：")
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    lines.append("")
    lines.append(
        "> 检出下限说明：σ 为逐对差值的样本标准差，约 2σ 是近似的双侧检出下限；"
        "它不是均值标准误，也不构成置信区间的替代。"
    )
    lines.append("")
    return "\n".join(lines)


def _write_outputs(summary: dict[str, Any], run_dir: Path) -> None:
    suite._write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(
        _summary_markdown(summary), encoding="utf-8"
    )
    _log(f"[abab] 汇总: {run_dir / 'summary.json'}")
    _log(f"[abab] 报告: {run_dir / 'summary.md'}")


def _prepare_run_dir(path: Path) -> Path:
    if path.exists():
        if not path.is_dir():
            raise SystemExit(f"--run-dir 不是目录: {path}")
        if any(path.iterdir()):
            raise SystemExit(f"--run-dir 非空，拒绝覆盖: {path}")
    else:
        path.mkdir(parents=True)
    return path


def _run_order(pair_index: int) -> list[str]:
    return ["A", "B"] if pair_index % 2 == 1 else ["B", "A"]


def _dry_run(
    args: argparse.Namespace,
    run_dir: Path,
    source: Path,
    model_id: str,
    server_sampling: dict[str, Any],
    bench_sampling: dict[str, Any],
) -> None:
    _log(
        f"[dry-run] {args.pairs} 对 × 每臂 {args.count} 条，"
        f"concurrency={args.concurrency}, temperature={args.temperature}, "
        f"max_tokens={args.max_tokens}, run_dir={run_dir}"
    )
    _log("[dry-run] 不启动进程、不占用 GPU；以下为将执行的命令序列。")
    for pair_index in range(1, args.pairs + 1):
        order = _run_order(pair_index)
        _log(f"[dry-run] pair {pair_index}/{args.pairs}: {' -> '.join(order)}")
        for step_index, arm in enumerate(order, start=1):
            server = Path(args.server_a if arm == "A" else args.server_b).resolve()
            run_name = f"{arm.lower()}{pair_index}"
            run_dir_arm = run_dir / run_name
            port = suite._free_port(suite._local_host(args.host))
            server_command = suite._server_command(
                server,
                Path(args.model).resolve(),
                Path(args.config).resolve(),
                args.host,
                port,
                model_id,
                server_sampling,
                args.cors,
                _server_extra_args(args, arm),
            )
            base_url = f"http://{suite._local_host(args.host)}:{port}"
            suite_args = _suite_namespace(server, args, f"{args.label}-{run_name}")
            bench_command = _bench_command(
                base_url,
                source,
                model_id,
                suite_args,
                bench_sampling,
                run_dir_arm,
            )
            _log(f"[dry-run]   step {step_index}: {arm} -> {run_name} ({run_dir_arm})")
            _log("[dry-run]     server: " + subprocess.list2cmdline(server_command))
            _log("[dry-run]     bench:  " + subprocess.list2cmdline(bench_command))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HY-MT3 A/B 交错配对真实负载回放（每次独立启动服务）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--server-a", required=True, help="A 臂 ninfer-serve.exe 显式路径")
    parser.add_argument("--server-b", required=True, help="B 臂 ninfer-serve.exe 显式路径")
    parser.add_argument("--source", default=str(suite.DEFAULT_SOURCE), help="真实负载 JSONL")
    parser.add_argument("--count", type=int, default=24, help="每臂每次回放的请求数（默认沿用套件的 24）")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="A/B 性能配对默认 0（保持输出长度可比）；官方采样验证可显式给 0.7",
    )
    parser.add_argument("--pairs", type=int, default=5, help="交错配对数")
    parser.add_argument("--run-dir", default="", help="汇总与子目录所在目录（默认 runs/abab-<时间戳>）")
    parser.add_argument("--label", default="abab")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="每次请求输出上限；<=0 表示不发送该字段（沿用服务默认）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印命令序列，不启动进程")
    parser.add_argument("--model", default=str(suite.DEFAULT_MODEL), help="HYV3 .ninfer 产物")
    parser.add_argument("--config", default=str(suite.DEFAULT_CONFIG), help="套件配置文件")
    parser.add_argument("--model-id", default=suite.DEFAULT_MODEL_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    parser.add_argument(
        "--cors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="服务端 CORS（与 ninfer_suite 一致，默认开启）",
    )
    parser.add_argument("--top-p", dest="top_p", type=float, default=1.0)
    parser.add_argument("--top-k", dest="top_k", type=int, default=-1)
    parser.add_argument("--min-p", dest="min_p", type=float, default=0.0)
    parser.add_argument("--repeat-penalty", dest="repeat_penalty", type=float, default=1.0)
    parser.add_argument(
        "--server-arg-a",
        action="append",
        default=[],
        metavar="ARGS",
        help="A 臂额外服务端参数（可重复；每个值按 shell 规则拆分为多个参数）",
    )
    parser.add_argument(
        "--server-arg-b",
        action="append",
        default=[],
        metavar="ARGS",
        help="B 臂额外服务端参数（可重复；每个值按 shell 规则拆分为多个参数）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = _parser()
    args = parser.parse_args(argv)
    if args.pairs < 1:
        parser.error("--pairs 必须 >= 1")
    if args.count < 1:
        parser.error("--count 必须 >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency 必须 >= 1")

    server_sampling, bench_sampling, sampling_info = suite._sampling_from_args(args)
    started = dt.datetime.now()
    source = Path(args.source).resolve()
    model_id = args.model_id

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    elif args.dry_run:
        run_dir = (suite.SUITE_ROOT / "runs" / f"abab-{started:%Y%m%d-%H%M%S}-dryrun").resolve()
    else:
        run_dir = suite._new_run_dir(suite.SUITE_ROOT / "runs", "abab")

    if args.dry_run:
        _dry_run(
            args,
            run_dir,
            source,
            model_id,
            server_sampling,
            bench_sampling,
        )
        return 0

    server_a = Path(args.server_a).resolve()
    server_b = Path(args.server_b).resolve()
    model = Path(args.model).resolve()
    config = Path(args.config).resolve()
    for label, path in (
        ("server-a", server_a),
        ("server-b", server_b),
        ("model", model),
        ("config", config),
        ("source", source),
    ):
        if not path.exists():
            raise SystemExit(f"{label} 不存在: {path}")

    _prepare_run_dir(run_dir)
    args.server_a = str(server_a)
    args.server_b = str(server_b)
    args.model = str(model)
    args.config = str(config)
    _log(
        f"[abab] 运行目录: {run_dir}\n"
        f"[abab] A: {server_a}\n"
        f"[abab] B: {server_b}\n"
        f"[abab] 每臂 {args.count} 条 × {args.pairs} 对，并发 {args.concurrency}，"
        f"temperature={args.temperature}, max_tokens={args.max_tokens}"
    )

    server_hashes = {
        "A": _sha256_file(server_a),
        "B": _sha256_file(server_b),
    }
    _log(f"[abab] A SHA-256: {server_hashes['A']}")
    _log(f"[abab] B SHA-256: {server_hashes['B']}")
    if server_hashes["A"] == server_hashes["B"]:
        _log("[abab] 警告: A/B 两臂的 server SHA-256 相同，本次是同二进制对照")

    records: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    completed = False
    try:
        for pair_index in range(1, args.pairs + 1):
            order = _run_order(pair_index)
            pair_records: dict[str, dict[str, Any]] = {}
            for step_index, arm in enumerate(order, start=1):
                server = server_a if arm == "A" else server_b
                run_name = f"{arm.lower()}{pair_index}"
                pair_records[arm] = _run_one(
                    server,
                    arm,
                    pair_index,
                    step_index,
                    run_name,
                    run_dir,
                    args,
                    source,
                    model_id,
                    server_sampling,
                    bench_sampling,
                    sampling_info,
                )
                records.append(pair_records[arm])
            pair = _build_pair(pair_index, order, pair_records)
            pairs.append(pair)
            _log(
                f"[abab] pair {pair_index}: Δwall={pair['wall_delta_pct']:+.3f}%, "
                f"Δdecode={pair['decode_delta_pct']:+.3f}%, "
                f"Δprefill={pair['prefill_delta_pct']:+.3f}%, "
                f"Δcompletion={pair['completion_token_delta']:+d}"
            )
        completed = True
    except KeyboardInterrupt:
        _log("[abab] 收到中断，停止后续配对")
    except Exception as exc:
        _log(f"[abab] 运行失败: {type(exc).__name__}: {exc}")
    finally:
        summary = _build_summary(
            args,
            run_dir,
            source,
            records,
            pairs,
            sampling_info,
            server_hashes,
            started,
            completed,
        )
        _write_outputs(summary, run_dir)

    validity = summary["validity"]
    _log(
        f"[abab] n_pairs={summary['n_pairs']}, 完成={summary['completed']}, "
        f"结论可用={'是' if validity['conclusion_usable'] else '否'}"
    )
    for reason in validity["reasons"]:
        _log(f"[abab] 不可用: {reason}")
    return 0 if completed and validity["conclusion_usable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
