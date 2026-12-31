#!/usr/bin/env python3
"""Replay recorded real HY-MT3 translation requests against NInfer.

Adapted from the WSL ``hymt3/recorder/bench_throughput.py`` suite.  The client
speaks the OpenAI Chat Completions streaming protocol, records per-request
first/last visible token times, and snapshots NInfer's Prometheus counters so
the timed window can be checked independently of the client.

HY-MT3 official sampling defaults (llama.cpp spelling in parens):

    temperature      0.7      (--temp 0.7)
    top_p            1.0      (--top-p 1.0)
    top_k            unlimited (--top-k -1)
    min_p            0.0      (--min-p 0.0)
    repeat_penalty   1.0      (--repeat-penalty 1.0)

NInfer's sampler has no negative top_k and keeps at most its 64-candidate
window: ``--top-k 64`` (equivalently 0) is NInfer's widest candidate set and the
value HYV3 already registers for this model.  NInfer has no repeat-penalty
control; 1.0 is the neutral/no-op value, so it is validated here and not sent.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

try:  # orjson is present in ninfer-all/.venv-hyv3; stdlib is a portable fallback.
    import orjson

    def _loads(raw: bytes | str) -> Any:
        return orjson.loads(raw)
except Exception:  # pragma: no cover - exercised without orjson
    def _loads(raw: bytes | str) -> Any:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        return json.loads(raw)

try:
    import pynvml
except Exception:  # GPU stats become empty when NVML is unavailable.
    pynvml = None


SUITE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = SUITE_ROOT / "data" / "workload_20261210.jsonl"
OFFICIAL_TEMPERATURE = 0.7
OFFICIAL_TOP_P = 1.0
OFFICIAL_TOP_K = -1
OFFICIAL_MIN_P = 0.0
OFFICIAL_REPEAT_PENALTY = 1.0
MAX_TOP_K = 64


class RequestFailure(RuntimeError):
    """A request that did not produce a complete OpenAI SSE completion."""


def wait_health(base_url: str, timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server not healthy within {timeout_s}s at {base_url}")


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile on an already sorted list (old suite convention)."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


_METRIC_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)\s*$")
_TYPE_RE = re.compile(r"^#\s*TYPE\s+(\S+)\s+(\S+)\s*$")


def scrape_metrics(url: str) -> dict[str, Any]:
    """Read Prometheus text: values summed over labels, plus declared metric types."""
    out: dict[str, Any] = {"values": {}, "types": {}}
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            match = _TYPE_RE.match(line)
            if match:
                out["types"][match.group(1)] = match.group(2)
            continue
        match = _METRIC_RE.match(line)
        if not match:
            continue
        name, raw = match.groups()
        if name.endswith("_bucket"):  # skip histogram buckets, keep sums/counts
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        out["values"][name] = out["values"].get(name, 0.0) + value
    return out


def metrics_delta(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    """Counter deltas, ending gauges, and the engine's internal decode rate."""
    pre_vals = pre.get("values") or {}
    post_vals = post.get("values") or {}
    types = dict(pre.get("types") or {})
    types.update(post.get("types") or {})
    deltas: dict[str, float] = {}
    gauges: dict[str, float] = {}
    for name in sorted(set(pre_vals) | set(post_vals)):
        after = post_vals.get(name)
        if after is None:
            continue
        before = pre_vals.get(name)
        kind = types.get(name, "")
        if kind == "counter" or name.endswith("_total"):
            if before is None:
                continue
            delta = after - before
            if abs(delta) > 1e-12:
                deltas[name] = delta
        elif kind == "gauge":
            gauges[name] = after
        elif before is not None and abs(after - before) > 1e-12:
            deltas[name] = after - before

    out: dict[str, Any] = {
        "counters": {name: round(value, 6) for name, value in deltas.items()},
        "gauges": {name: round(value, 6) for name, value in gauges.items()},
    }
    tokens = deltas.get("llamacpp:tokens_predicted_total")
    decode_s = deltas.get("llamacpp:tokens_predicted_seconds_total")
    if tokens is not None and decode_s and decode_s > 0:
        out["decode_tok_s"] = round(tokens / decode_s, 2)
    prompt = deltas.get("llamacpp:prompt_tokens_total")
    prefill_s = deltas.get("llamacpp:prompt_seconds_total")
    if prompt is not None and prefill_s and prefill_s > 0:
        out["prefill_tok_s"] = round(prompt / prefill_s, 2)
    return out


def resolve_sampling(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate the official sampling flags to NInfer's request fields."""
    if not math.isclose(args.repeat_penalty, OFFICIAL_REPEAT_PENALTY, rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit(
            "NInfer has no repeat-penalty control; only the neutral value "
            f"--repeat-penalty {OFFICIAL_REPEAT_PENALTY} is accepted"
        )
    if args.temperature < -1.0:
        raise SystemExit("--temperature must be >= 0 (or -1 to omit the field)")
    if not (0.0 <= args.top_p <= 1.0):
        raise SystemExit("--top-p must be in [0, 1]")
    if args.top_k < -1 or args.top_k > MAX_TOP_K:
        raise SystemExit(f"--top-k must be -1 (official: no limit) or in [0, {MAX_TOP_K}]")
    if not (0.0 <= args.min_p <= 1.0):
        raise SystemExit("--min-p must be in [0, 1]")

    sampling: dict[str, Any] = {}
    temperature = None if args.temperature < 0 else args.temperature
    if temperature is not None:
        sampling["temperature"] = temperature
    sampling["top_p"] = args.top_p
    requested_top_k = args.top_k
    top_k_sent = MAX_TOP_K if requested_top_k in (-1, 0) else requested_top_k
    sampling["top_k"] = top_k_sent
    sampling["min_p"] = args.min_p
    info = {
        "temperature": temperature,
        "top_p": args.top_p,
        "top_k_requested": requested_top_k,
        "top_k_sent": top_k_sent,
        "min_p": args.min_p,
        "repeat_penalty": args.repeat_penalty,
        "repeat_penalty_sent": False,
        "note": (
            "NInfer keeps at most 64 sampling candidates; top_k=-1 (official) "
            "maps to top_k=64. repeat_penalty=1.0 is neutral and not sent."
        ),
    }
    return sampling, info


def send_one(
    base_url: str,
    model: str,
    messages: list[dict],
    sampling: dict[str, Any],
    max_tokens: int | None = 1024,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload.update(sampling)
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_visible: float | None = None
    last_visible: float | None = None
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    done = False
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.strip()
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if not body:
                    continue
                if body == b"[DONE]":
                    done = True
                    continue
                obj = _loads(body)
                if not isinstance(obj, dict):
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content")
                    if text:
                        now = time.perf_counter()
                        if first_visible is None:
                            first_visible = now
                        last_visible = now
                        chunk_times.append(now - t0)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read()[:500].decode("utf-8", "replace")
        except Exception:
            pass
        raise RequestFailure(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    except Exception as exc:
        raise RequestFailure(f"{type(exc).__name__}: {exc}") from exc
    t1 = time.perf_counter()
    if status != 200:
        raise RequestFailure(f"HTTP {status}")
    if not done:
        raise RequestFailure("SSE stream ended without [DONE]")
    if finish_reason is None:
        raise RequestFailure("SSE stream had no finish_reason")
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    if not isinstance(completion_tokens, int) or not isinstance(prompt_tokens, int):
        raise RequestFailure("SSE stream had no usable usage counts")

    e2e_s = t1 - t0
    first_s = (first_visible - t0) if first_visible is not None else e2e_s
    last_s = (last_visible - t0) if last_visible is not None else e2e_s
    decode_window_s = (last_visible - first_visible) if first_visible is not None and last_visible is not None else 0.0
    decode_tok_s = (
        (completion_tokens - 1) / decode_window_s
        if completion_tokens > 1 and decode_window_s > 0
        else None
    )
    gaps_ms = sorted(
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))
    )
    return {
        "e2e_s": e2e_s,
        "ttft_s": first_s,
        "last_token_s": last_s,
        "decode_window_s": decode_window_s,
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
        "chunk_count": len(chunk_times),
        "chunk_gap_ms_p50": round(_percentile(gaps_ms, 0.50), 3) if gaps_ms else None,
        "chunk_gap_ms_p95": round(_percentile(gaps_ms, 0.95), 3) if gaps_ms else None,
        "chunk_gaps_ms": [round(gap, 3) for gap in gaps_ms],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
        "finish_reason": finish_reason,
        # Absolute monotonic timestamps are used for the batch's decode window
        # and removed from the public per-request dump.
        "_first_abs": first_visible if first_visible is not None else t1,
        "_last_abs": last_visible if last_visible is not None else t1,
    }


def _run_request(
    base_url: str,
    index: int,
    model: str,
    messages: list[dict],
    sampling: dict[str, Any],
    max_tokens: int | None,
    timeout_s: float,
) -> dict[str, Any]:
    try:
        row = send_one(base_url, model, messages, sampling, max_tokens, timeout_s)
        row["ok"] = True
        row["source_index"] = index
        return row
    except Exception as exc:  # keep the run going; failures are reported explicitly
        return {
            "ok": False,
            "source_index": index,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _public_request(row: dict[str, Any]) -> dict[str, Any]:
    public = {key: value for key, value in row.items() if not key.startswith("_")}
    for key in ("ttft_s", "e2e_s", "last_token_s", "decode_window_s"):
        if isinstance(public.get(key), (int, float)):
            public[key] = round(public[key], 3)
    return public


def _cache_flush(base_url: str, api_key: str) -> None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/flush_cache", data=b"", method="POST", headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 405):
            print(
                "warning: /flush_cache is not exposed by this server (NInfer has no such "
                "endpoint); prefix retention is off in the tuned HYV3 configuration, so "
                "continuing without a flush",
                file=sys.stderr,
            )
            return
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--model", default="hy-mt3-30b-a3b")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument(
        "--max-tokens", type=int, default=1024, help="<=0 omits max_tokens (server default applies)"
    )
    parser.add_argument("--temp", "--temperature", dest="temperature", type=float,
                        default=OFFICIAL_TEMPERATURE,
                        help="official 0.7; -1 omits the field (server default)")
    parser.add_argument("--top-p", dest="top_p", type=float, default=OFFICIAL_TOP_P)
    parser.add_argument("--top-k", dest="top_k", type=int, default=OFFICIAL_TOP_K,
                        help="official -1 means no limit; NInfer's widest set is 64 (mapped)")
    parser.add_argument("--min-p", dest="min_p", type=float, default=OFFICIAL_MIN_P)
    parser.add_argument("--repeat-penalty", dest="repeat_penalty", type=float,
                        default=OFFICIAL_REPEAT_PENALTY,
                        help="official 1.0 is neutral; NInfer does not support other values")
    parser.add_argument("--flush-cache", action="store_true",
                        help="POST /flush_cache when the server exposes it (not NInfer)")
    parser.add_argument("--only-stop", action="store_true",
                        help="filter source rows with finish_reason == 'stop'")
    parser.add_argument("--label", default="bench")
    parser.add_argument("--metrics-url", default="",
                        help="Prometheus /metrics URL; enables counter and gauge deltas")
    parser.add_argument("--dump-per-request", default="",
                        help="Write per-request records to this JSON path")
    parser.add_argument("--admin-api-key", default="",
                        help="Bearer key for admin endpoints such as /flush_cache")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=300.0, help="per-request HTTP timeout in seconds")
    parser.add_argument("--health-timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    # Clear proxy env inside urllib if set.
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    wait_health(args.base_url, timeout_s=args.health_timeout)

    sampling, sampling_info = resolve_sampling(args)
    rows = [_loads(line) for line in Path(args.source).read_bytes().splitlines() if line.strip()]
    samples = [
        r["messages"]
        for r in rows
        if r.get("status") == 200
        and not r.get("aborted")
        and r.get("messages")
        and (not args.only_stop or r.get("finish_reason") == "stop")
    ]
    if len(samples) < args.count:
        raise RuntimeError(f"Only found {len(samples)} valid samples in {args.source}")
    warmup_msg = samples[-1]
    samples = samples[: args.count]
    max_tok_arg = args.max_tokens if args.max_tokens > 0 else None

    # Warmup one full-prompt request so cold compilation/load does not enter the run.
    warmup = _run_request(
        args.base_url, -1, args.model, warmup_msg, sampling, 64, args.timeout
    )
    if not warmup["ok"]:
        raise RuntimeError(f"warmup request failed: {warmup.get('error')}")
    if args.flush_cache:
        _cache_flush(args.base_url, args.admin_api_key)

    stop_mon = threading.Event()
    gpu_stats: list[dict[str, Any]] = []

    def mon_loop() -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)
        except Exception:
            return
        try:
            while not stop_mon.is_set():
                try:
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    row: dict[str, Any] = {
                        "vram_mib": mem.used // (1024 * 1024),
                        "gpu_pct": util.gpu,
                        "mem_pct": util.memory,
                    }
                    try:
                        row["power_w"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    except Exception:
                        row["power_w"] = 0.0
                    try:
                        row["pcie_rx_mbs"] = (
                            pynvml.nvmlDeviceGetPcieThroughput(
                                handle, pynvml.NVML_PCIE_UTIL_RX_BYTES
                            )
                            / 1024.0
                        )
                    except Exception:
                        row["pcie_rx_mbs"] = 0.0
                    gpu_stats.append(row)
                except Exception:
                    pass
                stop_mon.wait(1.0)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    monitor = threading.Thread(target=mon_loop, daemon=True)
    monitor.start()

    metrics_pre = scrape_metrics(args.metrics_url) if args.metrics_url else {}
    t_wall0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                _run_request,
                args.base_url,
                index,
                args.model,
                messages,
                sampling,
                max_tok_arg,
                args.timeout,
            )
            for index, messages in enumerate(samples)
        ]
        for future in as_completed(futures):
            results.append(future.result())
    wall_s = time.perf_counter() - t_wall0
    metrics_post = scrape_metrics(args.metrics_url) if args.metrics_url else {}
    stop_mon.set()
    monitor.join(timeout=2)

    ok_results = [r for r in results if r.get("ok")]
    failures = [r for r in results if not r.get("ok")]
    finish_counts = dict(Counter(r.get("finish_reason") or "none" for r in ok_results))
    tot_p = sum(r["prompt_tokens"] for r in ok_results)
    tot_c = sum(r["completion_tokens"] for r in ok_results)
    tot_cached = sum(r["cached_tokens"] for r in ok_results)
    e2es = sorted(r["e2e_s"] for r in ok_results)
    ttfts = sorted(r["ttft_s"] for r in ok_results)
    ind_tps = [r["completion_tokens"] / r["e2e_s"] for r in ok_results if r["e2e_s"] > 0]
    ind_decode = [r["decode_tok_s"] for r in ok_results if r.get("decode_tok_s") is not None]
    chunk_gaps = sorted(gap for r in ok_results for gap in r.get("chunk_gaps_ms", []))

    decode_window_s = 0.0
    window_tokens = 0
    timed = [r for r in ok_results if "_first_abs" in r and "_last_abs" in r]
    if timed:
        window_start = min(r["_first_abs"] for r in timed)
        window_end = max(r["_last_abs"] for r in timed)
        decode_window_s = max(0.0, window_end - window_start)
        window_tokens = sum(r["completion_tokens"] for r in timed)
    decode_window_tok_s = window_tokens / decode_window_s if decode_window_s > 0 else 0.0

    def _mean(values: list[float], digits: int = 2) -> float:
        return round(statistics.mean(values), digits) if values else 0.0

    out: dict[str, Any] = {
        "label": args.label,
        "source": str(args.source),
        "model": args.model,
        "count": len(ok_results),
        "attempted": len(results),
        "failed": len(failures),
        "all_ok": not failures,
        "concurrency": args.concurrency,
        "max_tokens": max_tok_arg,
        "temperature": sampling_info["temperature"],
        "top_p": sampling_info["top_p"],
        "top_k": sampling_info["top_k_sent"],
        "min_p": sampling_info["min_p"],
        "repeat_penalty": sampling_info["repeat_penalty"],
        "sampling": sampling_info,
        "sampling_sent": sampling,
        "finish_reasons": finish_counts,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "cache_hit_pct": round(100.0 * tot_cached / tot_p, 2) if tot_p else 0.0,
        "agg_decode_tok_s": round(tot_c / wall_s, 2) if wall_s > 0 else 0.0,
        "agg_decode_excl_ttft_tok_s": round(
            tot_c / max(1e-9, wall_s - (ttfts[-1] if ttfts else 0.0)), 2
        ),
        "agg_total_tok_s": round((tot_p + tot_c) / wall_s, 2) if wall_s > 0 else 0.0,
        "decode_window_tok_s": round(decode_window_tok_s, 2),
        "decode_window_s": round(decode_window_s, 3),
        "decode_window_tokens": window_tokens,
        "per_req_decode_tok_s_avg": _mean(ind_decode),
        "per_req_decode_tok_s_median": round(statistics.median(ind_decode), 2) if ind_decode else 0.0,
        "per_req_e2e_tok_s_avg": _mean(ind_tps),
        "chunk_gap_ms_p50": round(_percentile(chunk_gaps, 0.50), 3) if chunk_gaps else 0.0,
        "chunk_gap_ms_p95": round(_percentile(chunk_gaps, 0.95), 3) if chunk_gaps else 0.0,
        "chunk_gap_samples": len(chunk_gaps),
        "e2e_s_avg": _mean(e2es),
        "ttft_s_avg": _mean(ttfts),
        "ttft_s_p50": round(_percentile(ttfts, 0.50), 2),
        "ttft_s_p95": round(_percentile(ttfts, 0.95), 2),
        "ttft_s_max": round(ttfts[-1], 2) if ttfts else 0.0,
        "e2e_s_p50": round(_percentile(e2es, 0.50), 2),
        "e2e_s_p95": round(_percentile(e2es, 0.95), 2),
        "vram_max_mib": max((g["vram_mib"] for g in gpu_stats), default=0),
        "power_w_avg": _mean([g["power_w"] for g in gpu_stats], 1),
        "power_w_max": round(max((g["power_w"] for g in gpu_stats), default=0.0), 1),
        "mem_util_avg_pct": _mean([g["mem_pct"] for g in gpu_stats], 1),
        "pcie_rx_mbs_avg": _mean([g["pcie_rx_mbs"] for g in gpu_stats], 1),
        "pcie_rx_mbs_max": round(max((g["pcie_rx_mbs"] for g in gpu_stats), default=0.0), 1),
        "warmup": _public_request(warmup),
    }
    if failures:
        out["errors"] = [
            {"source_index": r.get("source_index"), "error": r.get("error")} for r in failures
        ]
    if args.metrics_url:
        out["metrics_delta"] = metrics_delta(metrics_pre, metrics_post)
    if args.dump_per_request:
        Path(args.dump_per_request).write_text(
            json.dumps(
                [_public_request(r) for r in results],
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
