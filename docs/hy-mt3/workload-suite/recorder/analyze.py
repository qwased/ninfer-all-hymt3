#!/usr/bin/env python3
"""Offline workload shape, prefix sharing, concurrency, and NInfer tuning analyzer.

Adapted from ``hymt3/recorder/analyze.py``.  Reads workload JSONL written by
``proxy.py`` and system JSONL written by ``sys_sampler.py`` (NInfer's
``server_metrics`` plus legacy ``sglang`` rows).  The NInfer-specific sections
report ``llamacpp:*`` / ``ninfer:*`` series, including engine-side decode rate,
peak active requests and peak occupied KV pages.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    import orjson

    def _loads(raw: bytes) -> Any:
        return orjson.loads(raw)
except Exception:  # pragma: no cover - portable stdlib fallback
    def _loads(raw: bytes) -> Any:
        return json.loads(raw.decode("utf-8"))


SUITE_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(_loads(line))
            except Exception:
                continue
    return rows


def _stats(vals: list[float | int]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(float(v) for v in vals)
    n = len(s)
    return {
        "n": n,
        "min": round(s[0], 2),
        "p50": round(s[int(0.50 * (n - 1))], 2),
        "p90": round(s[int(0.90 * (n - 1))], 2),
        "p95": round(s[int(0.95 * (n - 1))], 2),
        "p99": round(s[int(0.99 * (n - 1))], 2),
        "max": round(s[-1], 2),
        "avg": round(sum(s) / n, 2),
    }


def _extract_prefix_key(rec: dict[str, Any]) -> tuple[str, str]:
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        sys_parts = [m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "system"]
        if sys_parts:
            txt = "\n".join(str(x) for x in sys_parts)
            return hashlib.sha1(txt.encode("utf-8")).hexdigest()[:10], txt[:100].replace("\n", "\\n")
        first = str((msgs[0] or {}).get("content", "")) if isinstance(msgs[0], dict) else ""
        # Heuristic: instruction before double newline often forms the translation prefix.
        head = first.split("\n\n", 1)[0]
        return hashlib.sha1(head.encode("utf-8")).hexdigest()[:10], head[:100].replace("\n", "\\n")
    prompt = str(rec.get("prompt") or "")
    head = prompt.split("\n\n", 1)[0]
    return hashlib.sha1(head.encode("utf-8")).hexdigest()[:10], head[:100].replace("\n", "\\n")


def _fill_missing_tokens(records: list[dict[str, Any]], model_dir: Path | None) -> None:
    need = any(not (r.get("usage") or {}).get("completion_tokens") and r.get("response_text") for r in records)
    if not need or model_dir is None or not model_dir.exists():
        return
    try:
        from transformers import AutoTokenizer
    except Exception:
        return
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    for r in records:
        usage = r.setdefault("usage") or {}
        if usage.get("prompt_tokens") and usage.get("completion_tokens"):
            continue
        if not usage.get("prompt_tokens"):
            if isinstance(r.get("messages"), list):
                ids = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True)
                if hasattr(ids, "get") or isinstance(ids, dict):
                    ids = ids["input_ids"]
                usage["prompt_tokens"] = len(ids)
            elif r.get("prompt"):
                usage["prompt_tokens"] = len(tok.encode(str(r["prompt"])))
        if not usage.get("completion_tokens") and r.get("response_text"):
            usage["completion_tokens"] = len(tok.encode(str(r["response_text"]), add_special_tokens=False))
            usage["tokens_estimated_offline"] = True
        r["usage"] = usage


def analyze_workload(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if not total:
        return {"total_requests": 0}

    ok_recs = [r for r in records if r.get("status") == 200 and not r.get("aborted")]
    streams = sum(1 for r in records if r.get("stream"))
    finish_counts = Counter(r.get("finish_reason") or "none" for r in ok_recs)
    peak_concs = [r.get("peak_inflight", 1) for r in records]
    conc_buckets = Counter(
        "bs=1" if c == 1 else ("bs=2..8" if c <= 8 else ("bs=9..11" if c <= 11 else "bs>11"))
        for c in peak_concs
    )

    prompt_toks, comp_toks, cached_toks = [], [], []
    ttfts, e2es, e2e_tps, dec_tps, itl_p95s, itl_maxs = [], [], [], [], [], []
    prefix_counter: Counter[tuple[str, str]] = Counter()
    think_hits = 0
    records_without_usage = 0

    for r in ok_recs:
        usage = r.get("usage") or {}
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if pt is None or ct is None:
            records_without_usage += 1
        if pt is not None:
            prompt_toks.append(pt)
        if ct is not None:
            comp_toks.append(ct)
        details = usage.get("prompt_tokens_details") or {}
        if "cached_tokens" in details:
            cached_toks.append(details["cached_tokens"])
        if r.get("stream") and r.get("ttft_ms") is not None:
            ttfts.append(r["ttft_ms"])
        if r.get("e2e_ms") is not None:
            e2es.append(r["e2e_ms"])
        if r.get("e2e_tok_s") is not None:
            e2e_tps.append(r["e2e_tok_s"])
        elif ct and r.get("e2e_ms"):
            e2e_tps.append(round(ct / (r["e2e_ms"] / 1000.0), 2))
        if r.get("decode_tok_s") is not None:
            dec_tps.append(r["decode_tok_s"])
        if r.get("itl_p95_ms") is not None:
            itl_p95s.append(r["itl_p95_ms"])
        if r.get("itl_max_ms") is not None:
            itl_maxs.append(r["itl_max_ms"])
        prefix_counter[_extract_prefix_key(r)] += 1
        if r.get("reasoning_text"):
            think_hits += 1

    cache_hit_ratio = None
    if cached_toks and prompt_toks and len(cached_toks) == len(prompt_toks):
        tot_p = sum(prompt_toks)
        cache_hit_ratio = round(sum(cached_toks) / tot_p, 4) if tot_p else 0.0

    return {
        "total_requests": total,
        "ok_requests": len(ok_recs),
        "stream_requests": streams,
        "records_without_usage": records_without_usage,
        "finish_reasons": dict(finish_counts),
        "reasoning_responses": think_hits,
        "peak_concurrency_stats": _stats(peak_concs),
        "concurrency_buckets": dict(conc_buckets),
        "prompt_tokens_stats": _stats(prompt_toks),
        "completion_tokens_stats": _stats(comp_toks),
        "prefill_gt_2048": sum(1 for p in prompt_toks if p > 2048),
        "cached_tokens_stats": _stats(cached_toks),
        "prompt_cache_hit_ratio": cache_hit_ratio,
        "ttft_stream_ms": _stats(ttfts),
        "e2e_ms": _stats(e2es),
        "e2e_tok_s": _stats(e2e_tps),
        "decode_stream_tok_s": _stats(dec_tps),
        "itl_p95_ms": _stats(itl_p95s),
        "itl_max_ms": _stats(itl_maxs),
        "top_prefixes": [{"hash": k[0], "count": v, "preview": k[1]} for k, v in prefix_counter.most_common(5)],
    }


def _values(rows: list[dict[str, Any]], key: str) -> list[float | int]:
    return [r[key] for r in rows if isinstance(r.get(key), (int, float))]


def _metric_series(rows: list[dict[str, Any]], names: tuple[str, ...]) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {name: [] for name in names}
    for row in rows:
        metrics = row.get("server_metrics") or row.get("sglang") or {}
        for name in names:
            value = metrics.get(name)
            if isinstance(value, (int, float)):
                series[name].append(float(value))
    return series


def _counter_delta(series: list[float]) -> float | None:
    if len(series) < 2:
        return None
    return series[-1] - series[0]


def analyze_system(sys_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not sys_rows:
        return {"samples": 0}
    out: dict[str, Any] = {"samples": len(sys_rows)}
    for label, keys in (
        ("vram_used_mib", ("vram_used_mib",)),
        ("gpu_util_pct", ("gpu_util_pct",)),
        ("mem_util_pct", ("mem_util_pct",)),
        ("power_w", ("power_w",)),
        ("temperature_c", ("temperature_c",)),
        ("sm_clock_mhz", ("sm_clock_mhz",)),
        ("mem_clock_mhz", ("mem_clock_mhz",)),
        ("pcie_rx_mbs", ("pcie_rx_mbs",)),
        ("pcie_tx_mbs", ("pcie_tx_mbs",)),
        ("ram_avail_mib", ("ram_avail_mib",)),
        ("ram_total_mib", ("ram_total_mib",)),
        ("commit_used_mib", ("commit_used_mib",)),
        ("commit_limit_mib", ("commit_limit_mib",)),
    ):
        vals = [r[keys[0]] for r in sys_rows if isinstance(r.get(keys[0]), (int, float))]
        if vals:
            out[label] = _stats(vals)

    swap_in = sum(r.get("pswpin_delta", 0) for r in sys_rows)
    swap_out = sum(r.get("pswpout_delta", 0) for r in sys_rows)
    if swap_in or swap_out:
        out["swap_pages_in"] = swap_in
        out["swap_pages_out"] = swap_out

    # NInfer metric families.  Names keep the Prometheus prefix because
    # llamacpp:* and ninfer:* both exist and must not collide.
    ninfer_gauges = (
        "ninfer:peak_active_requests",
        "ninfer:peak_occupied_kv_pages",
        "ninfer:peak_active_kv_tokens",
        "ninfer:active_kv_tokens",
        "ninfer:requests_admitted",
        "llamacpp:kv_cache_tokens",
        "llamacpp:requests_processing",
        "llamacpp:requests_deferred",
        "llamacpp:n_busy_slots_per_decode",
        "llamacpp:kv_cache_usage_ratio",
    )
    gauges = _metric_series(sys_rows, ninfer_gauges)
    for name, series in gauges.items():
        if series:
            out[name] = _stats(series)

    counter_names = (
        "ninfer:requests_total",
        "ninfer:requests_failed_total",
        "ninfer:requests_rejected_total",
        "ninfer:engine_recoveries_total",
        "ninfer:kv_lease_cut_requests_total",
        "ninfer:prefix_cache_hit_tokens_total",
        "ninfer:reused_prompt_tokens_total",
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_seconds_total",
        "llamacpp:tokens_predicted_total",
        "llamacpp:tokens_predicted_seconds_total",
        "llamacpp:n_decode_total",
    )
    counters = _metric_series(sys_rows, counter_names)
    deltas: dict[str, float] = {}
    for name, series in counters.items():
        delta = _counter_delta(series)
        if delta is not None:
            deltas[name] = round(delta, 6)
    if deltas:
        out["server_counter_deltas"] = deltas
    predictors = deltas.get("llamacpp:tokens_predicted_total")
    decode_s = deltas.get("llamacpp:tokens_predicted_seconds_total")
    if predictors is not None and decode_s and decode_s > 0:
        out["server_decode_tok_s"] = round(predictors / decode_s, 2)
    prefill = deltas.get("llamacpp:prompt_tokens_total")
    prefill_s = deltas.get("llamacpp:prompt_seconds_total")
    if prefill is not None and prefill_s and prefill_s > 0:
        out["server_prefill_tok_s"] = round(prefill / prefill_s, 2)

    # Legacy SGLang rows (kept for comparison with the original dataset).
    server_metrics = [r.get("server_metrics") or r.get("sglang") or {} for r in sys_rows]
    for label, key, out_key in (
        ("sglang_queue_reqs", "num_queue_reqs", "sglang_queue_reqs"),
        ("sglang_running_reqs", "num_running_reqs", "sglang_running_reqs"),
        ("kv_token_usage_ratio", "token_usage", "kv_token_usage_ratio"),
    ):
        vals = [m[key] for m in server_metrics if isinstance(m.get(key), (int, float))]
        if vals:
            out[out_key] = _stats(vals)
    return out


def build_recommendations(wl: dict[str, Any], sys_sum: dict[str, Any]) -> list[str]:
    tips: list[str] = []
    if not wl.get("total_requests"):
        return ["尚未记录到请求；请先通过代理或回放客户端发送真实负载。"]

    if wl.get("ok_requests", 0) < wl["total_requests"]:
        tips.append(
            f"成功记录 {wl.get('ok_requests', 0)}/{wl['total_requests']} 条请求；"
            "存在非 200 或中止请求，请先检查服务日志与代理记录。"
        )

    finish = wl.get("finish_reasons") or {}
    if finish.get("length", 0) > 0:
        tips.append(
            f"有 {finish['length']} 条请求以 length 结束。最新调优协议要求客户端显式传 "
            "max_tokens=1024；若客户端省略上限，翻译服务应设置 --default-max-tokens 1024。"
            "省略且未设默认值时 NInfer 按 (31,232 / 12) 推导输出预算，历史上会出现 6/24 条提前截断。"
        )
    if wl.get("reasoning_responses", 0) > 0:
        tips.append(
            "部分请求返回了 reasoning 文本；纯翻译服务应保持 --no-thinking，"
            "并确认客户端未覆盖 enable_thinking。"
        )
    if wl.get("records_without_usage", 0) > 0:
        tips.append(
            f"{wl['records_without_usage']} 条请求没有 usage 计数：代理可设 "
            "RECORDER_INJECT_USAGE=1 注入 stream_options.include_usage，"
            "或使用 bench_throughput.py 回放以取得逐请求 token 统计。"
        )

    max_conc = (wl.get("peak_concurrency_stats") or {}).get("max")
    if max_conc is not None and max_conc > 12:
        tips.append(
            f"峰值并发 {max_conc} 高于最新调优的 12 路运行点；31,232 token 池下可能排队并放大 "
            "TTFT，请确认客户端并发或 --max-concurrency 是否应固定为 12。"
        )

    def max_of(name: str) -> float | None:
        return (sys_sum.get(name) or {}).get("max")

    peak_active = max_of("ninfer:peak_active_requests")
    if peak_active is not None and peak_active > 12:
        tips.append(
            f"服务端峰值活跃请求 {peak_active} 超过 12；若目标为 12 路运行点，应检查 --max-concurrency "
            "和上游并发控制。"
        )
    occupied = max_of("ninfer:peak_occupied_kv_pages")
    deferred = max_of("llamacpp:requests_deferred")
    if occupied is not None and occupied >= 488 * 0.9:
        tips.append(
            f"峰值占用 KV 页 {occupied:.0f}/488（31,232 token 池，按 488 页计）接近池上限；"
            "可能出现准入排队或 TTFT 放大，请结合 --kv-capacity、并发和输出预算判断。"
        )
    if deferred is not None and deferred > 0:
        tips.append(
            f"观察到最大 {deferred:.0f} 条请求在准入队列等待（llamacpp:requests_deferred）；"
            "请对照活跃请求数、已占 KV 页和客户端并发排查。"
        )
    if sys_sum.get("swap_pages_in", 0) > 50 or sys_sum.get("swap_pages_out", 0) > 50:
        tips.append("观察到明显换页（Swap）活动；请检查主机内存占用与 pagefile/commit 余量。")
    pcie_p95 = (sys_sum.get("pcie_rx_mbs") or {}).get("p95", 0)
    if pcie_p95 and pcie_p95 > 500:
        tips.append(
            f"PCIe RX P95 为 {pcie_p95} MB/s；HYV3 最新调优使用设备常驻专家，通常不应出现高 PCIe 读取，"
            "请检查是否有其他 GPU/PCIe 负载或是否误用了 host/disk 专家模式。"
        )
    commit = max_of("commit_used_mib")
    limit = max_of("commit_limit_mib")
    if commit and limit and commit > 0.95 * limit:
        tips.append(
            f"系统提交内存已用 {commit:.0f}/{limit:.0f} MiB（>95%）；请检查主机内存与 pagefile 余量。"
        )

    if wl.get("prompt_cache_hit_ratio") is not None and wl["prompt_cache_hit_ratio"] < 0.25:
        # Prefix retention is intentionally off in the current HYV3 recipe, so this
        # is an observation, not a recommendation to enable SGLang RadixCache.
        tips.append(
            f"提示缓存命中率/前缀复用为 {wl['prompt_cache_hit_ratio']*100:.1f}%；"
            "最新 HYV3 调优配置关闭前缀留存，这是预期行为，不是性能缺陷。"
        )

    if not tips:
        tips.append(
            "未发现与 NInfer HYV3 最新调优运行点明显不符的信号。最新调优点为 12 路、20K、"
            "31,232 token 池、2,048 预填充分块、每轮 1 次解码、INT8 KV、设备常驻专家、"
            "关闭前缀留存；真实负载使用官方采样参数。"
        )
    return tips


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze recorded NInfer workload and system telemetry.")
    parser.add_argument("--log-dir", type=Path, default=SUITE_ROOT / "logs")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="optional Hugging Face model directory for offline token counting (needs transformers)")
    parser.add_argument("--date", type=str, default=None, help="YYYYMMDD filter (default: all files)")
    parser.add_argument("--out", type=Path, default=None, help="also write the JSON report to this path")
    args = parser.parse_args()

    pattern_wl = f"workload_{args.date}.jsonl" if args.date else "workload_*.jsonl"
    pattern_sys = f"sys_metrics_{args.date}.jsonl" if args.date else "sys_metrics_*.jsonl"
    wl_rows: list[dict[str, Any]] = []
    for p in sorted(args.log_dir.glob(pattern_wl)):
        wl_rows.extend(_load_jsonl(p))
    sys_rows: list[dict[str, Any]] = []
    for p in sorted(args.log_dir.glob(pattern_sys)):
        sys_rows.extend(_load_jsonl(p))

    _fill_missing_tokens(wl_rows, args.model_dir)
    wl_summary = analyze_workload(wl_rows)
    sys_summary = analyze_system(sys_rows)
    advice = build_recommendations(wl_summary, sys_summary)

    report = {
        "workload": wl_summary,
        "system": sys_summary,
        "recommendations": advice,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
