#!/usr/bin/env python3
"""Read-only KV page, queue-wait and timeline observer for NInfer (HYV3 / HY-MT3).

Two modes, both strictly read-only and out of process:

* Offline replay/analysis (``--run-dir``): stream the existing suite artifacts
  (``workload_*.jsonl``, ``service.err``/``service.log``, ``sys_metrics_*.jsonl``
  and optional ``observe_*.jsonl`` samples written by the live mode), reconstruct
  per-request page accounting, queue episodes and a coarse timeline, and write a
  JSON report (and optional Markdown summary).
* Live polling (``--live``): GET only ``/metrics`` (keeping Prometheus labels),
  ``/stats``, ``/v1/load``, ``/slots`` and optionally tail the service log.  Memory
  is bounded by ring/deque buffers and fixed-cap dictionaries; nothing is hooked
  into the engine, no scheduling/admission/lease behavior changes, and no CUDA or
  per-layer synchronization is performed.

The page model mirrors the HYV3 source without modifying it:
  page_tokens = 64 (kPagedKVPageSize)
  capacity = min(requested_max_tokens, max_context - prompt_tokens + 1)
  frontier = prompt_tokens + capacity - 1
  required_pages = ceil(frontier / page_tokens)
  Program::reserve() reserves the complete frontier at admission; occupied pages
  reported by the engine are allocated (materialized) + reserved (lease/unwritten).
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from datetime import datetime, timedelta
import json
import math
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

try:
    import orjson

    def _loads(raw: bytes | str) -> Any:
        return orjson.loads(raw)
except Exception:  # pragma: no cover - stdlib fallback
    def _loads(raw: bytes | str) -> Any:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        return json.loads(raw)


SUITE_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG: dict[str, Any] = {
    "page_tokens": 64,
    "kv_capacity_pages": 488,
    "kv_capacity_tokens": 31232,
    "max_context": 20480,
    "max_concurrency": 12,
    "default_max_tokens": 1024,
    "prefill_chunk": 2048,
    "decode_rounds_per_prefill": 1,
}

GENERATION_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses", "/generate"})

# Metrics kept from /metrics or sys_metrics_*.jsonl.  sys_sampler flattens
# Prometheus labels by summing; the live observer keeps the context_occupancy
# labels separately so device_main_kv_pages is not mixed with token counts.
SELECTED_METRICS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:n_decode_total",
    "llamacpp:prompt_tokens_seconds",
    "llamacpp:predicted_tokens_seconds",
    "llamacpp:kv_cache_usage_ratio",
    "llamacpp:kv_cache_tokens",
    "llamacpp:n_busy_slots_per_decode",
    "llamacpp:requests_processing",
    "llamacpp:requests_deferred",
    "ninfer:active_kv_tokens",
    "ninfer:peak_active_kv_tokens",
    "ninfer:peak_active_requests",
    "ninfer:peak_occupied_kv_pages",
    "ninfer:requests_total",
    "ninfer:requests_admitted",
    "ninfer:parked_requests",
    "ninfer:waiting_abandoned_seconds_total",
    "ninfer:waiting_cancelled_requests_total",
    "ninfer:waiting_expired_requests_total",
    "ninfer:kv_lease_cut_requests_total",
    "ninfer:kv_lease_parked_requests_total",
    "ninfer:kv_lease_reclaimed_extensions_total",
    "ninfer:paced_prefill_steps_total",
    "ninfer:paced_prefill_deferred_tokens_total",
    "ninfer:context_occupancy",
    "ninfer:device_main_kv_lease_pages",
    "ninfer:device_main_kv_occupied_pages",
)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_STOP = False


def _on_signal(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _capped_deque(maxlen: int) -> deque[Any]:
    return deque(maxlen=max(1, maxlen))


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace(" ", "T"))
    except ValueError:
        return None


def _iso(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    if ts.microsecond:
        return ts.isoformat(timespec="milliseconds")
    return ts.isoformat(timespec="seconds")


def _parse_int(value: str) -> int:
    return int(value.replace(",", "").strip())


def _parse_pretty_count(text: str) -> float | None:
    text = str(text).strip().replace(",", "")
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([kKmMgG]?)$", text)
    if not m:
        return None
    mult = {"": 1.0, "k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "g": 1e9, "G": 1e9}[m.group(2)]
    return float(m.group(1)) * mult


def _parse_rate(text: str) -> float | None:
    return _parse_pretty_count(text)


def _parse_duration(value: str, unit: str) -> float:
    scale = 1.0 if unit == "s" else 0.001
    return float(value) * scale


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if b > 0 else 0


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(float(v) for v in vals)
    return {
        "n": len(s),
        "min": round(s[0], 3),
        "p50": round(_percentile(s, 0.50), 3),
        "p90": round(_percentile(s, 0.90), 3),
        "p95": round(_percentile(s, 0.95), 3),
        "p99": round(_percentile(s, 0.99), 3),
        "max": round(s[-1], 3),
        "avg": round(sum(s) / len(s), 3),
    }


def _in_window(ts: datetime | None, since: datetime | None, until: datetime | None) -> bool:
    if ts is None:
        return True
    if since is not None and ts < since:
        return False
    if until is not None and ts > until:
        return False
    return True


def _iter_jsonl(path: Path) -> Any:
    with path.open("rb") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield _loads(raw)
            except Exception:
                continue


# ---------------------------------------------------------------------------
# Service log parser
# ---------------------------------------------------------------------------

_RE_LINE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+(INFO|WARN|ERROR|DEBUG)\s+(.*)$"
)
_RE_START = re.compile(
    r"req#(\d+) started \| ([^|]+) \| (\d+) messages? \| max output ([\d,]+)"
)
_RE_DONE = re.compile(
    r"req#(\d+) done \| ([^|]+) \| ([^|]+) \| prompt ([\d,]+) \| output ([\d,]+) \| "
    r"cache ([\d,]+) \(([^)]*)\) \| TTFT ([\d.]+)\s*(ms|s) \| total ([\d.]+)\s*(ms|s)(.*)$"
)
_RE_TRANSPORT_CANCEL = re.compile(r"req#(\d+) cancelled during transport")
_RE_TRANSPORT_FAIL = re.compile(r"req#(\d+) response failed during transport")
_RE_PREPARE_REJECT = re.compile(r"req#(\d+) (?:rejected|failed|cancelled) during prepare")
_RE_THROUGHPUT = re.compile(r"throughput \| ([\d.]+)s \| (.*)$")


class LogState:
    """Bounded parser state for service.err / service.log."""

    def __init__(self, max_requests: int = 20000, max_throughput: int = 5000) -> None:
        self.requests: dict[int, dict[str, Any]] = {}
        self.throughput: deque[dict[str, Any]] = _capped_deque(max_throughput)
        self.config_hints: dict[str, Any] = {}
        self.max_requests = max(8000, max_requests)
        self.dropped_requests = 0
        self.lines_seen = 0
        self.event_counts: Counter[str] = Counter()

    def _request(self, rid: int) -> dict[str, Any]:
        rec = self.requests.get(rid)
        if rec is not None:
            return rec
        if len(self.requests) >= self.max_requests:
            # Evict the oldest completed/oldest-start request; keep the record budget bounded.
            victim = min(
                self.requests.values(),
                key=lambda r: (r.get("finished_ts") is None, r.get("started_ts") or datetime.max),
            )
            self.requests.pop(victim["id"], None)
            self.dropped_requests += 1
        rec = {"id": rid}
        self.requests[rid] = rec
        return rec

    def parse_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if not line:
            return
        self.lines_seen += 1
        m = _RE_LINE.match(line)
        if not m:
            return
        ts = _parse_ts(m.group(1))
        msg = m.group(3)

        # Startup / config hints (HYV3 engine report and capacity line).
        if "pool" in msg and "pages" in msg:
            pm = re.search(r"HYV3: (\d+) lanes, context (\d+), prefill (\d+).*?"
                           r"pool ([\d,]+) tokens \((\d+) pages\)", msg)
            if pm:
                self.config_hints.update({
                    "max_concurrency": int(pm.group(1)),
                    "max_context": int(pm.group(2)),
                    "prefill_chunk": int(pm.group(3)),
                    "kv_capacity_tokens": _parse_int(pm.group(4)),
                    "kv_capacity_pages": int(pm.group(5)),
                })
        if "capacity | KV" in msg:
            cm = re.search(r"KV ([\d,]+) tokens.*pages (\d+)/", msg)
            if cm:
                self.config_hints.setdefault("kv_capacity_tokens", _parse_int(cm.group(1)))
                self.config_hints.setdefault("kv_capacity_pages", int(cm.group(2)))

        sm = _RE_START.search(msg)
        if sm:
            rid = int(sm.group(1))
            rec = self._request(rid)
            protocol_field = sm.group(2).strip()
            rec.update({
                "started_ts": ts,
                "protocol_field": protocol_field,
                "protocol": protocol_field.split()[0] if protocol_field else None,
                "stream": "stream" in protocol_field and "non-stream" not in protocol_field,
                "max_tokens": _parse_int(sm.group(4)),
            })
            self.event_counts["request_started"] += 1
            return

        dm = _RE_DONE.search(msg)
        if dm:
            rid = int(dm.group(1))
            rec = self._request(rid)
            tail = dm.group(12) or ""
            queue_m = re.search(r"\| queue ([\d.]+)\s*(ms|s)", tail)
            pre_m = re.search(r"\| prefill ([^|]+?) tok/s", tail)
            dec_m = re.search(r"\| decode ([^|]+?) tok/s", tail)
            rec.update({
                "finished_ts": ts,
                "finish_kind": dm.group(3).strip(),
                "prompt_tokens": _parse_int(dm.group(4)),
                "output_tokens": _parse_int(dm.group(5)),
                "cache_hit_tokens": _parse_int(dm.group(6)),
                "ttft_seconds": _parse_duration(dm.group(8), dm.group(9)),
                "total_seconds": _parse_duration(dm.group(10), dm.group(11)),
                "tail": tail.strip(),
            })
            if queue_m:
                rec["queue_wait_seconds_engine"] = _parse_duration(queue_m.group(1), queue_m.group(2))
            rec["prefill_rate"] = _parse_rate(pre_m.group(1).strip()) if pre_m else None
            rec["decode_rate"] = _parse_rate(dec_m.group(1).strip()) if dec_m else None
            self.event_counts["request_done"] += 1
            return

        tm = _RE_TRANSPORT_CANCEL.search(msg)
        if tm:
            rid = int(tm.group(1))
            rec = self._request(rid)
            rec.setdefault("transport_cancelled_ts", ts)
            self.event_counts["transport_cancelled"] += 1
            return
        tm = _RE_TRANSPORT_FAIL.search(msg)
        if tm:
            rid = int(tm.group(1))
            rec = self._request(rid)
            rec.setdefault("transport_failed_ts", ts)
            self.event_counts["transport_failed"] += 1
            return
        tm = _RE_PREPARE_REJECT.search(msg)
        if tm:
            rid = int(tm.group(1))
            rec = self._request(rid)
            rec.setdefault("prepare_failed_ts", ts)
            rec.setdefault("prepare_failed_line", msg)
            self.event_counts["prepare_failed"] += 1
            return

        thm = _RE_THROUGHPUT.search(msg)
        if thm:
            interval = float(thm.group(1))
            body = thm.group(2)
            item: dict[str, Any] = {
                "ts": ts,
                "ts_iso": _iso(ts),
                "interval_s": interval,
                "prefill_tokens": None,
                "prefill_tok_s": None,
                "decode_tokens": None,
                "decode_tok_s": None,
                "running": None,
                "prefilling": None,
                "decode_ready": None,
                "waiting": None,
                "materializing": None,
                "batch_avg": None,
                "host_pct": None,
            }
            pm = re.search(r"prefill ([\d.]+[kKmMgG]?) tok/s \(([\d,]+) tok\)", body)
            if pm:
                item["prefill_tok_s"] = _parse_rate(pm.group(1))
                item["prefill_tokens"] = _parse_pretty_count(pm.group(2))
            dm2 = re.search(r"decode ([\d.]+[kKmMgG]?) tok/s \(([\d,]+) tok\)", body)
            if dm2:
                item["decode_tok_s"] = _parse_rate(dm2.group(1))
                item["decode_tokens"] = _parse_pretty_count(dm2.group(2))
            rm = re.search(r"running (\d+)(?: \(([^)]*)\))?", body)
            if rm:
                item["running"] = int(rm.group(1))
                inner = rm.group(2) or ""
                pfm = re.search(r"prefill (\d+)", inner)
                drm = re.search(r"decode-ready (\d+)", inner)
                item["prefilling"] = int(pfm.group(1)) if pfm else 0
                item["decode_ready"] = int(drm.group(1)) if drm else 0
            wm = re.search(r"\| waiting (\d+)", body)
            if wm:
                item["waiting"] = int(wm.group(1))
            mm = re.search(r"\| materializing (\d+)", body)
            if mm:
                item["materializing"] = int(mm.group(1))
            bm = re.search(r"\| batch ([\d.]+)", body)
            if bm:
                item["batch_avg"] = float(bm.group(1))
            hm = re.search(r"\| host ([\d.]+)%", body)
            if hm:
                item["host_pct"] = float(hm.group(1))
            self.throughput.append(item)
            self.event_counts["throughput"] += 1


def parse_log_file(path: Path, state: LogState | None = None) -> LogState:
    state = state or LogState()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            state.parse_line(line)
    return state


# ---------------------------------------------------------------------------
# Workload / server_info / metric snapshots
# ---------------------------------------------------------------------------

def load_server_info(run_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    path = run_dir / "server_info.json"
    if not path.exists():
        return {}
    try:
        info = _loads(path.read_bytes())
    except Exception:
        return {}
    props = info.get("props") or {}
    gen = props.get("default_generation_settings") or {}
    if gen.get("n_ctx"):
        cfg["max_context"] = int(gen["n_ctx"])
    params = gen.get("params") or {}
    for key in ("max_tokens", "n_predict"):
        if isinstance(params.get(key), (int, float)) and params[key] > 0:
            cfg["default_max_tokens"] = int(params[key])
            break
    if props.get("total_slots"):
        cfg["max_concurrency"] = int(props["total_slots"])
    # /v1/models carries the resolved startup arguments and metadata.
    models = (info.get("models") or {}).get("data") or []
    if models:
        model = models[0] or {}
        if model.get("context_length"):
            cfg["max_context"] = int(model["context_length"])
        meta = model.get("meta") or {}
        if meta.get("n_ctx"):
            cfg["max_context"] = int(meta["n_ctx"])
        args = (model.get("status") or {}).get("args") or []
        for i, arg in enumerate(args):
            nxt = args[i + 1] if i + 1 < len(args) else None
            if arg == "--max-context" and nxt:
                cfg["max_context"] = int(nxt)
            elif arg == "--max-concurrency" and nxt:
                cfg["max_concurrency"] = int(nxt)
            elif arg == "--kv-capacity" and nxt:
                cfg["kv_capacity_tokens"] = int(nxt)
            elif arg == "--prefill-chunk" and nxt:
                cfg["prefill_chunk"] = int(nxt)
            elif arg == "--default-max-tokens" and nxt:
                cfg["default_max_tokens"] = int(nxt)
    return info


def load_workload_rows(run_dir: Path, since: datetime | None, until: datetime | None,
                       max_rows: int = 10000) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    dropped = 0
    total = 0
    for path in sorted(run_dir.glob("workload_*.jsonl")):
        for obj in _iter_jsonl(path):
            if not isinstance(obj, dict):
                continue
            total += 1
            raw_ts = obj.get("ts_iso")
            ts = _parse_ts(raw_ts)
            if not _in_window(ts, since, until):
                continue
            if obj.get("path") not in GENERATION_PATHS and obj.get("path") is not None:
                # Non-generation proxy probes (OPTIONS / GET) cannot map to service req#.
                continue
            sampling = obj.get("sampling") or {}
            usage = obj.get("usage") or {}
            if len(rows) >= max_rows:
                dropped += 1
                continue
            rows.append({
                "req_id": obj.get("req_id"),
                "ts": ts,
                "ts_iso": raw_ts,
                "path": obj.get("path"),
                "status": obj.get("status"),
                "aborted": bool(obj.get("aborted")),
                "stream": bool(obj.get("stream")),
                "inflight_at_arrival": obj.get("inflight_at_arrival"),
                "peak_inflight": obj.get("peak_inflight"),
                "arrival_gap_ms": obj.get("arrival_gap_ms"),
                "ttft_ms": obj.get("ttft_ms"),
                "e2e_ms": obj.get("e2e_ms"),
                "finish_reason": obj.get("finish_reason"),
                "sampling": sampling,
                "usage": {
                    k: usage.get(k)
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if usage.get(k) is not None
                } if isinstance(usage, dict) else {},
            })
    rows.sort(key=lambda r: (r["ts"] or datetime.min, r["ts_iso"] or ""))
    return {"rows": rows, "total_seen": total, "dropped": dropped}


_RE_METRIC_LABELS = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus_text(text: str) -> tuple[dict[str, float], dict[str, dict[tuple[tuple[str, str], ...], float]]]:
    """Return (flat sums, labeled values).  Unlike sys_sampler, labels are preserved."""
    flat: dict[str, float] = {}
    labeled: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, val_part = line.rpartition(" ")
        if not name_part:
            continue
        try:
            value = float(val_part)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if "{" in name_part:
            base, rest = name_part.split("{", 1)
            labels_text = rest.rsplit("}", 1)[0]
            labels = tuple(sorted(_RE_METRIC_LABELS.findall(labels_text)))
            key = labels_text
        else:
            base = name_part
            labels = ()
            key = ""
        if "_bucket" in base:
            continue
        if not base.startswith(("ninfer:", "llamacpp:", "sglang:")):
            continue
        # Flat sum mirrors sys_sampler; callers that need label semantics use labeled.
        flat[base] = flat.get(base, 0.0) + value
        labeled.setdefault(base, {})[labels] = value
    return flat, labeled


def _pool_value(labeled: dict[str, dict[tuple[tuple[str, str], ...], float]],
                family: str, key: str, value: str) -> float | None:
    entries = labeled.get(family) or {}
    for labels, val in entries.items():
        d = dict(labels)
        if d.get(key) == value:
            return val
    return None


def normalize_metric_sample(ts_iso: str, flat: dict[str, float],
                            labeled: dict[str, dict[tuple[tuple[str, str], ...], float]] | None,
                            cfg: dict[str, Any], source: str) -> dict[str, Any]:
    page_tokens = cfg["page_tokens"]
    selected = {k: flat[k] for k in SELECTED_METRICS if k in flat}
    # Keep the remaining GPU/system metrics out; they are already in sys_metrics rows.
    labeled_keep: dict[str, Any] = {}
    if labeled:
        for family in ("ninfer:context_occupancy",):
            if family in labeled:
                labeled_keep[family] = {
                    ",".join(f"{k}={v}" for k, v in labels): value
                    for labels, value in labeled[family].items()
                }
    occupied_pages = None
    lease_pages = None
    if labeled:
        occupied_pages = _pool_value(labeled, "ninfer:context_occupancy", "pool", "device_main_kv_pages")
        lease_pages = _pool_value(labeled, "ninfer:context_occupancy", "pool", "device_main_kv_lease_pages")
    if occupied_pages is None and "llamacpp:kv_cache_tokens" in flat:
        occupied_pages = flat["llamacpp:kv_cache_tokens"] / page_tokens
    if occupied_pages is None and "llamacpp:kv_cache_usage_ratio" in flat and cfg.get("kv_capacity_pages"):
        occupied_pages = flat["llamacpp:kv_cache_usage_ratio"] * cfg["kv_capacity_pages"]
    if lease_pages is None:
        lease_pages = flat.get("ninfer:device_main_kv_lease_pages")
    if occupied_pages is not None:
        occupied_pages = round(float(occupied_pages), 3)
    if lease_pages is not None:
        lease_pages = round(float(lease_pages), 3)
    return {
        "ts_iso": ts_iso,
        "ts": _parse_ts(ts_iso),
        "source": source,
        "occupied_pages": occupied_pages,
        "lease_pages": lease_pages,
        "allocated_pages": (round(occupied_pages - lease_pages, 3)
                            if occupied_pages is not None and lease_pages is not None else None),
        "active_kv_tokens": selected.get("ninfer:active_kv_tokens"),
        "peak_active_kv_tokens": selected.get("ninfer:peak_active_kv_tokens"),
        "peak_occupied_pages": selected.get("ninfer:peak_occupied_kv_pages"),
        "peak_active_requests": selected.get("ninfer:peak_active_requests"),
        "running": selected.get("llamacpp:requests_processing"),
        "waiting": selected.get("llamacpp:requests_deferred"),
        "prefilling": None,
        "decode_ready": None,
        "decode_avg_width_cum": selected.get("llamacpp:n_busy_slots_per_decode"),
        "metrics": selected,
        "context_occupancy_labels": labeled_keep.get("ninfer:context_occupancy"),
        "queue_entries": [],
        "prefill_units_cum": None,
    }


def load_sys_metrics(run_dir: Path, cfg: dict[str, Any], since: datetime | None,
                     until: datetime | None, max_samples: int = 30000) -> dict[str, Any]:
    samples: deque[dict[str, Any]] = _capped_deque(max_samples)
    total = 0
    dropped = 0
    for path in sorted(run_dir.glob("sys_metrics_*.jsonl")):
        for obj in _iter_jsonl(path):
            if not isinstance(obj, dict):
                continue
            ts_iso = obj.get("ts_iso")
            ts = _parse_ts(ts_iso)
            if not _in_window(ts, since, until):
                continue
            total += 1
            sm = obj.get("server_metrics")
            if not isinstance(sm, dict):
                continue
            if len(samples) >= max_samples:
                dropped += 1
            flat = {k: float(v) for k, v in sm.items() if isinstance(v, (int, float))}
            # Historical sys_metrics has flattened labels only.  If a newer sampler
            # preserved context_occupancy labels under a dedicated key, use them.
            labeled = None
            if isinstance(obj.get("server_metrics_labeled"), dict):
                labeled = {}
                for fam, values in obj["server_metrics_labeled"].items():
                    if isinstance(values, dict):
                        labeled[fam] = {
                            tuple(sorted(_RE_METRIC_LABELS.findall("{" + k + "}"))): float(v)
                            for k, v in values.items() if isinstance(v, (int, float))
                        }
            samples.append(normalize_metric_sample(ts_iso, flat, labeled, cfg, "sys_metrics"))
    return {"samples": list(samples), "total_seen": total, "dropped": dropped}


def normalize_observe_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Accept normalized live-observer JSONL samples or raw live samples."""
    if not isinstance(row, dict):
        return None
    ts_iso = row.get("ts_iso")
    if row.get("kind") == "observe_sample" or row.get("source") == "live_observer":
        # Already normalized (possibly with extra fields).
        out = dict(row)
        out["ts"] = _parse_ts(ts_iso)
        out.setdefault("source", "live_observer")
        return out
    if "server_metrics" in row and isinstance(row["server_metrics"], dict):
        # sys_metrics-style row with possible labeled preservation.
        flat = {k: float(v) for k, v in row["server_metrics"].items() if isinstance(v, (int, float))}
        labeled = None
        if isinstance(row.get("server_metrics_labeled"), dict):
            labeled = {}
            for fam, values in row["server_metrics_labeled"].items():
                if isinstance(values, dict):
                    labeled[fam] = {
                        tuple(sorted(_RE_METRIC_LABELS.findall("{" + k + "}"))): float(v)
                        for k, v in values.items() if isinstance(v, (int, float))
                    }
        return normalize_metric_sample(ts_iso, flat, labeled, cfg, "observe_file")
    return None


def load_observe_samples(paths: list[Path], cfg: dict[str, Any], since: datetime | None,
                         until: datetime | None, max_samples: int = 30000) -> dict[str, Any]:
    samples: deque[dict[str, Any]] = _capped_deque(max_samples)
    total = 0
    dropped = 0
    for path in paths:
        if not path.exists():
            continue
        for obj in _iter_jsonl(path):
            if not isinstance(obj, dict):
                continue
            ts = _parse_ts(obj.get("ts_iso"))
            if not _in_window(ts, since, until):
                continue
            total += 1
            sample = normalize_observe_row(obj, cfg)
            if sample is None:
                continue
            if len(samples) >= max_samples:
                dropped += 1
            samples.append(sample)
    return {"samples": list(samples), "total_seen": total, "dropped": dropped}


# ---------------------------------------------------------------------------
# Live HTTP polling (read-only)
# ---------------------------------------------------------------------------

def _http_text(url: str, timeout: float = 2.0) -> str | None:
    try:
        req = urllib.request.Request(url, method="GET", headers={"Accept": "*/*"})
        with _OPENER.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8", "replace")
    except Exception:
        return None


def _http_json(url: str, timeout: float = 2.0) -> Any:
    text = _http_text(url, timeout)
    if text is None:
        return None
    try:
        return _loads(text)
    except Exception:
        return None


class LiveLogTail:
    """Incrementally read a service log with a bounded parser state."""

    def __init__(self, path: Path, state: LogState) -> None:
        self.path = path
        self.state = state
        self.offset = 0
        self.partial = ""

    def poll(self) -> None:
        if not self.path.exists():
            return
        try:
            size = self.path.stat().st_size
            if size < self.offset:
                self.offset = 0
                self.partial = ""
            if size == self.offset:
                return
            with self.path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
                self.offset = fh.tell()
        except OSError:
            return
        text = self.partial + chunk
        lines = text.splitlines(keepends=False)
        if text and not text.endswith(("\n", "\r")):
            self.partial = lines.pop() if lines else ""
        else:
            self.partial = ""
        for line in lines:
            self.state.parse_line(line)


def make_live_sample(base_url: str, cfg: dict[str, Any], poll_slots: bool = True,
                     poll_load: bool = True) -> dict[str, Any]:
    now_iso = datetime.now().isoformat(timespec="milliseconds")
    metrics_text = _http_text(base_url + "/metrics")
    stats = _http_json(base_url + "/stats")
    load = _http_json(base_url + "/v1/load") if poll_load else None
    slots = _http_json(base_url + "/slots") if poll_slots else None
    flat: dict[str, float] = {}
    labeled: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
    if metrics_text:
        flat, labeled = parse_prometheus_text(metrics_text)
    sample = normalize_metric_sample(now_iso, flat, labeled, cfg, "live_observer")
    sample["source"] = "live_observer"
    sample["kind"] = "observe_sample"
    if isinstance(stats, dict):
        cap = stats.get("capacity") or {}
        for ck, key in (("kv_capacity_pages", "kv_capacity_pages"),
                        ("kv_capacity_tokens", "kv_capacity_tokens"),
                        ("kv_page_tokens", "page_tokens"),
                        ("max_context", "max_context"),
                        ("max_concurrency", "max_concurrency")):
            if isinstance(cap.get(ck), (int, float)) and cap[ck] > 0:
                cfg[key] = int(cap[ck])
        reqs = stats.get("requests") or {}
        sched = stats.get("scheduler") or {}
        occ = stats.get("occupancy") or {}
        cc = (stats.get("context_cache") or {}).get("occupancy") or {}
        if isinstance(occ.get("device_main_kv_pages"), (int, float)):
            sample["occupied_pages"] = float(occ["device_main_kv_pages"])
        lease = cc.get("device_main_kv_lease_pages", occ.get("device_main_kv_lease_pages"))
        if isinstance(lease, (int, float)):
            sample["lease_pages"] = float(lease)
            if sample.get("occupied_pages") is not None:
                sample["allocated_pages"] = float(sample["occupied_pages"] - lease)
        for field, key in (("running", "running"), ("waiting", "waiting"),
                           ("prefilling", "prefilling"), ("decode_ready", "decode_ready")):
            val = reqs.get(key, sched.get(key))
            if isinstance(val, (int, float)):
                sample[field] = float(val)
        q = stats.get("queue") or {}
        entries = q.get("entries") if isinstance(q, dict) else None
        if isinstance(entries, list):
            sample["queue_entries"] = [
                {
                    "request_id": e.get("request_id"),
                    "position": e.get("position"),
                    "wait_seconds": e.get("wait_seconds"),
                }
                for e in entries[:32] if isinstance(e, dict)
            ]
        host = stats.get("host_work") or {}
        units = host.get("units") if isinstance(host, dict) else None
        if isinstance(units, dict) and isinstance(units.get("prefill"), (int, float)):
            sample["prefill_units_cum"] = float(units["prefill"])
        db = stats.get("decode_batch") or {}
        if isinstance(db, dict):
            if isinstance(db.get("rounds"), (int, float)):
                sample["decode_rounds_cum"] = float(db["rounds"])
            if isinstance(db.get("row_rounds"), (int, float)):
                sample["decode_row_rounds_cum"] = float(db["row_rounds"])
        if isinstance(flat.get("ninfer:active_kv_tokens"), (int, float)):
            sample["active_kv_tokens"] = float(flat["ninfer:active_kv_tokens"])
    if isinstance(load, dict):
        samp_load = {
            "occupancy": load.get("occupancy"),
            "requests": load.get("requests"),
            "capacity": load.get("capacity"),
        }
        sample["load"] = samp_load
    if isinstance(slots, list):
        sample["slots_len"] = len(slots)
        sample["slots_nonempty"] = bool(slots)
    return sample


def run_live(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    cfg = dict(DEFAULT_CONFIG)
    if args.page_tokens:
        cfg["page_tokens"] = args.page_tokens
    # Initial capacity discovery from /stats and /props.
    stats = _http_json(base_url + "/stats") or {}
    cap = stats.get("capacity") if isinstance(stats, dict) else None
    if isinstance(cap, dict):
        for ck in ("kv_capacity_pages", "kv_capacity_tokens", "kv_page_tokens",
                   "max_context", "max_concurrency"):
            if isinstance(cap.get(ck), (int, float)) and cap[ck] > 0:
                key = "page_tokens" if ck == "kv_page_tokens" else ck
                cfg[key] = int(cap[ck])
    props = _http_json(base_url + "/props")
    if isinstance(props, dict):
        gen = (props.get("default_generation_settings") or {})
        if isinstance(gen, dict):
            if gen.get("n_ctx"):
                cfg["max_context"] = int(gen["n_ctx"])
            params = gen.get("params") or {}
            for key in ("max_tokens", "n_predict"):
                if isinstance(params.get(key), (int, float)) and params[key] > 0:
                    cfg["default_max_tokens"] = int(params[key])
                    break
    log_state = LogState(max_requests=args.max_requests, max_throughput=args.max_throughput)
    tail = LiveLogTail(Path(args.service_log), log_state) if args.service_log else None
    if tail is not None:
        tail.poll()
        for key, value in log_state.config_hints.items():
            if key not in cfg or not args.page_tokens:
                cfg[key] = value
    samples: deque[dict[str, Any]] = _capped_deque(args.max_samples)
    samples_out = Path(args.samples_out) if args.samples_out else None
    out_fh = None
    if samples_out is not None:
        samples_out.parent.mkdir(parents=True, exist_ok=True)
        out_fh = samples_out.open("a", encoding="utf-8")

    for signame in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

    started = time.monotonic()
    polls = 0
    try:
        while not _STOP:
            if tail is not None:
                tail.poll()
            sample = make_live_sample(base_url, cfg, poll_slots=not args.no_slots,
                                      poll_load=not args.no_load)
            samples.append(sample)
            if out_fh is not None:
                out_fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
                out_fh.flush()
            polls += 1
            if args.duration and (time.monotonic() - started) >= args.duration:
                break
            if args.polls and polls >= args.polls:
                break
            time.sleep(max(0.05, args.interval))
    finally:
        if out_fh is not None:
            out_fh.close()
    if args.service_log and Path(args.service_log).exists() and log_state.lines_seen == 0:
        parse_log_file(Path(args.service_log), log_state)
    workload = {"rows": [], "total_seen": 0, "dropped": 0}
    if args.workload:
        # Live mode usually has a workload file being written; read what exists at end.
        wl_rows: deque[dict[str, Any]] = _capped_deque(args.max_workload)
        total = 0
        for path in sorted(Path(p) for p in args.workload):
            if not path.exists():
                continue
            for obj in _iter_jsonl(path):
                if not isinstance(obj, dict):
                    continue
                total += 1
                wl_rows.append({
                    "req_id": obj.get("req_id"),
                    "ts": _parse_ts(obj.get("ts_iso")),
                    "ts_iso": obj.get("ts_iso"),
                    "path": obj.get("path"),
                    "status": obj.get("status"),
                    "aborted": bool(obj.get("aborted")),
                    "stream": bool(obj.get("stream")),
                    "ttft_ms": obj.get("ttft_ms"),
                    "e2e_ms": obj.get("e2e_ms"),
                    "sampling": obj.get("sampling") or {},
                    "usage": obj.get("usage") or {},
                })
        workload = {"rows": list(wl_rows), "total_seen": total, "dropped": 0}
    report = build_report(
        cfg=cfg,
        log_state=log_state,
        workload=workload,
        samples=list(samples),
        since=None,
        until=None,
        args=args,
        mode="live",
        source_meta={"polls": polls, "base_url": base_url},
    )
    write_report(report, args, out_dir=None)
    return 0


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def match_workload_rows(requests: dict[int, dict[str, Any]],
                        rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Best-effort one-to-one nearest-time match between service starts and proxy rows."""
    starts = [r for r in requests.values() if r.get("started_ts") is not None]
    starts.sort(key=lambda r: (r["started_ts"], r["id"]))
    rows_sorted = sorted([r for r in rows if r.get("ts") is not None], key=lambda r: r["ts"])
    times = [r["ts"] for r in rows_sorted]
    used: set[int] = set()
    matched = 0
    match_mode = "nearest_time_within_5s_one_to_one"
    # When the window has the same number of server starts and proxy rows, arrival
    # order and submit order agree in the historical runs (proved by the matching
    # uniform few-ms offset).  Pair by order; otherwise fall back to nearest time.
    order_pairs: list[tuple[dict[str, Any], int]] = []
    if len(starts) == len(rows_sorted) and starts:
        ok = True
        for rec, row in zip(starts, rows_sorted):
            gap = abs((row["ts"] - rec["started_ts"]).total_seconds())
            if gap > 5.0:
                ok = False
                break
        if ok:
            order_pairs = list(zip(starts, range(len(rows_sorted))))
            match_mode = "order_preserving_sorted_time"
    if order_pairs:
        pairs = order_pairs
    else:
        pairs = []
        temp_used: set[int] = set()
        for rec in starts:
            idx = bisect_left(times, rec["started_ts"])
            best_idx = None
            best_gap = None
            for j in range(max(0, idx - 6), min(len(rows_sorted), idx + 6)):
                if j in temp_used:
                    continue
                gap = abs((rows_sorted[j]["ts"] - rec["started_ts"]).total_seconds())
                if gap > 5.0:
                    continue
                if best_gap is None or gap < best_gap:
                    best_gap = gap
                    best_idx = j
            if best_idx is not None:
                temp_used.add(best_idx)
                pairs.append((rec, best_idx))
    for rec, best_idx in pairs:
        if best_idx in used:
            continue
        row = rows_sorted[best_idx]
        best_gap = abs((row["ts"] - rec["started_ts"]).total_seconds())
        used.add(best_idx)
        matched += 1
        rec["client"] = {
            "req_id": row.get("req_id"),
            "arrival_ts": _iso(row["ts"]),
            "arrival_ts_raw": row.get("ts_iso"),
            "match_distance_ms": round((best_gap or 0.0) * 1000.0, 3),
            "path": row.get("path"),
            "status": row.get("status"),
            "aborted": row.get("aborted"),
            "stream": row.get("stream"),
            "ttft_ms": row.get("ttft_ms"),
            "e2e_ms": row.get("e2e_ms"),
            "arrival_gap_ms": row.get("arrival_gap_ms"),
            "inflight_at_arrival": row.get("inflight_at_arrival"),
            "peak_inflight": row.get("peak_inflight"),
            "finish_reason": row.get("finish_reason"),
            "sampling": row.get("sampling"),
            "usage": row.get("usage"),
            "match_method": match_mode,
        }
        if row.get("usage", {}).get("completion_tokens") is not None:
            rec["usage"] = row["usage"]
    return {
        "service_started": len(starts),
        "workload_rows": len(rows_sorted),
        "matched": matched,
        "unmatched_workload_rows": len(rows_sorted) - matched,
        "match_method": match_mode,
        "note": "proxy rows carry no server req#; pairing identifies client timing, not an "
                "engine-attested request id",
    }


def _finalize_request(rec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    page_tokens = cfg["page_tokens"]
    max_context = cfg["max_context"]
    started_ts = rec.get("started_ts")
    finished_ts = rec.get("finished_ts")
    prompt = rec.get("prompt_tokens")
    max_tokens = rec.get("max_tokens")
    output = rec.get("output_tokens")
    cache_hit = rec.get("cache_hit_tokens")
    computed_prefill = None
    if prompt is not None and cache_hit is not None:
        computed_prefill = max(0, int(prompt) - int(cache_hit))
    elif prompt is not None:
        computed_prefill = int(prompt)

    capacity = None
    frontier = None
    required_pages = None
    capacity_clipped = None
    if prompt is not None and max_tokens is not None:
        capacity = min(int(max_tokens), max(0, int(max_context) - int(prompt) + 1))
        capacity_clipped = capacity < int(max_tokens)
        frontier = int(prompt) + int(capacity) - 1
        required_pages = _ceil_div(frontier, page_tokens) if frontier > 0 else None

    prefill_s = None
    decode_s = None
    if computed_prefill is not None and rec.get("prefill_rate"):
        rate = float(rec["prefill_rate"])
        if rate > 0:
            prefill_s = computed_prefill / rate
    if output is not None:
        dec_tokens = max(0, int(output) - 1)
        if dec_tokens == 0:
            decode_s = 0.0
        elif rec.get("decode_rate") and float(rec["decode_rate"]) > 0:
            decode_s = dec_tokens / float(rec["decode_rate"])

    first_token_est = None
    admitted_est = None
    queue_est = None
    queue_ttft_residual = None
    if finished_ts is not None:
        if decode_s is not None:
            first_token_est = finished_ts - timedelta(seconds=decode_s)
        if first_token_est is not None and prefill_s is not None:
            admitted_est = first_token_est - timedelta(seconds=prefill_s)
            if started_ts is not None:
                queue_est = max(0.0, (admitted_est - started_ts).total_seconds())
        if rec.get("ttft_seconds") is not None and prefill_s is not None:
            queue_ttft_residual = max(0.0, float(rec["ttft_seconds"]) - prefill_s)

    # Admitted inference: a done record with a prefill rate or positive output proves admission.
    if finished_ts is not None and prompt is not None:
        if rec.get("prefill_rate") or (output is not None and int(output) > 0) or (
                rec.get("ttft_seconds") is not None and rec["ttft_seconds"] > 0):
            admitted: bool | None = True
        else:
            admitted = None
    elif finished_ts is None:
        admitted = None
    else:
        admitted = False

    written_tokens = None
    written_pages = None
    if admitted is True and prompt is not None and output is not None:
        written_tokens = int(prompt) + max(0, int(output) - 1)
        written_pages = _ceil_div(written_tokens, page_tokens)

    reserved_pages = None
    peak_pages = None
    if admitted is True and required_pages is not None:
        # HYV3 Program::reserve(lane, frontier) reserves every frontier page at admission.
        reserved_pages = required_pages
        peak_pages = required_pages
    elif admitted is False:
        reserved_pages = 0
        peak_pages = 0

    prefill_chunks = None
    if computed_prefill is not None and computed_prefill > 0:
        chunk = int(cfg.get("prefill_chunk") or 2048)
        if computed_prefill <= chunk:
            prefill_chunks = [computed_prefill]
        else:
            prefill_chunks = [chunk] * (computed_prefill // chunk)
            if computed_prefill % chunk:
                prefill_chunks.append(computed_prefill % chunk)

    missing: list[str] = []
    if prompt is None:
        missing.append("prompt_tokens (no done log line)")
    if finished_ts is None:
        missing.append("finish outcome/prompt (transport-only cancellation or still running)")
    if rec.get("queue_wait_seconds_engine") is None:
        missing.append("per_request_queue_wait_seconds_engine (HYV3 does not populate "
                       "GenerationEngineTiming::queue_wait_seconds)")
    if admitted is True and reserved_pages is None:
        missing.append("reserved_pages")
    if rec.get("max_tokens") is None:
        missing.append("max_tokens")
    missing.extend([
        "per_request_engine_reserved_pages (derived from HYV3 frontier formula)",
        "per_request_engine_peak_kv_pages (derived full-frontier reservation)",
        "per_request_engine_written_kv_tokens (derived from prompt + output - 1)",
    ])
    if prefill_chunks is not None:
        missing.append("per_prefill_pass_width_tokens (per-request piece width derived; pass grouping "
                       "not logged)")

    result: dict[str, Any] = {
        "request_id": rec["id"],
        "protocol": rec.get("protocol"),
        "protocol_field": rec.get("protocol_field"),
        "stream": rec.get("stream"),
        "arrival_ts": (rec.get("client") or {}).get("arrival_ts"),
        "started_ts": _iso(started_ts),
        "finished_ts": _iso(finished_ts),
        "finish_kind": rec.get("finish_kind"),
        "prompt_tokens": prompt,
        "max_tokens": max_tokens,
        "cache_hit_tokens": cache_hit,
        "computed_prefill_tokens": computed_prefill,
        "effective_output_capacity": capacity,
        "capacity_clipped_by_context": capacity_clipped,
        "frontier_tokens": frontier,
        "page_tokens": page_tokens,
        "required_pages": required_pages,
        "reserved_pages": reserved_pages,
        "reserved_pages_source": ("derived_full_frontier_reservation_hyv3_program_reserve"
                                  if reserved_pages is not None else None),
        "written_kv_tokens": written_tokens,
        "written_pages": written_pages,
        "peak_pages": peak_pages,
        "peak_pages_source": ("derived_full_frontier_reservation" if peak_pages is not None else None),
        "output_tokens": output,
        "admitted_inferred": admitted,
        "ttft_seconds": rec.get("ttft_seconds"),
        "total_seconds": rec.get("total_seconds"),
        "prefill_seconds_est": prefill_s,
        "decode_seconds_est": decode_s,
        "admitted_ts_est": _iso(admitted_est),
        "first_token_ts_est": _iso(first_token_est),
        "queue_wait_seconds_est": queue_est,
        "queue_wait_seconds_ttft_minus_prefill": queue_ttft_residual,
        "queue_wait_seconds_engine": rec.get("queue_wait_seconds_engine"),
        "prefill_piece_widths_est": prefill_chunks,
        "prefill_pass_width_unobservable": True,
        "client": rec.get("client"),
        "usage": rec.get("usage"),
        "transport_cancelled_ts": _iso(rec.get("transport_cancelled_ts")),
        "missing_fields": sorted(set(missing)),
    }
    return result


def _windowed_requests(requests: dict[int, dict[str, Any]], since: datetime | None,
                       until: datetime | None) -> dict[int, dict[str, Any]]:
    if since is None and until is None:
        return requests
    out: dict[int, dict[str, Any]] = {}
    for rid, rec in requests.items():
        times = [rec.get("started_ts"), rec.get("finished_ts"),
                 rec.get("transport_cancelled_ts"), rec.get("prepare_failed_ts")]
        if any(_in_window(t, since, until) for t in times if t is not None):
            out[rid] = rec
    return out


def _alive_requests(req_list: list[dict[str, Any]], t: datetime) -> list[dict[str, Any]]:
    out = []
    for r in req_list:
        s = _parse_ts(r.get("started_ts"))
        if s is None or s > t:
            continue
        f = _parse_ts(r.get("finished_ts"))
        if f is not None:
            if f < t:
                continue
        else:
            c = _parse_ts(r.get("transport_cancelled_ts"))
            if c is not None and c < t:
                continue
            p = _parse_ts(r.get("prepare_failed_ts"))
            if p is not None and p < t:
                continue
        out.append(r)
    out.sort(key=lambda r: (_parse_ts(r.get("started_ts")) or datetime.max, r.get("request_id") or 0))
    return out


def _nearest_throughput(throughput: list[dict[str, Any]], t: datetime,
                        max_gap_s: float = 10.0) -> dict[str, Any] | None:
    if not throughput:
        return None
    best = None
    best_gap = None
    for item in throughput:
        ts = item.get("ts")
        if ts is None:
            continue
        gap = abs((ts - t).total_seconds())
        if gap <= max_gap_s and (best_gap is None or gap < best_gap):
            best, best_gap = item, gap
    return best


def derive_queue_and_samples(
    requests: list[dict[str, Any]],
    requests_by_id: dict[int, dict[str, Any]],
    raw_samples: list[dict[str, Any]],
    throughput: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    page_tokens = cfg["page_tokens"]
    pool_pages = cfg["kv_capacity_pages"]
    max_conc = cfg["max_concurrency"]
    samples: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for raw in sorted(raw_samples, key=lambda s: (_parse_ts(s.get("ts_iso")) or datetime.min)):
        sample = dict(raw)
        ts = _parse_ts(sample.get("ts_iso"))
        sample["ts"] = ts
        occupied = sample.get("occupied_pages")
        tokens = sample.get("active_kv_tokens")
        running = sample.get("running")
        written_low = written_high = None
        if tokens is not None:
            r_count = max(0, int(round(float(running or 0))))
            low = _ceil_div(int(round(float(tokens))), page_tokens) if tokens > 0 else 0
            high = int(math.floor((float(tokens) + (page_tokens - 1) * r_count) / page_tokens))
            if occupied is not None:
                high = min(high, int(round(float(occupied))))
            written_low, written_high = low, high
        sample["written_pages_lower"] = written_low
        sample["written_pages_upper"] = written_high
        if occupied is not None:
            sample["free_pages"] = round(pool_pages - float(occupied), 3)
        if sample.get("lease_pages") is not None:
            sample["lease_pages_lower"] = sample["lease_pages"]
            sample["lease_pages_upper"] = sample["lease_pages"]
        elif occupied is not None and written_low is not None and written_high is not None:
            sample["lease_pages_lower"] = max(0.0, float(occupied) - float(written_high))
            sample["lease_pages_upper"] = max(0.0, float(occupied) - float(written_low))

        # Per-interval deltas for timeline effective widths.
        if prev is not None:
            pm = prev.get("metrics") or {}
            cm = sample.get("metrics") or {}
            def delta(key: str) -> float | None:
                a, b = pm.get(key), cm.get(key)
                if a is None or b is None:
                    return None
                return float(b) - float(a)
            d_prefill_tok = delta("llamacpp:prompt_tokens_total")
            d_prefill_s = delta("llamacpp:prompt_seconds_total")
            d_decode_tok = delta("llamacpp:tokens_predicted_total")
            d_decode_s = delta("llamacpp:tokens_predicted_seconds_total")
            d_decode_rounds = delta("llamacpp:n_decode_total")
            sample["interval"] = {
                "dt_s": round((ts - prev["ts"]).total_seconds(), 3) if ts and prev.get("ts") else None,
                "prefill_tokens": d_prefill_tok,
                "prefill_seconds": d_prefill_s,
                "decode_tokens": d_decode_tok,
                "decode_seconds": d_decode_s,
                "decode_rounds": d_decode_rounds,
                "decode_width_avg": (round(d_decode_tok / d_decode_rounds, 3)
                                     if d_decode_tok is not None and d_decode_rounds and d_decode_rounds > 0 else None),
            }
            if sample.get("prefill_units_cum") is not None and prev.get("prefill_units_cum") is not None and d_prefill_tok is not None:
                d_units = sample["prefill_units_cum"] - prev["prefill_units_cum"]
                sample["interval"]["prefill_units"] = d_units
                sample["interval"]["prefill_width_avg"] = (round(d_prefill_tok / d_units, 3)
                                                           if d_units > 0 else None)
        prev = sample

        # Reconstruct active/pending requests at this sample.
        if ts is None:
            samples.append(sample)
            continue
        alive = _alive_requests(requests, ts)
        run_n = int(round(float(sample.get("running") or 0)))
        wait_n = int(round(float(sample.get("waiting") or 0)))
        occupied_int = int(round(float(occupied))) if occupied is not None else None
        candidates: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
        if alive:
            # Candidate 1: FIFO by started log timestamp (matches request id order in practice).
            candidates.append(("fifo_started", alive[:run_n], alive[run_n:]))
            # Candidate 2: by engine request id.
            by_id = sorted(alive, key=lambda r: r.get("request_id") or 0)
            candidates.append(("fifo_request_id", by_id[:run_n], by_id[run_n:]))
            # Candidate 3: using estimated admission timestamps.
            if all(r.get("admitted_ts_est") for r in alive):
                by_adm = sorted(alive, key=lambda r: (_parse_ts(r.get("admitted_ts_est")) or datetime.max,
                                                       r.get("request_id") or 0))
                active3 = [r for r in by_adm if (_parse_ts(r.get("admitted_ts_est")) or datetime.max) <= ts]
                pending3 = [r for r in by_adm if r not in active3]
                candidates.append(("admitted_est", active3, pending3))
        best = None
        best_score = None
        for method, active, pending in candidates:
            pages = [r.get("required_pages") for r in active]
            sum_pages = sum(pages) if pages and all(p is not None for p in pages) else None
            score = 0
            if len(active) == run_n:
                score += 2
            if len(pending) == wait_n:
                score += 1
            if sum_pages is not None and occupied_int is not None and sum_pages == occupied_int:
                score += 10
            if best_score is None or score > best_score:
                best_score = score
                best = (method, active, pending, sum_pages)
        if best is None:
            method, active, pending, sum_pages = None, [], [], None
            sample["active_reconstruction"] = {"confidence": "no_alive_requests"}
        else:
            method, active, pending, sum_pages = best
            exact = (sum_pages is not None and occupied_int is not None and sum_pages == occupied_int
                     and len(active) == run_n)
            confidence = ("exact_required_pages_match" if exact
                          else "admitted_time_estimate" if method == "admitted_est" else "approximate")
            sample["active_reconstruction"] = {
                "method": method,
                "confidence": confidence,
                "active_request_ids": [r.get("request_id") for r in active],
                "active_required_pages_sum": sum_pages,
                "occupied_pages": occupied_int,
                "exact_pages_match": exact,
                "pending_request_ids": [r.get("request_id") for r in pending],
            }

        if wait_n > 0:
            head = pending[0] if pending else None
            head_pages = head.get("required_pages") if head else None
            free = (pool_pages - float(occupied)) if occupied is not None else None
            nearest_thr = _nearest_throughput(throughput, ts, max_gap_s=10.0)
            reason = "unknown"
            detail = ""
            if run_n >= max_conc:
                reason = "slots"
                detail = f"all {max_conc} execution lanes occupied"
                if free is not None and head_pages is not None and free < head_pages:
                    detail += f"; pages also short ({free:.0f} free < head {head_pages})"
            elif head is None or head_pages is None:
                reason = "unknown"
                detail = "head waiting request or its prompt token count unavailable"
            elif free is not None and free < head_pages:
                reason = "missing_pages"
                detail = (f"head req#{head.get('request_id')} needs {head_pages} pages, "
                          f"only {free:.0f} free (occupied {occupied_int}/{pool_pages})")
            else:
                prefill_now = None
                decode_ready_now = None
                if sample.get("prefilling") is not None:
                    prefill_now = int(round(float(sample["prefilling"])))
                elif nearest_thr is not None and nearest_thr.get("prefilling") is not None:
                    prefill_now = nearest_thr.get("prefilling")
                if sample.get("decode_ready") is not None:
                    decode_ready_now = int(round(float(sample["decode_ready"])))
                elif nearest_thr is not None:
                    decode_ready_now = nearest_thr.get("decode_ready")
                if prefill_now and prefill_now > 0:
                    reason = "prefill"
                    detail = (f"lane and pages available; prefilling={prefill_now}"
                              + (f", decode-ready={decode_ready_now}" if decode_ready_now is not None else "")
                              + "; blocked at scheduler admission/prefill unit boundary")
                else:
                    reason = "other"
                    detail = ("lane and pages available; blocked at worker boundary / scheduler "
                              "admission gate or observation latency (no page/slot shortage)")
            sample["queue_observation"] = {
                "running": run_n,
                "waiting": wait_n,
                "occupied_pages": occupied_int,
                "free_pages": free,
                "head_request_id": head.get("request_id") if head else None,
                "head_required_pages": head_pages,
                "head_required_tokens": head.get("frontier_tokens") if head else None,
                "head_missing_pages": (max(0, head_pages - free)
                                       if head_pages is not None and free is not None else None),
                "head_queue_wait_seconds_est": head.get("queue_wait_seconds_est") if head else None,
                "nearest_throughput_ts": (nearest_thr or {}).get("ts_iso"),
                "nearest_throughput": {
                    k: (nearest_thr or {}).get(k)
                    for k in ("running", "prefilling", "decode_ready", "waiting", "batch_avg",
                              "prefill_tokens", "decode_tokens")
                } if nearest_thr else None,
                "reason": reason,
                "reason_coarse": reason,
                "detail": detail,
                "attested_by_engine": False,
            }
        samples.append(sample)

    # Merge queue observations into episodes by contiguous positive-wait samples.
    episodes: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    last_ts: datetime | None = None
    for sample in samples:
        q = sample.get("queue_observation")
        if not q:
            continue
        ts = sample.get("ts")
        gap = (ts - last_ts).total_seconds() if (ts is not None and last_ts is not None) else None
        if current is None or gap is None or gap > 3.0:
            current = {
                "episode": len(episodes) + 1,
                "first_sample_ts": sample.get("ts_iso"),
                "last_sample_ts": sample.get("ts_iso"),
                "observed_span_s": 0.0,
                "sample_count": 0,
                "reasons": {},
                "details": [],
                "head_request_ids": [],
                "waiting_min": q["waiting"], "waiting_max": q["waiting"],
                "running_min": q["running"], "running_max": q["running"],
                "occupied_pages_min": q["occupied_pages"], "occupied_pages_max": q["occupied_pages"],
                "free_pages_min": q["free_pages"], "free_pages_max": q["free_pages"],
                "head_missing_pages_max": 0,
                "head_queue_wait_seconds_est_max": None,
            }
            episodes.append(current)
        current["last_sample_ts"] = sample.get("ts_iso")
        current["sample_count"] += 1
        if ts is not None and _parse_ts(current["first_sample_ts"]) is not None:
            current["observed_span_s"] = round((ts - _parse_ts(current["first_sample_ts"])).total_seconds(), 3)
        current["reasons"][q["reason"]] = current["reasons"].get(q["reason"], 0) + 1
        if q["detail"] and q["detail"] not in current["details"]:
            current["details"].append(q["detail"])
        if q["head_request_id"] is not None and q["head_request_id"] not in current["head_request_ids"]:
            current["head_request_ids"].append(q["head_request_id"])
        current["waiting_min"] = min(current["waiting_min"], q["waiting"])
        current["waiting_max"] = max(current["waiting_max"], q["waiting"])
        current["running_min"] = min(current["running_min"], q["running"])
        current["running_max"] = max(current["running_max"], q["running"])
        if q["occupied_pages"] is not None:
            if current["occupied_pages_min"] is None:
                current["occupied_pages_min"] = q["occupied_pages"]
            current["occupied_pages_min"] = min(current["occupied_pages_min"], q["occupied_pages"])
            if current["occupied_pages_max"] is None:
                current["occupied_pages_max"] = q["occupied_pages"]
            current["occupied_pages_max"] = max(current["occupied_pages_max"], q["occupied_pages"])
        if q["free_pages"] is not None:
            if current["free_pages_min"] is None:
                current["free_pages_min"] = q["free_pages"]
            current["free_pages_min"] = min(current["free_pages_min"], q["free_pages"])
            if current["free_pages_max"] is None:
                current["free_pages_max"] = q["free_pages"]
            current["free_pages_max"] = max(current["free_pages_max"], q["free_pages"])
        if q["head_missing_pages"] is not None:
            current["head_missing_pages_max"] = max(current["head_missing_pages_max"], q["head_missing_pages"])
        if q["head_queue_wait_seconds_est"] is not None:
            cur = current["head_queue_wait_seconds_est_max"]
            current["head_queue_wait_seconds_est_max"] = (
                q["head_queue_wait_seconds_est"] if cur is None
                else max(cur, q["head_queue_wait_seconds_est"]))
        last_ts = ts
    return {"samples": samples, "episodes": episodes}


def _summarize_occupancy(samples: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    pool_pages = cfg["kv_capacity_pages"]
    page_tokens = cfg["page_tokens"]
    if not samples:
        return {"samples": 0}
    occupied_vals = [s["occupied_pages"] for s in samples if s.get("occupied_pages") is not None]
    peak_metric = [s.get("peak_occupied_pages") for s in samples
                   if s.get("peak_occupied_pages") is not None]
    token_vals = [s.get("active_kv_tokens") for s in samples if s.get("active_kv_tokens") is not None]
    peak_token_vals = [s.get("peak_active_kv_tokens") for s in samples
                       if s.get("peak_active_kv_tokens") is not None]
    lease_vals = [s["lease_pages"] for s in samples if s.get("lease_pages") is not None]
    out: dict[str, Any] = {
        "samples": len(samples),
        "pool_pages": pool_pages,
        "page_tokens": page_tokens,
        "occupied_pages_observed_max": max(occupied_vals) if occupied_vals else None,
        "occupied_pages_observed_min": min(occupied_vals) if occupied_vals else None,
        "peak_occupied_pages_metric_max": max(peak_metric) if peak_metric else None,
        "active_kv_tokens_max": max(token_vals) if token_vals else None,
        "peak_active_kv_tokens_metric_max": max(peak_token_vals) if peak_token_vals else None,
        "direct_lease_pages_available": bool(lease_vals),
        "direct_lease_pages_max": max(lease_vals) if lease_vals else None,
    }
    if occupied_vals:
        peak = max(occupied_vals)
        peak_samples = [s for s in samples if s.get("occupied_pages") == peak]
        ps = peak_samples[0]
        out["peak_occupied_pages_observed_max"] = peak
        out["peak_occupancy_ratio"] = round(peak / pool_pages, 5) if pool_pages else None
        out["peak_occupancy_sample"] = {
            "ts_iso": ps.get("ts_iso"),
            "occupied_pages": peak,
            "free_pages": round(pool_pages - peak, 3),
            "active_kv_tokens": ps.get("active_kv_tokens"),
            "running": ps.get("running"),
            "waiting": ps.get("waiting"),
            "written_pages_lower": ps.get("written_pages_lower"),
            "written_pages_upper": ps.get("written_pages_upper"),
            "lease_pages_lower": ps.get("lease_pages_lower"),
            "lease_pages_upper": ps.get("lease_pages_upper"),
            "lease_pages_direct": ps.get("lease_pages"),
            "active_reconstruction": ps.get("active_reconstruction"),
        }
        if ps.get("written_pages_lower") is not None and ps.get("written_pages_upper") is not None:
            out["peak_occupancy_written_share_bounds"] = [
                round(ps["written_pages_lower"] / peak, 5),
                round(ps["written_pages_upper"] / peak, 5),
            ]
            out["peak_occupancy_lease_share_bounds"] = [
                round(max(0, peak - ps["written_pages_upper"]) / peak, 5),
                round(max(0, peak - ps["written_pages_lower"]) / peak, 5),
            ]
    if token_vals:
        out["written_tokens_max"] = max(token_vals)
        out["written_pages_lower_at_token_max"] = _ceil_div(int(max(token_vals)), page_tokens)
        max_run = max(int(round(float(s.get("running") or 0))) for s in samples)
        out["written_pages_upper_at_token_max"] = min(
            pool_pages,
            int(math.floor((max(token_vals) + (page_tokens - 1) * max_run) / page_tokens)),
        )
    if peak_token_vals:
        max_run = max(int(round(float(s.get("running") or 0))) for s in samples)
        pt = max(peak_token_vals)
        out["written_pages_lower_at_peak_token_metric"] = _ceil_div(int(pt), page_tokens)
        out["written_pages_upper_at_peak_token_metric"] = min(
            pool_pages,
            int(math.floor((pt + (page_tokens - 1) * max_run) / page_tokens)),
        )
    # Reconstruction exactness stats over samples whose active requests all have prompt data.
    recon = [s for s in samples if (s.get("active_reconstruction") or {}).get("method")]
    known = [s for s in recon
             if s["active_reconstruction"].get("active_required_pages_sum") is not None]
    exact = [s for s in known if s["active_reconstruction"].get("exact_pages_match")]
    out["active_reconstruction_checked"] = len(known)
    out["active_reconstruction_exact_matches"] = len(exact)
    out["active_reconstruction_match_ratio"] = (round(len(exact) / len(known), 4) if known else None)
    out["active_reconstruction_unknown_metadata_samples"] = len(recon) - len(known)
    return out


def _summarize_queue(samples: list[dict[str, Any]], episodes: list[dict[str, Any]],
                     requests: list[dict[str, Any]]) -> dict[str, Any]:
    obs = [s["queue_observation"] for s in samples if s.get("queue_observation")]
    reason_counts = Counter(o["reason"] for o in obs)
    waiting_samples = sum(1 for s in samples if (s.get("waiting") or 0) > 0)
    live_queue_seen = sum(1 for s in samples if s.get("queue_entries"))
    waits = [r["queue_wait_seconds_est"] for r in requests if r.get("queue_wait_seconds_est") is not None]
    waits_over = [w for w in waits if w >= 0.01]
    waits_0p1 = [w for w in waits if w >= 0.1]
    ttft_res = [r["queue_wait_seconds_ttft_minus_prefill"] for r in requests
                if r.get("queue_wait_seconds_ttft_minus_prefill") is not None]
    ranked = sorted(
        [r for r in requests if r.get("queue_wait_seconds_est") is not None],
        key=lambda r: -r["queue_wait_seconds_est"])
    return {
        "samples_with_waiting_positive": waiting_samples,
        "samples_with_queue_entries_from_stats": live_queue_seen,
        "queue_observation_samples": len(obs),
        "reason_counts_at_samples": dict(reason_counts),
        "episodes": episodes,
        "estimated_per_request_queue_waits": {
            "n_all": len(waits),
            "n_ge_0p01s": len(waits_over),
            "stats_ge_0p01s": _stats(waits_over),
            "n_ge_0p1s": len(waits_0p1),
            "stats_ge_0p1s": _stats(waits_0p1),
            "max_request_ids": [r["request_id"] for r in ranked[:8]],
            "top_estimated_waits": [
                {
                    "request_id": r["request_id"],
                    "queue_wait_seconds_est": round(r["queue_wait_seconds_est"], 3),
                    "started_ts": r["started_ts"],
                    "admitted_ts_est": r["admitted_ts_est"],
                    "required_pages": r["required_pages"],
                    "prompt_tokens": r["prompt_tokens"],
                }
                for r in ranked[:10]
            ],
            "ttft_minus_prefill_residual_stats": _stats(ttft_res),
        },
    }


_REQUIRED_ENGINE_FIELDS = [
    {
        "field": "queue_head_block_reason",
        "what": "Why the FIFO head was not admitted: missing_pages | slots | prefill_or_scheduler_gate | "
                "context_transaction | parked | other, with per-request required_pages/free_pages.",
        "where": "include/ninfer/observability/snapshot.h:84-87 RuntimeStats::QueueEntry; "
                 "src/runtime/engine/hyv3_core.cpp:692-713 boundary() admission loop (program->reserve "
                 "failure at :701, scheduler gate at :694-697); "
                 "src/runtime/engine/engine_core.h:950-957 (other families)",
        "suggested": "QueueEntry::{block_reason, requested_frontier_tokens, required_pages, "
                     "free_kv_pages, missing_kv_pages, entered_at, state_since}; populate in "
                     "Hyv3Core::Impl::boundary() before break/retry and expose in /stats queue.entries",
    },
    {
        "field": "per_request_kv_page_accounting",
        "what": "prompt_tokens/max_tokens/frontier/required_pages/reserved_pages/materialized_pages/"
                "written_kv_tokens/peak_pages per request (not only pool totals).",
        "where": "src/runtime/engine/hyv3_core.cpp:930-947 prepare() computes frontier; :284-303 "
                 "Request::finish() has timings but no KV fields; :578-607 publish_locked() has only "
                 "pool occupancy; src/models/hyv3/program.cpp:450-459 memory() totals; :505-523 "
                 "reserve() full-frontier lease; src/models/hyv3/program.cpp:155-159 Sequence fields "
                 "already hold reservation/pages/position/limit; "
                 "include/ninfer/observability/snapshot.h:180-190 RuntimeStats::ActiveKv only aggregate",
        "suggested": "Program::sequence_memory(lane) -> {frontier_tokens, required_pages, "
                     "materialized_pages, reserved_pages, written_tokens}; RuntimeStats "
                     "active_kv.requests[] bounded array with request_id/state; GenerationResult/"
                     "GenerationEngineTiming fields required_kv_pages, reserved_kv_pages, "
                     "written_kv_tokens, peak_kv_pages; expose in /stats and request JSONL",
    },
    {
        "field": "per_request_queue_wait_and_timestamps",
        "what": "engine-attested queue enter/leave timestamps and queue wait duration for HYV3 "
                "(currently done log has no |queue and request JSONL engine_timing.queue_wait_seconds stays 0).",
        "where": "src/runtime/engine/hyv3_core.cpp:284-303 finish() never sets "
                 "GenerationEngineTiming::queue_wait_seconds; :1096-1106 runtime_stats() fills only "
                 "{request_id, wait_seconds}; src/serve/operational_log.cpp:294-296 prints queue only "
                 "when queue_wait_seconds>=0.01; src/serve/request_log.cpp:1016-1019 timings_seconds",
        "suggested": "In Request::finish() (HYV3): queue_wait_seconds = seconds(submitted, admitted), "
                     "queue_entered_ts/submitted, admitted_ts; fill GenerationEngineTiming and Request "
                     "done JSONL; add enqueued_at/admitted_at to QueueEntry",
    },
    {
        "field": "prefill_pass_and_chunk_width_timeline",
        "what": "Per-prefill-pass effective width, request composition, start/end, and active "
                "running/prefilling/decode-ready counts; decode per-round width distribution "
                "(currently only cumulative shared_prefill_passes and cumulative average).",
        "where": "src/runtime/engine/hyv3_core.cpp:746-795 step() builds pieces/count/room and "
                 "chunk-room but records only shared_prefill_passes/shared_prefill_requests; "
                 "src/serve/serve_metrics.cpp:249-252 exposes running/waiting only, not prefilling/"
                 "decode-ready or shared-prefill counters; src/serve/request_log.cpp:1065-1078 "
                 "throughput has cumulative avg; include/ninfer/observability/snapshot.h:71-79",
        "suggested": "Add bounded recent-pass ring or counters to RuntimeStats: "
                     "prefill_passes_total, prefill_pass_tokens_total, histogram "
                     "prefill_pass_width_tokens (bucketed), optional last-N pass records "
                     "{pass_seq, request_ids, width_tokens, started_ts, ended_ts, running, "
                     "prefilling, decode_ready}; emit prefilling/decode_ready gauges in /metrics; "
                     "decode width histogram or per-round width records",
    },
    {
        "field": "lease_vs_allocated_exposure",
        "what": "device_main_kv_occupied_pages / allocated_pages / lease_pages / available_pages "
                "in /metrics and /v1/load; historical sys_metrics did not record the lease field.",
        "where": "include/ninfer/observability/snapshot.h:186-190 fields exist; "
                 "src/runtime/engine/hyv3_core.cpp:579-596 sets occupied=allocated+reserved and "
                 "lease=reserved; src/serve/serve_metrics.cpp:229-252 exposes occupied via "
                 "kv_cache_usage_ratio/kv_cache_tokens and context_occupancy label "
                 "device_main_kv_pages (plus device_kv_tokens) but omits lease; "
                 "src/serve/load_report.cpp:68-72 omits lease/allocated/free; "
                 "src/serve/request_log.cpp:1228-1236 has lease only in throughput JSONL; "
                 "recorder/sys_sampler.py sums labels in _parse_server_metrics",
        "suggested": "serve_metrics.cpp render(): add ninfer:device_main_kv_allocated_pages, "
                     "ninfer:device_main_kv_lease_pages, ninfer:device_main_kv_available_pages "
                     "(or pools in context_occupancy); load_report.cpp occupancy add "
                     "device_main_kv_lease_pages/allocated_pages/available_pages",
    },
    {
        "field": "hyv3_slots_per_lane_view",
        "what": "/slots currently returns [] for HYV3 even though endpoint_slots=true; no per-lane "
                "request_id, state, prompt/output position, page counts or lease.",
        "where": "src/serve/http_server.cpp:873-907 handle_slots() uses Engine::slot_states(); "
                 "src/runtime/engine/engine.cpp:1791-1798 slot_states() calls with_own_core() "
                 "(engine.cpp:995-1016 excludes Hyv3Core) and legacy_generation_core(); "
                 "Hyv3Core (src/runtime/engine/hyv3_core.h:30-79) has no slot_states()",
        "suggested": "Add Hyv3Core per-lane snapshot (lane, request_id, state, prompt_tokens, "
                     "written_tokens, frontier_tokens, required_pages, materialized_pages, "
                     "lease_pages, admitted_at, prefill_chunks_done) and route it into /slots or a "
                     "separate /slots-compatible JSON shape; document HYV3 semantics",
    },
    {
        "field": "distinct_metric_for_written_pages_or_per_request",
        "what": "Exact written pages per request (currently only summed active_kv_tokens bounds "
                "written pages); stable request_id mapping between server req#, engine queue id "
                "and proxy req_id.",
        "where": "src/runtime/engine/hyv3_core.cpp:586-590 sums program->position(lane) only; "
                 "src/models/hyv3/program.cpp:54 Program::position(lane) exists; "
                 "src/runtime/engine/hyv3_core.cpp:1096-1106 QueueEntry request_id is engine id; "
                 "src/serve/openai_chat_http.cpp:41 req_id = ++request_seq_ (server id, not exposed "
                 "in metrics/slots)",
        "suggested": "Expose engine_request_id and server_request_id together in request JSONL/"
                     "/stats entries; per-request {written_tokens, written_pages, "
                     "peak_materialized_pages}; add gauge ninfer:active_kv_written_pages (sum of "
                     "ceil(position_i/page_tokens))",
    },
]


def build_report(cfg: dict[str, Any], log_state: LogState, workload: dict[str, Any],
                 samples: list[dict[str, Any]], since: datetime | None, until: datetime | None,
                 args: argparse.Namespace, mode: str, source_meta: dict[str, Any]) -> dict[str, Any]:
    raw_requests = _windowed_requests(log_state.requests, since, until)
    match = match_workload_rows(raw_requests, workload.get("rows") or [])
    request_records = []
    for rec in raw_requests.values():
        if since is not None or until is not None:
            times = [rec.get("started_ts"), rec.get("finished_ts"),
                     rec.get("transport_cancelled_ts")]
            if not any(_in_window(t, since, until) for t in times if t is not None):
                continue
        request_records.append(_finalize_request(rec, cfg))
    request_records.sort(key=lambda r: (r["request_id"] or 0))

    throughput = [t for t in log_state.throughput
                  if _in_window(t.get("ts"), since, until)]
    throughput_json = [
        {k: v for k, v in item.items() if k != "ts"}
        for item in throughput
    ]

    derived = derive_queue_and_samples(request_records, {r["request_id"]: r for r in request_records},
                                       samples, throughput, cfg)
    samples_out = derived["samples"]
    occupancy = _summarize_occupancy(samples_out, cfg)
    queue = _summarize_queue(samples_out, derived["episodes"], request_records)

    # Per-request queue waits and timeline.
    queue_waits = [
        {
            "request_id": r["request_id"],
            "started_ts": r["started_ts"],
            "admitted_ts_est": r["admitted_ts_est"],
            "queue_wait_seconds_est": r["queue_wait_seconds_est"],
            "queue_wait_seconds_ttft_minus_prefill": r["queue_wait_seconds_ttft_minus_prefill"],
            "ttft_seconds": r["ttft_seconds"],
            "prefill_seconds_est": r["prefill_seconds_est"],
            "decode_seconds_est": r["decode_seconds_est"],
            "required_pages": r["required_pages"],
            "reserved_pages": r["reserved_pages"],
            "written_kv_tokens": r["written_kv_tokens"],
            "peak_pages": r["peak_pages"],
            "prompt_tokens": r["prompt_tokens"],
        }
        for r in request_records if r.get("queue_wait_seconds_est") is not None
    ]
    timeline_requests = [
        {
            "request_id": r["request_id"],
            "started_ts": r["started_ts"],
            "prefill_start_ts_est": r["admitted_ts_est"],
            "prefill_end_ts_est": r["first_token_ts_est"],
            "decode_start_ts_est": r["first_token_ts_est"],
            "decode_end_ts_est": r["finished_ts"],
            "prefill_piece_widths_est": r["prefill_piece_widths_est"],
            "prefill_seconds_est": r["prefill_seconds_est"],
            "decode_seconds_est": r["decode_seconds_est"],
            "required_pages": r["required_pages"],
            "peak_pages": r["peak_pages"],
            "written_kv_tokens": r["written_kv_tokens"],
            "running_at_admission_est": None,
        }
        for r in request_records
    ]
    # Add coarse active count at admission estimate from 1s samples (nearest sample).
    sample_times = [s.get("ts") for s in samples_out if s.get("ts") is not None]
    for item in timeline_requests:
        adm = _parse_ts(item.get("prefill_start_ts_est"))
        if adm is None or not sample_times:
            continue
        idx = bisect_left(sample_times, adm)
        candidates = [j for j in (idx - 1, idx) if 0 <= j < len(sample_times)]
        j = min(candidates, key=lambda j: abs((sample_times[j] - adm).total_seconds()))
        item["running_at_admission_est"] = samples_out[j].get("running")
        item["nearest_metric_sample_ts"] = samples_out[j].get("ts_iso")

    # Timeline points from samples (bounded projection; keeps key fields only).
    timeline_points = []
    for s in samples_out:
        if len(timeline_points) >= (getattr(args, "max_timeline_points", 5000) or 5000):
            break
        timeline_points.append({
            "ts_iso": s.get("ts_iso"),
            "occupied_pages": s.get("occupied_pages"),
            "free_pages": s.get("free_pages"),
            "lease_pages": s.get("lease_pages"),
            "lease_pages_lower": s.get("lease_pages_lower"),
            "lease_pages_upper": s.get("lease_pages_upper"),
            "active_kv_tokens": s.get("active_kv_tokens"),
            "written_pages_lower": s.get("written_pages_lower"),
            "written_pages_upper": s.get("written_pages_upper"),
            "running": s.get("running"),
            "prefilling": s.get("prefilling"),
            "decode_ready": s.get("decode_ready"),
            "waiting": s.get("waiting"),
            "peak_occupied_pages": s.get("peak_occupied_pages"),
            "peak_active_kv_tokens": s.get("peak_active_kv_tokens"),
            "decode_avg_width_cum": s.get("decode_avg_width_cum"),
            "interval": s.get("interval"),
            "active_reconstruction": s.get("active_reconstruction"),
            "queue_observation": s.get("queue_observation"),
        })

    # Request statistics.
    required = [r["required_pages"] for r in request_records if r.get("required_pages") is not None]
    prompts = [r["prompt_tokens"] for r in request_records if r.get("prompt_tokens") is not None]
    outputs = [r["output_tokens"] for r in request_records if r.get("output_tokens") is not None]
    written_tokens = [r["written_kv_tokens"] for r in request_records if r.get("written_kv_tokens") is not None]
    finish_kinds = Counter(r.get("finish_kind") or "no_done" for r in request_records)
    missing_counts = Counter()
    for r in request_records:
        for m in r.get("missing_fields") or []:
            missing_counts[m.split(" (")[0]] += 1

    summary = {
        "mode": mode,
        "inputs": source_meta,
        "config": {
            "page_tokens": cfg["page_tokens"],
            "kv_capacity_pages": cfg["kv_capacity_pages"],
            "kv_capacity_tokens": cfg["kv_capacity_tokens"],
            "max_context": cfg["max_context"],
            "max_concurrency": cfg["max_concurrency"],
            "default_max_tokens": cfg["default_max_tokens"],
            "prefill_chunk": cfg["prefill_chunk"],
        },
        "window": {
            "since": _iso(since),
            "until": _iso(until),
        },
        "requests": {
            "count": len(request_records),
            "with_done": sum(1 for r in request_records if r.get("finished_ts")),
            "without_done": sum(1 for r in request_records if not r.get("finished_ts")),
            "finish_kinds": dict(finish_kinds),
            "prompt_tokens": _stats(prompts),
            "output_tokens": _stats(outputs),
            "required_pages": _stats(required),
            "required_pages_total": sum(required) if required else 0,
            "written_kv_tokens": _stats(written_tokens),
            "written_pages_end_total": sum(
                r.get("written_pages") for r in request_records if r.get("written_pages") is not None),
            "missing_field_counts": dict(missing_counts),
            "workload_match": match,
        },
        "occupancy": occupancy,
        "queue": queue,
        "timeline": {
            "requests": timeline_requests,
            "throughput_5s": throughput_json,
            "points": timeline_points,
        },
        "per_request": request_records,
        "missing_engine_fields": _REQUIRED_ENGINE_FIELDS,
        "notes": [
            "Offline evidence is parsed from service log lines and 1 s sys_metrics samples; queue "
            "reasons and wait durations are inferred, not engine-attested.",
            "required_pages follows HYV3 Program::reserve(lane, frontier): frontier = prompt + "
            "min(max_tokens, max_context - prompt + 1) - 1; pages = ceil(frontier / page_tokens).",
            "reserved_pages/peak_pages are derived full-frontier reservations (all reserved at "
            "admission by HYV3); written_kv_tokens = prompt + max(0, output_tokens - 1) "
            "(final sampled token is not fed back into KV).",
            "Per-request prefill piece width is derived from computed_prefill_tokens (<= prefill "
            "chunk); shared-pass grouping and exact per-pass widths are not in historical logs.",
            "Historical sys_metrics has no device_main_kv_lease_pages and sys_sampler flattens "
            "label sets; lease pages are bounded as occupied_pages - written_pages bounds.",
            "peak_occupied_kv_pages / peak_active_kv_tokens are scoped to the current or last "
            "busy period; a sample before the first arrival may still show the previous round's peak.",
        ],
    }
    return summary


# ---------------------------------------------------------------------------
# CLI / output
# ---------------------------------------------------------------------------

def write_report(report: dict[str, Any], args: argparse.Namespace, out_dir: Path | None) -> None:
    out_path = Path(args.out) if args.out else (out_dir / "kv_queue_report.json" if out_dir else None)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out_path}")
    if args.print_summary:
        print_summary(report)
    if args.summary_md:
        md_path = Path(args.summary_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_summary(report), encoding="utf-8")
        print(f"wrote {md_path}")


def print_summary(report: dict[str, Any]) -> None:
    req = report["requests"]
    occ = report["occupancy"]
    q = report["queue"]
    print(f"requests: {req['count']} done={req['with_done']} no_done={req['without_done']} "
          f"kinds={req['finish_kinds']}")
    print(f"required_pages: {req['required_pages']}")
    print(f"occupancy: max_observed={occ.get('occupied_pages_observed_max')}/{occ.get('pool_pages')} "
          f"peak_metric={occ.get('peak_occupied_pages_metric_max')} "
          f"peak_sample={occ.get('peak_occupancy_sample')}")
    print(f"queue: samples_waiting={q['samples_with_waiting_positive']} "
          f"reasons={q['reason_counts_at_samples']} episodes={len(q['episodes'])}")
    for ep in q["episodes"]:
        print(f"  episode {ep['episode']}: {ep['first_sample_ts']}..{ep['last_sample_ts']} "
              f"n={ep['sample_count']} reasons={ep['reasons']} "
              f"heads={ep['head_request_ids']} occ={ep['occupied_pages_min']}..{ep['occupied_pages_max']} "
              f"free={ep['free_pages_min']}..{ep['free_pages_max']}")
    waits = q["estimated_per_request_queue_waits"]
    print(f"queue_waits_est: {waits['stats_ge_0p01s']} "
          f"max_ids={waits['max_request_ids']}")


def render_markdown_summary(report: dict[str, Any]) -> str:
    req = report["requests"]
    occ = report["occupancy"]
    q = report["queue"]
    lines = [
        "# KV / queue observation summary (auto-generated by kv_queue_observe.py)",
        "",
        f"- Mode: {report['mode']}",
        f"- Window: {report['window']}",
        f"- Requests: {req['count']} (done {req['with_done']}, no-done {req['without_done']}); "
        f"finish kinds {req['finish_kinds']}",
        f"- Prompt tokens: {req['prompt_tokens']}",
        f"- Required pages: {req['required_pages']}",
        f"- Occupancy: observed max {occ.get('occupied_pages_observed_max')}/{occ.get('pool_pages')}, "
        f"peak metric {occ.get('peak_occupied_pages_metric_max')}",
        f"- Peak sample: {occ.get('peak_occupancy_sample')}",
        f"- Queue samples with waiting>0: {q['samples_with_waiting_positive']}; "
        f"reasons {q['reason_counts_at_samples']}",
        "",
        "## Queue episodes",
        "",
    ]
    for ep in q["episodes"]:
        lines.append(
            f"- **episode {ep['episode']}** `{ep['first_sample_ts']}`..`{ep['last_sample_ts']}` "
            f"({ep['sample_count']} samples, span {ep['observed_span_s']}s): reasons {ep['reasons']}, "
            f"heads {ep['head_request_ids']}, running {ep['running_min']}..{ep['running_max']}, "
            f"waiting {ep['waiting_min']}..{ep['waiting_max']}, occupied {ep['occupied_pages_min']}.."
            f"{ep['occupied_pages_max']}/{occ.get('pool_pages')}, free {ep['free_pages_min']}.."
            f"{ep['free_pages_max']}, head_missing_pages_max {ep['head_missing_pages_max']}; "
            f"details: {'; '.join(ep['details'][:3])}"
        )
    lines += [
        "",
        "## Engine fields still missing for §3.5",
        "",
    ]
    for item in report.get("missing_engine_fields") or []:
        lines.append(f"- `{item['field']}`: {item['where']}")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default=None, help="existing suite run directory for offline replay")
    p.add_argument("--live", action="store_true", help="poll read-only HTTP endpoints (live observer)")
    p.add_argument("--base-url", default="http://127.0.0.1:30001", help="engine base URL in live mode")
    p.add_argument("--service-log", default=None, help="service.err/log path to tail in live mode")
    p.add_argument("--workload", action="append", default=None,
                   help="workload JSONL path (repeatable) for live mode matching")
    p.add_argument("--observe-file", action="append", default=None,
                   help="additional observe_*.jsonl sample file for offline mode (repeatable)")
    p.add_argument("--out", default=None, help="JSON report output path")
    p.add_argument("--summary-md", default=None, help="optional Markdown summary output path")
    p.add_argument("--print-summary", action="store_true")
    p.add_argument("--since", default=None, help="ISO timestamp lower bound (e.g. 2026-12-16T09:08:44)")
    p.add_argument("--until", default=None, help="ISO timestamp upper bound")
    p.add_argument("--page-tokens", type=int, default=None)
    p.add_argument("--pool-pages", type=int, default=None)
    p.add_argument("--max-context", type=int, default=None)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--default-max-tokens", type=int, default=None)
    p.add_argument("--prefill-chunk", type=int, default=None)
    p.add_argument("--max-requests", type=int, default=20000)
    p.add_argument("--max-workload", type=int, default=10000)
    p.add_argument("--max-samples", type=int, default=30000)
    p.add_argument("--max-throughput", type=int, default=5000)
    p.add_argument("--max-timeline-points", type=int, default=5000)
    p.add_argument("--max-queue-events", type=int, default=4096)
    # live-only
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--polls", type=int, default=0)
    p.add_argument("--samples-out", default=None, help="append normalized live samples JSONL")
    p.add_argument("--no-slots", action="store_true")
    p.add_argument("--no-load", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.live:
        return run_live(args)
    if not args.run_dir:
        parser.error("either --live or --run-dir is required")
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        parser.error(f"run directory does not exist: {run_dir}")
    since = _parse_ts(args.since)
    until = _parse_ts(args.until)

    cfg = dict(DEFAULT_CONFIG)
    server_info = load_server_info(run_dir, cfg)
    log_state = LogState(max_requests=args.max_requests, max_throughput=args.max_throughput)
    log_paths = [p for p in (run_dir / "service.err", run_dir / "service.log") if p.exists()]
    for path in log_paths:
        parse_log_file(path, log_state)
    for key, value in log_state.config_hints.items():
        cfg[key] = value
    # CLI overrides win.
    if args.page_tokens:
        cfg["page_tokens"] = args.page_tokens
    if args.pool_pages:
        cfg["kv_capacity_pages"] = args.pool_pages
    if args.max_context:
        cfg["max_context"] = args.max_context
    if args.max_concurrency:
        cfg["max_concurrency"] = args.max_concurrency
    if args.default_max_tokens:
        cfg["default_max_tokens"] = args.default_max_tokens
    if args.prefill_chunk:
        cfg["prefill_chunk"] = args.prefill_chunk
    if cfg.get("kv_capacity_tokens") and cfg.get("kv_capacity_pages") and not args.page_tokens:
        derived = int(cfg["kv_capacity_tokens"]) // int(cfg["kv_capacity_pages"])
        if derived > 0:
            cfg["page_tokens"] = derived

    workload = load_workload_rows(run_dir, since, until, max_rows=args.max_workload)
    sys_data = load_sys_metrics(run_dir, cfg, since, until, max_samples=args.max_samples)
    observe_paths = [Path(p) for p in (args.observe_file or [])]
    observe_paths += sorted(run_dir.glob("observe_*.jsonl"))
    observe_data = load_observe_samples(observe_paths, cfg, since, until, max_samples=args.max_samples)
    samples = sys_data["samples"] + observe_data["samples"]
    source_meta = {
        "run_dir": str(run_dir),
        "log_paths": [str(p) for p in log_paths],
        "service_log_lines": log_state.lines_seen,
        "sys_metric_samples": sys_data["total_seen"],
        "observe_samples": observe_data["total_seen"],
        "workload_rows": workload["total_seen"],
        "server_info": bool(server_info),
    }
    report = build_report(cfg, log_state, workload, samples, since, until, args,
                          mode="offline", source_meta=source_meta)
    write_report(report, args, out_dir=run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
