#!/usr/bin/env python3
"""Minimal-overhead transparent HTTP/SSE recording proxy for NInfer.

Adapted from ``hymt3/recorder/proxy.py``.  The recorder sits in front of the
engine (default 127.0.0.1:30000 -> http://127.0.0.1:30001) and appends one
workload JSONL row per generated request.  Windows defaults use the suite's
own ``logs`` directory; every environment variable of the original script is
still honoured.

Optional ``RECORDER_INJECT_USAGE=1`` adds ``stream_options.include_usage`` to
recorded chat/completion requests that stream, so the engine returns exact
usage in a final empty-choices chunk.  It is off by default because it changes
what the client receives.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any
import uuid

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

try:
    import orjson

    def _loads(raw: bytes) -> Any:
        return orjson.loads(raw)

    def _dumps(obj: Any) -> bytes:
        return orjson.dumps(obj)
except Exception:  # pragma: no cover - portable stdlib fallback
    orjson = None

    def _loads(raw: bytes) -> Any:
        return json.loads(raw.decode("utf-8"))

    def _dumps(obj: Any) -> bytes:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

SUITE_ROOT = Path(__file__).resolve().parents[1]
LISTEN_HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "30000"))
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://127.0.0.1:30001").rstrip("/")
LOG_DIR = Path(os.environ.get("WORKLOAD_LOG_DIR", str(SUITE_ROOT / "logs")))
INJECT_USAGE = os.environ.get("RECORDER_INJECT_USAGE", "0") == "1"
RECORD_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses", "/generate"})
HOP_BY_HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})

_LOG_QUEUE: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=4096)
_LOG_DROPPED = 0


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def _decode_json_safe(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        obj = _loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _maybe_inject_usage(path: str, body: bytes) -> tuple[bytes, bool]:
    """Add stream_options.include_usage to a streaming chat/completion request."""
    if not INJECT_USAGE or path not in ("/v1/chat/completions", "/v1/completions"):
        return body, False
    req_json = _decode_json_safe(body)
    if req_json is None or not req_json.get("stream"):
        return body, False
    options = req_json.get("stream_options")
    if isinstance(options, dict) and options.get("include_usage"):
        return body, False
    if not isinstance(options, dict):
        options = {}
        req_json["stream_options"] = options
    options["include_usage"] = True
    return _dumps(req_json), True


def _writer_worker() -> None:
    """Parse completed payloads off the event loop and append JSONL lines."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cur_day = ""
    fh = None
    try:
        while True:
            item = _LOG_QUEUE.get()
            if item is None:
                break
            try:
                day = datetime.now().strftime("%Y%m%d")
                target_path = LOG_DIR / f"workload_{day}.jsonl"
                if day != cur_day or fh is None or not target_path.exists():
                    if fh is not None:
                        fh.close()
                    cur_day = day
                    fh = open(target_path, "ab", buffering=65536)
                record = _build_record(item)
                fh.write(_dumps(record))
                fh.write(b"\n")
                # Flush every record: a terminated proxy must not lose the last
                # few requests (the original suite only flushed an empty queue).
                fh.flush()
            except Exception as exc:
                if fh is not None:
                    err = {"ts_iso": datetime.now().isoformat(), "recorder_error": repr(exc)}
                    fh.write(_dumps(err) + b"\n")
                    fh.flush()
            finally:
                _LOG_QUEUE.task_done()
    finally:
        if fh is not None:
            fh.close()

def _extract_sse_summary(chunks: list[tuple[int, bytes]]) -> dict[str, Any]:
    raw_all = b"".join(data for _, data in chunks)
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    usage = None
    content_chunk_times: list[int] = []

    buf = b""
    event_offset = 0
    # Walk raw chunks to associate first meaningful token & chunk intervals accurately.
    for ts_ns, data in chunks:
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload_bytes = line[5:].strip()
            if not payload_bytes or payload_bytes == b"[DONE]":
                continue
            obj = _decode_json_safe(payload_bytes)
            if obj is None:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                ch0 = choices[0]
                if ch0.get("finish_reason") is not None:
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                txt = delta.get("content") or ch0.get("text")
                rc = delta.get("reasoning_content")
                if txt:
                    text_parts.append(txt)
                    content_chunk_times.append(ts_ns)
                elif rc:
                    reasoning_parts.append(rc)
                    content_chunk_times.append(ts_ns)
            elif obj.get("text"):
                text_parts.append(str(obj["text"]))
                content_chunk_times.append(ts_ns)
            event_offset += 1

    # Fallback if upstream did not emit SSE lines (e.g. error JSON on stream=true).
    if event_offset == 0 and raw_all:
        obj = _decode_json_safe(raw_all)
        if obj is not None:
            return _extract_json_summary(obj)

    return {
        "response_text": "".join(text_parts),
        "reasoning_text": "".join(reasoning_parts) or None,
        "finish_reason": finish_reason,
        "usage": usage,
        "sse_events": event_offset,
        "token_chunk_times_ns": content_chunk_times,
    }


def _extract_json_summary(obj: dict[str, Any] | None) -> dict[str, Any]:
    if obj is None:
        return {"response_text": None, "reasoning_text": None, "finish_reason": None, "usage": None, "sse_events": 0, "token_chunk_times_ns": []}
    text = None
    reasoning = None
    finish_reason = None
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        ch0 = choices[0]
        finish_reason = ch0.get("finish_reason")
        msg = ch0.get("message") or {}
        text = msg.get("content") if "content" in msg else ch0.get("text")
        reasoning = msg.get("reasoning_content")
    elif "text" in obj:
        text = obj.get("text")
        meta = obj.get("meta_info") or {}
        finish_reason = (meta.get("finish_reason") or {}).get("type")
    return {
        "response_text": text,
        "reasoning_text": reasoning,
        "finish_reason": finish_reason,
        "usage": obj.get("usage"),
        "sse_events": 0,
        "token_chunk_times_ns": [],
    }


def _build_record(item: dict[str, Any]) -> dict[str, Any]:
    req_json = _decode_json_safe(item["req_body"]) or {}
    chunks: list[tuple[int, bytes]] = item["chunks"]
    is_sse = item["is_sse"]
    if is_sse:
        resp_info = _extract_sse_summary(chunks)
    else:
        resp_info = _extract_json_summary(_decode_json_safe(b"".join(d for _, d in chunks)))

    t_start = item["t_start_ns"]
    t_end = item["t_end_ns"]
    token_times = resp_info.pop("token_chunk_times_ns")
    first_tok_ns = token_times[0] if token_times else item["t_first_byte_ns"]
    ttft_ms = round((first_tok_ns - t_start) / 1e6, 3) if first_tok_ns else None
    e2e_ms = round((t_end - t_start) / 1e6, 3)

    itls_ms = sorted((token_times[i] - token_times[i - 1]) / 1e6 for i in range(1, len(token_times)))
    usage = resp_info.get("usage") or {}
    comp_tokens = usage.get("completion_tokens")
    e2e_tok_s = round(comp_tokens / ((t_end - t_start) / 1e9), 2) if (comp_tokens and t_end > t_start) else None
    decode_tok_s = None
    if is_sse and len(token_times) >= 2 and comp_tokens and t_end > first_tok_ns and comp_tokens > 1:
        decode_tok_s = round((comp_tokens - 1) / ((t_end - first_tok_ns) / 1e9), 2)

    messages = req_json.get("messages")
    return {
        "req_id": item["req_id"],
        "ts_iso": item["ts_iso"],
        "path": item["path"],
        "status": item["status"],
        "aborted": item["aborted"],
        "stream": bool(req_json.get("stream", False)),
        "inflight_at_arrival": item["inflight_at_arrival"],
        "peak_inflight": item["peak_inflight"],
        "arrival_gap_ms": item["arrival_gap_ms"],
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "e2e_tok_s": e2e_tok_s,
        "decode_tok_s": decode_tok_s,
        "itl_p50_ms": _quantile(itls_ms, 0.50),
        "itl_p95_ms": _quantile(itls_ms, 0.95),
        "itl_p99_ms": _quantile(itls_ms, 0.99),
        "itl_max_ms": round(itls_ms[-1], 3) if itls_ms else None,
        "model": req_json.get("model"),
        "sampling": {
            k: req_json[k]
            for k in (
                "temperature", "top_p", "top_k", "min_p", "presence_penalty",
                "frequency_penalty", "repeat_penalty", "repetition_penalty",
                "max_tokens", "max_completion_tokens", "n_predict", "seed",
                "stop", "chat_template_kwargs", "stream_options",
            )
            if k in req_json
        },
        "messages": messages,
        "prompt": req_json.get("prompt") or req_json.get("text"),
        "response_text": resp_info.get("response_text"),
        "reasoning_text": resp_info.get("reasoning_text"),
        "finish_reason": resp_info.get("finish_reason"),
        "usage": resp_info.get("usage"),
        "sse_chunks": len(chunks) if is_sse else 0,
        "sse_events": resp_info.get("sse_events", 0),
        "injected_usage": bool(item.get("injected_usage", False)),
        "dropped_records": item["dropped_records"],
    }

class RecorderState:
    def __init__(self, session: ClientSession) -> None:
        self.session = session
        self.inflight = 0
        self.active_peaks: dict[str, int] = {}
        self.last_arrival_ns: int | None = None
        self.total_recorded = 0
        self.dropped = 0


def _filter_headers(headers: Any) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }


async def handle_proxy(request: web.Request) -> web.StreamResponse:
    state: RecorderState = request.app["state"]
    path = request.path
    if path == "/_recorder/stats" and request.method == "GET":
        return web.json_response({
            "inflight": state.inflight,
            "total_recorded": state.total_recorded,
            "queue_size": _LOG_QUEUE.qsize(),
            "dropped": state.dropped,
            "upstream": UPSTREAM_URL,
            "inject_usage": INJECT_USAGE,
        })

    should_record = request.method == "POST" and path in RECORD_PATHS
    req_body = await request.read()
    injected_usage = False
    if should_record:
        req_body, injected_usage = _maybe_inject_usage(path, req_body)
    target_url = f"{UPSTREAM_URL}{request.rel_url}"
    req_headers = _filter_headers(request.headers)

    transport = request.transport
    if transport is not None:
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                import socket
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

    if not should_record:
        async with state.session.request(
            request.method, target_url, headers=req_headers, data=req_body
        ) as upstream_resp:
            body = await upstream_resp.read()
            return web.Response(
                status=upstream_resp.status,
                headers=_filter_headers(upstream_resp.headers),
                body=body,
            )

    req_id = uuid.uuid4().hex[:16]
    t_start_ns = time.perf_counter_ns()
    ts_iso = datetime.now().isoformat(timespec="milliseconds")
    arrival_gap_ms = (
        round((t_start_ns - state.last_arrival_ns) / 1e6, 3)
        if state.last_arrival_ns is not None
        else None
    )
    state.last_arrival_ns = t_start_ns

    state.inflight += 1
    inflight_at_arrival = state.inflight
    for rid in state.active_peaks:
        if state.inflight > state.active_peaks[rid]:
            state.active_peaks[rid] = state.inflight
    state.active_peaks[req_id] = state.inflight

    chunks: list[tuple[int, bytes]] = []
    t_first_byte_ns: int | None = None
    status = 502
    is_sse = False
    aborted = False

    try:
        async with state.session.request(
            request.method, target_url, headers=req_headers, data=req_body
        ) as upstream_resp:
            status = upstream_resp.status
            resp_headers = _filter_headers(upstream_resp.headers)
            ctype = upstream_resp.headers.get("Content-Type", "").lower()
            is_sse = "text/event-stream" in ctype

            if not is_sse:
                body = await upstream_resp.read()
                t_first_byte_ns = time.perf_counter_ns()
                chunks.append((t_first_byte_ns, body))
                return web.Response(status=status, headers=resp_headers, body=body)

            stream_resp = web.StreamResponse(status=status, headers=resp_headers)
            await stream_resp.prepare(request)
            async for chunk in upstream_resp.content.iter_any():
                if not chunk:
                    continue
                # Forward to client first before recording timestamp/bytes.
                await stream_resp.write(chunk)
                now_ns = time.perf_counter_ns()
                if t_first_byte_ns is None:
                    t_first_byte_ns = now_ns
                chunks.append((now_ns, chunk))
            await stream_resp.write_eof()
            return stream_resp
    except (asyncio.CancelledError, ConnectionResetError):
        aborted = True
        raise
    finally:
        t_end_ns = time.perf_counter_ns()
        peak_inflight = state.active_peaks.pop(req_id, inflight_at_arrival)
        state.inflight -= 1
        item = {
            "req_id": req_id,
            "ts_iso": ts_iso,
            "path": path,
            "status": status,
            "aborted": aborted,
            "inflight_at_arrival": inflight_at_arrival,
            "peak_inflight": peak_inflight,
            "arrival_gap_ms": arrival_gap_ms,
            "t_start_ns": t_start_ns,
            "t_first_byte_ns": t_first_byte_ns,
            "t_end_ns": t_end_ns,
            "is_sse": is_sse,
            "req_body": req_body,
            "chunks": chunks,
            "injected_usage": injected_usage,
            "dropped_records": state.dropped,
        }
        try:
            _LOG_QUEUE.put_nowait(item)
            state.total_recorded += 1
        except queue.Full:
            state.dropped += 1

async def _on_startup(app: web.Application) -> None:
    connector = TCPConnector(limit=0, ttl_dns_cache=300, enable_cleanup_closed=True)
    timeout = ClientTimeout(total=None, sock_connect=10, sock_read=None)
    session = ClientSession(connector=connector, timeout=timeout, auto_decompress=False, trust_env=False)
    app["state"] = RecorderState(session=session)
    writer = threading.Thread(target=_writer_worker, name="workload-jsonl-writer", daemon=True)
    writer.start()
    app["writer_thread"] = writer


async def _on_cleanup(app: web.Application) -> None:
    await app["state"].session.close()
    _LOG_QUEUE.put(None)
    app["writer_thread"].join(timeout=5)


def main() -> None:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", handle_proxy)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, access_log=None)


if __name__ == "__main__":
    main()
