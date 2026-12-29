"""Blazing-fast Mac live streaming client -> Mumbai GPU Sage-Interaction.

Supports:
  1. --bench-transport : Measures WebSocket vs HTTP keep-alive RTT to GPU endpoint.
  2. --bench-e2e       : Streams hardware-scaled 560x364 BGRA deltas (real ScreenCaptureKit
                         or synthetic IOSurface) to GPU Sage-Interaction with full
                         per-stage latency breakdown (capture, diff+LZ4, wire, decode,
                         vision, LLM, e2e).
  3. --live            : Continuous real-time Mac desktop -> GPU Sage-Interaction HUD.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes as C
import json
import math
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
from typing import Any

import aiohttp
import numpy as np

from live.wire import DeltaEncoder, pack_infer, pack_ping

LIVE_CB = C.CFUNCTYPE(None, C.POINTER(C.c_uint8), C.c_int, C.c_int, C.c_int, C.c_double, C.c_int)


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 2),
        "p50": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
    }


def _headers(api_key: str) -> dict[str, str]:
    h: dict[str, str] = {}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _ws_url(base_url: str, path: str = "/v1/skydive/ws") -> str:
    b = base_url.rstrip("/")
    if b.startswith("https://"):
        b = "wss://" + b[len("https://") :]
    elif b.startswith("http://"):
        b = "ws://" + b[len("http://") :]
    return b + path


def _make_connector() -> aiohttp.TCPConnector:
    return aiohttp.TCPConnector(limit=4, ttl_dns_cache=300, force_close=False, enable_cleanup_closed=True)


async def bench_transport(base_url: str, api_key: str, n: int = 25) -> dict[str, Any]:
    results: dict[str, Any] = {"base_url": base_url, "n": n}
    hdrs = _headers(api_key)
    async with aiohttp.ClientSession(connector=_make_connector(), headers=hdrs) as sess:
        # 1. HTTP keep-alive /healthz + /v1/skydive/packet PING
        http_rtts: list[float] = []
        endpoint_path = "/v1/skydive/packet"
        try:
            async with sess.get(base_url.rstrip("/") + "/healthz", timeout=aiohttp.ClientTimeout(total=10)) as r:
                results["healthz_status"] = r.status
                results["healthz_body"] = (await r.text())[:200]
        except Exception as exc:
            results["healthz_error"] = str(exc)

        # Probe /v1/skydive/packet vs /v1/chat/completions
        for cand in ("/v1/skydive/packet", "/v1/chat/completions"):
            try:
                async with sess.post(
                    base_url.rstrip("/") + cand,
                    data=pack_ping(0),
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as r:
                    if r.status == 200:
                        endpoint_path = cand
                        break
                    results[f"probe_{cand}"] = r.status
            except Exception as exc:
                results[f"probe_{cand}_err"] = str(exc)

        results["http_path"] = endpoint_path
        url = base_url.rstrip("/") + endpoint_path
        for i in range(n + 3):
            t0 = time.perf_counter_ns()
            async with sess.post(
                url,
                data=pack_ping(i + 1),
                headers={"Content-Type": "application/octet-stream"},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as r:
                body = await r.read()
                t1 = time.perf_counter_ns()
                if r.status != 200:
                    results["http_error"] = f"HTTP {r.status}: {body[:160]!r}"
                    break
                if i >= 3:
                    http_rtts.append((t1 - t0) / 1e6)
        results["http_keepalive_ms"] = _stats(http_rtts)

        # 2. WebSocket binary ping
        ws_rtts: list[float] = []
        ws_ok = False
        for path in ("/v1/skydive/ws", "/ws"):
            try:
                async with sess.ws_connect(
                    _ws_url(base_url, path),
                    headers=hdrs,
                    compress=0,
                    timeout=10.0,
                ) as ws:
                    ready = await ws.receive_json(timeout=10.0)
                    results["ws_path"] = path
                    results["ws_ready"] = ready
                    for i in range(n + 3):
                        t0 = time.perf_counter_ns()
                        await ws.send_bytes(pack_ping(i + 1))
                        _ = await ws.receive_str(timeout=10.0)
                        t1 = time.perf_counter_ns()
                        if i >= 3:
                            ws_rtts.append((t1 - t0) / 1e6)
                    ws_ok = True
                    break
            except Exception as exc:
                results[f"ws_{path}_error"] = str(exc)
        results["ws_ok"] = ws_ok
        results["ws_ms"] = _stats(ws_rtts)
    return results


class _FramePipe:
    """Thread-safe bridge from native ScreenCaptureKit callback -> asyncio sender."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._event = threading.Event()
        self.captured = 0
        self.dropped = 0
        self.idle = 0

    def on_native(self, base, w: int, h: int, stride: int, age_ms: float, is_idle: int) -> None:
        if is_idle:
            self.idle += 1
            return
        if w != self.width or h != self.height:
            return
        buf = C.string_at(base, stride * h)
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(h, stride)
        frame = np.ascontiguousarray(raw[:, : w * 4]).reshape(h, w, 4)
        t_cap = time.perf_counter_ns()
        with self._lock:
            if self._latest is not None:
                self.dropped += 1
            self._latest = (frame, 0.0 if math.isnan(age_ms) else float(age_ms), t_cap)
            self.captured += 1
            self._event.set()

    def pop(self, timeout: float = 0.05) -> tuple[np.ndarray, float, int] | None:
        if not self._event.wait(timeout):
            return None
        with self._lock:
            item = self._latest
            self._latest = None
            self._event.clear()
            return item


def _make_synthetic_frames(count: int, width: int, height: int) -> list[np.ndarray]:
    """Fallback pure-NumPy synthetic desktop frames (for Linux or when capture.dylib absent)."""
    frames = []
    base = np.full((height, width, 4), 245, dtype=np.uint8)
    base[:28, :, :] = [56, 42, 34, 255]  # macOS menu bar
    base[28:72, :, :] = [235, 232, 228, 255]  # browser toolbar
    base[:, :, 3] = 255
    side = 48
    x, y = 24, 96
    for i in range(count):
        f = base.copy()
        x = (x + 29) % (width - side)
        y = 80 + ((y - 80 + 19) % (height - 80 - side))
        f[y : y + side, x : x + side, 0] = (i * 47 + 80) % 256
        f[y : y + side, x : x + side, 1] = (i * 91 + 40) % 256
        f[y : y + side, x : x + side, 2] = (i * 137 + 120) % 256
        frames.append(f)
    return frames


async def _send_ws_or_http(
    sess: aiohttp.ClientSession,
    ws: aiohttp.ClientWebSocketResponse | None,
    http_url: str,
    payload: bytes,
) -> dict[str, Any]:
    if ws is not None:
        await ws.send_bytes(payload)
        return json.loads(await ws.receive_str(timeout=30.0))
    async with sess.post(
        http_url,
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=aiohttp.ClientTimeout(total=30.0),
    ) as r:
        data = await r.json()
        if r.status != 200 or not data.get("ok", False):
            raise RuntimeError(f"Server error HTTP {r.status}: {data}")
        return data


async def run_e2e(
    base_url: str,
    api_key: str,
    source: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    infer_every: int,
    max_tokens: int,
    transport: str,
    http_path: str,
    live_hud: bool,
) -> dict[str, Any]:
    hdrs = _headers(api_key)
    enc = DeltaEncoder(tile=32, key_interval=120)
    http_url = base_url.rstrip("/") + http_path

    # Load native capture.dylib if available on macOS
    cap_lib = None
    dylib_path = Path(__file__).resolve().parent / "capture.dylib"
    if dylib_path.is_file():
        cap_lib = C.CDLL(str(dylib_path))
        cap_lib.fv_stream_run.argtypes = [C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
        cap_lib.fv_stream_run.restype = C.c_int
        cap_lib.fv_stream_synth.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
        cap_lib.fv_stream_synth.restype = C.c_int
        cap_lib.fv_stream_stop.argtypes = []
        cap_lib.fv_stream_stop.restype = None

    async with aiohttp.ClientSession(connector=_make_connector(), headers=hdrs) as sess:
        ws = None
        used_transport = "http"
        if transport in ("auto", "ws"):
            for path in ("/v1/skydive/ws", "/ws"):
                try:
                    ws = await sess.ws_connect(_ws_url(base_url, path), headers=hdrs, compress=0, timeout=10.0)
                    _ = await ws.receive_json(timeout=10.0)
                    used_transport = f"ws:{path}"
                    break
                except Exception:
                    ws = None
                    if transport == "ws":
                        raise

        # Measure 10 warm pings on the exact active transport
        ping_rtts = []
        for i in range(13):
            t0 = time.perf_counter_ns()
            _ = await _send_ws_or_http(sess, ws, http_url, pack_ping(i + 1))
            t1 = time.perf_counter_ns()
            if i >= 3:
                ping_rtts.append((t1 - t0) / 1e6)

        frame_metrics: list[dict[str, Any]] = []
        infer_metrics: list[dict[str, Any]] = []

        async def process_one(idx: int, frame: np.ndarray, capture_age_ms: float, t_cap_ns: int) -> None:
            do_infer = infer_every > 0 and (idx % infer_every == 0)
            ef = enc.encode(
                frame,
                t_capture_ns=t_cap_ns,
                force_key=(idx == 0),
                infer_after=do_infer,
                max_tokens=max_tokens,
                skip_unchanged=not do_infer,
            )
            if ef is None:
                return
            t_send = time.perf_counter_ns()
            resp = await _send_ws_or_http(sess, ws, http_url, ef.packet)
            t_done = time.perf_counter_ns()
            rtt_ms = (t_done - t_send) / 1e6
            e2e_ms = capture_age_ms + ef.diff_ms + ef.compress_ms + rtt_ms
            srv_ms = float(resp.get("server_total_ms", 0.0))
            wire_ms = max(0.0, rtt_ms - srv_ms)
            rec = {
                "seq": ef.seq,
                "key": idx == 0,
                "bytes": ef.wire_bytes,
                "rects": ef.n_rects,
                "capture_age_ms": round(capture_age_ms, 2),
                "mac_enc_ms": round(ef.diff_ms + ef.compress_ms, 2),
                "wire_ms": round(wire_ms, 2),
                "gpu_decode_ms": float(resp.get("decode_ms", 0.0)),
                "gpu_vision_ms": float(resp.get("vision_ms", 0.0)),
                "gpu_ttft_ms": float(resp.get("ttft_ms", 0.0)),
                "gpu_llm_ms": float(resp.get("llm_ms", 0.0)),
                "server_ms": srv_ms,
                "rtt_ms": round(rtt_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
                "tokens": int(resp.get("tokens_out", 0)),
                "text": resp.get("text", ""),
            }
            if do_infer:
                infer_metrics.append(rec)
            else:
                frame_metrics.append(rec)
            if live_hud:
                tag = "INFER" if do_infer else "PERC "
                txt = f" | sage: {rec['text']!r}" if do_infer else ""
                print(
                    f"[{tag} #{rec['seq']:04d}] {rec['bytes']/1024:5.1f}KB "
                    f"enc={rec['mac_enc_ms']:4.2f}ms wire={rec['wire_ms']:5.1f}ms "
                    f"vis={rec['gpu_vision_ms']:4.2f}ms ttft={rec['gpu_ttft_ms']:5.1f}ms "
                    f"llm={rec['gpu_llm_ms']:5.1f}ms e2e={rec['e2e_ms']:5.1f}ms{txt}",
                    flush=True,
                )

        if source == "synthetic":
            if cap_lib is not None:
                # Use native macOS IOSurface producer on a worker thread
                pipe = _FramePipe(width, height)
                cb = LIVE_CB(pipe.on_native)
                rc_box = [0]

                def _run_synth():
                    rc_box[0] = cap_lib.fv_stream_synth(frames, width, height, fps, cb)

                th = threading.Thread(target=_run_synth, daemon=True)
                th.start()
                idx = 0
                while th.is_alive() or pipe._latest is not None:
                    item = await asyncio.to_thread(pipe.pop, 0.05)
                    if item is not None:
                        await process_one(idx, *item)
                        idx += 1
                th.join(timeout=2.0)
                source_detail = f"native_iosurface_rc={rc_box[0]}"
            else:
                synth = _make_synthetic_frames(frames, width, height)
                for idx, fr in enumerate(synth):
                    await process_one(idx, fr, 0.0, time.perf_counter_ns())
                source_detail = "numpy_synthetic"
        elif source == "live":
            if cap_lib is None:
                raise RuntimeError(f"Native macOS capture library missing: {dylib_path}")
            # ScreenCaptureKit requires main thread for CFRunLoop; run asyncio loop on worker thread
            raise RuntimeError("Use run_live_main_thread() for source=live")
        else:
            raise ValueError(f"Unknown source: {source}")

        if ws is not None:
            await ws.close()

    # Drop warmup frame 0 from steady-state stats
    steady_vis = frame_metrics[1:] if len(frame_metrics) > 1 else frame_metrics
    steady_inf = infer_metrics[1:] if len(infer_metrics) > 1 else infer_metrics
    return {
        "transport": used_transport,
        "source": f"{source}:{source_detail}",
        "size": f"{width}x{height}",
        "ping_ms": _stats(ping_rtts),
        "perception_frames": {
            "count": len(steady_vis),
            "bytes_p50": _stats([r["bytes"] for r in steady_vis]),
            "mac_enc_ms": _stats([r["mac_enc_ms"] for r in steady_vis]),
            "wire_ms": _stats([r["wire_ms"] for r in steady_vis]),
            "gpu_decode_ms": _stats([r["gpu_decode_ms"] for r in steady_vis]),
            "gpu_vision_ms": _stats([r["gpu_vision_ms"] for r in steady_vis]),
            "e2e_ms": _stats([r["e2e_ms"] for r in steady_vis]),
        },
        "infer_frames": {
            "count": len(steady_inf),
            "bytes_p50": _stats([r["bytes"] for r in steady_inf]),
            "mac_enc_ms": _stats([r["mac_enc_ms"] for r in steady_inf]),
            "wire_ms": _stats([r["wire_ms"] for r in steady_inf]),
            "gpu_vision_ms": _stats([r["gpu_vision_ms"] for r in steady_inf]),
            "gpu_ttft_ms": _stats([r["gpu_ttft_ms"] for r in steady_inf]),
            "gpu_llm_ms": _stats([r["gpu_llm_ms"] for r in steady_inf]),
            "e2e_ms": _stats([r["e2e_ms"] for r in steady_inf]),
            "sample_outputs": [r["text"] for r in steady_inf[:5]],
        },
    }


def run_live_main_thread(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    """Run real ScreenCaptureKit on the macOS main thread while streaming on an asyncio worker."""
    dylib_path = Path(__file__).resolve().parent / "capture.dylib"
    if not dylib_path.is_file():
        raise RuntimeError(f"Compile capture.dylib first: {dylib_path}")
    cap_lib = C.CDLL(str(dylib_path))
    cap_lib.fv_stream_run.argtypes = [C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
    cap_lib.fv_stream_run.restype = C.c_int
    cap_lib.fv_stream_stop.argtypes = []
    cap_lib.fv_stream_stop.restype = None

    pipe = _FramePipe(args.width, args.height)
    cb = LIVE_CB(pipe.on_native)
    stop_flag = threading.Event()
    result_box: dict[str, Any] = {}

    def _on_sigint(_sig, _frame):
        stop_flag.set()
        cap_lib.fv_stream_stop()

    signal.signal(signal.SIGINT, _on_sigint)

    async def _worker():
        hdrs = _headers(api_key)
        enc = DeltaEncoder(tile=32, key_interval=120)
        http_url = args.url.rstrip("/") + args.http_path
        vis_recs: list[dict[str, Any]] = []
        inf_recs: list[dict[str, Any]] = []
        async with aiohttp.ClientSession(connector=_make_connector(), headers=hdrs) as sess:
            ws = None
            used_transport = "http"
            if args.transport in ("auto", "ws"):
                for path in ("/v1/skydive/ws", "/ws"):
                    try:
                        ws = await sess.ws_connect(_ws_url(args.url, path), headers=hdrs, compress=0, timeout=10.0)
                        _ = await ws.receive_json(timeout=10.0)
                        used_transport = f"ws:{path}"
                        break
                    except Exception:
                        ws = None
            idx = 0
            while not stop_flag.is_set():
                item = await asyncio.to_thread(pipe.pop, 0.05)
                if item is None:
                    continue
                frame, cap_age, t_cap = item
                do_infer = args.infer_every > 0 and (idx % args.infer_every == 0)
                ef = enc.encode(
                    frame,
                    t_capture_ns=t_cap,
                    force_key=(idx == 0),
                    infer_after=do_infer,
                    max_tokens=args.max_tokens,
                    skip_unchanged=not do_infer,
                )
                if ef is None:
                    continue
                t_send = time.perf_counter_ns()
                resp = await _send_ws_or_http(sess, ws, http_url, ef.packet)
                t_done = time.perf_counter_ns()
                rtt_ms = (t_done - t_send) / 1e6
                srv_ms = float(resp.get("server_total_ms", 0.0))
                wire_ms = max(0.0, rtt_ms - srv_ms)
                e2e_ms = cap_age + ef.diff_ms + ef.compress_ms + rtt_ms
                rec = {
                    "seq": ef.seq,
                    "bytes": ef.wire_bytes,
                    "capture_age_ms": round(cap_age, 2),
                    "mac_enc_ms": round(ef.diff_ms + ef.compress_ms, 2),
                    "wire_ms": round(wire_ms, 2),
                    "gpu_vision_ms": float(resp.get("vision_ms", 0.0)),
                    "gpu_ttft_ms": float(resp.get("ttft_ms", 0.0)),
                    "gpu_llm_ms": float(resp.get("llm_ms", 0.0)),
                    "e2e_ms": round(e2e_ms, 2),
                    "text": resp.get("text", ""),
                }
                (inf_recs if do_infer else vis_recs).append(rec)
                tag = "INFER" if do_infer else "PERC "
                txt = f" | sage: {rec['text']!r}" if do_infer else ""
                print(
                    f"[{tag} #{rec['seq']:04d}] {rec['bytes']/1024:5.1f}KB "
                    f"cap={rec['capture_age_ms']:4.1f}ms enc={rec['mac_enc_ms']:4.2f}ms "
                    f"wire={rec['wire_ms']:5.1f}ms vis={rec['gpu_vision_ms']:4.2f}ms "
                    f"ttft={rec['gpu_ttft_ms']:5.1f}ms llm={rec['gpu_llm_ms']:5.1f}ms "
                    f"e2e={rec['e2e_ms']:5.1f}ms{txt}",
                    flush=True,
                )
                idx += 1
                if args.frames > 0 and idx >= args.frames:
                    stop_flag.set()
                    cap_lib.fv_stream_stop()
                    break
            if ws is not None:
                await ws.close()
        result_box["summary"] = {
            "transport": used_transport,
            "captured": pipe.captured,
            "dropped": pipe.dropped,
            "idle": pipe.idle,
            "perception_e2e_ms": _stats([r["e2e_ms"] for r in vis_recs[1:]]),
            "infer_e2e_ms": _stats([r["e2e_ms"] for r in inf_recs[1:]]),
            "sample_outputs": [r["text"] for r in inf_recs[:5]],
        }

    worker = threading.Thread(target=lambda: asyncio.run(_worker()), daemon=True)
    worker.start()
    rc = cap_lib.fv_stream_run(float(args.seconds), args.width, args.height, args.fps, 1, cb)
    stop_flag.set()
    worker.join(timeout=5.0)
    result_box["capture_rc"] = rc
    return result_box


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="GPU endpoint base URL (e.g. https://...)")
    ap.add_argument("--key-file", default="", help="Path to 0600 bearer key file")
    ap.add_argument("--mode", choices=["bench-transport", "bench-e2e", "live"], default="bench-e2e")
    ap.add_argument("--source", choices=["synthetic", "live"], default="synthetic")
    ap.add_argument("--transport", choices=["auto", "ws", "http"], default="auto")
    ap.add_argument("--http-path", default="/v1/skydive/packet")
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=364)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--infer-every", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=6)
    ap.add_argument("--hud", action="store_true")
    args = ap.parse_args()

    api_key = Path(args.key_file).read_text().strip() if args.key_file else ""
    if args.mode == "bench-transport":
        out = asyncio.run(bench_transport(args.url, api_key, n=25))
    elif args.mode == "live" or args.source == "live":
        out = run_live_main_thread(args, api_key)
    else:
        out = asyncio.run(
            run_e2e(
                base_url=args.url,
                api_key=api_key,
                source=args.source,
                width=args.width,
                height=args.height,
                frames=args.frames,
                fps=args.fps,
                infer_every=args.infer_every,
                max_tokens=args.max_tokens,
                transport=args.transport,
                http_path=args.http_path,
                live_hud=args.hud,
            )
        )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
