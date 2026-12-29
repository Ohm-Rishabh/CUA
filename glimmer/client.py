"""Mac live client for Muse Glimmer 1.5 (continuous 1280x800 ScreenCaptureKit -> Mumbai H100).

Modes:
  --mode ask       : Streams live 1280x800 screen deltas continuously in the background while
                     giving you an interactive prompt to ask Muse Glimmer 1.5 anything about
                     your screen (press Enter for an instant description, /effort low|medium).
  --mode read      : Continuously watches your screen and prints Muse Glimmer 1.5's description
                     whenever the screen visibly changes (idle = 0 bytes, no spam).
  --mode bench-e2e : Automated end-to-end verification (ping RTT, desktop fixture understanding,
                     and native 1280x800 IOSurface delta streaming).
"""
from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime
import http.client
import json
import math
from pathlib import Path
import shlex
import signal
import socket
import struct
import subprocess as sp
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from glimmer.agent import ClosedLoopAgent
from glimmer.executor import ActionExecutor, NativeMacActuator
from glimmer.writer import WriterHarness
from glimmer.isa import Action, format_dry_run, map_norm_to_points
from glimmer.mux import MuxBridge
from glimmer.telemetry import MacTelemetryProbe, compute_aspect_exact_size
from glimmer.wire import (
    DeltaEncoder,
    HybridDeltaEncoder,
    JpegEncoder,
    MultiClusterDeltaEncoder,
    pack_infer,
    pack_ping,
)

LIVE_CB = C.CFUNCTYPE(None, C.POINTER(C.c_uint8), C.c_int, C.c_int, C.c_int, C.c_double, C.c_int)
LEN = struct.Struct("!I")
REQ_HDR = struct.Struct("!BI")  # kind(u8: 0=packet, 1=stream), payload_len(u32)

# Runs inside the GPU instance over persistent SSH stdio -> 127.0.0.1:8001 (glimmer.server).
# Supports both unary /v1/glimmer/packet (kind=0) and line-streamed NDJSON /v1/glimmer/stream (kind=1).
REMOTE_BRIDGE = r"""
import http.client, socket, struct, sys
LEN = struct.Struct("!I")
REQ = struct.Struct("!BI")
def read_exact(src, n):
    out = bytearray()
    while len(out) < n:
        c = src.read(n - len(out))
        if not c:
            raise EOFError()
        out.extend(c)
    return bytes(out)

conn = http.client.HTTPConnection("127.0.0.1", 8001, timeout=180)
conn.connect()
if conn.sock:
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

src, dst = sys.stdin.buffer, sys.stdout.buffer
hdr = {"Content-Type": "application/octet-stream", "Connection": "keep-alive"}
while True:
    try:
        kind, n = REQ.unpack(read_exact(src, REQ.size))
        pkt = read_exact(src, n)
    except EOFError:
        break
    if kind == 0:
        conn.request("POST", "/v1/glimmer/packet", body=pkt, headers=hdr)
        r = conn.getresponse()
        body = r.read()
        dst.write(LEN.pack(len(body)) + body)
        dst.flush()
    else:
        conn.request("POST", "/v1/glimmer/stream", body=pkt, headers=hdr)
        r = conn.getresponse()
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            dst.write(LEN.pack(len(line)) + line)
            dst.flush()
        dst.write(LEN.pack(0))
        dst.flush()
"""


class LocalHTTPBridge:
    """Direct localhost HTTP/1.1 keep-alive bridge (supports unary + NDJSON streaming)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8001):
        self.conn = http.client.HTTPConnection(host, port, timeout=180)
        self.conn.connect()
        if self.conn.sock:
            self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lock = threading.Lock()

    def send(self, packet: bytes) -> dict[str, Any]:
        with self._lock:
            self.conn.request(
                "POST",
                "/v1/glimmer/packet",
                body=packet,
                headers={"Content-Type": "application/octet-stream", "Connection": "keep-alive"},
            )
            r = self.conn.getresponse()
            return json.loads(r.read())

    def send_stream(self, packet: bytes):
        with self._lock:
            self.conn.request(
                "POST",
                "/v1/glimmer/stream",
                body=packet,
                headers={"Content-Type": "application/octet-stream", "Connection": "keep-alive"},
            )
            r = self.conn.getresponse()
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if line:
                    yield json.loads(line)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


class PersistentSSHBridge:
    """Single long-lived `lor compute instance ssh` binary stdio pipe to GPU glimmer.server."""

    def __init__(self, gpu_instance_id: str):
        self.gpu_instance_id = gpu_instance_id
        cmd = [
            "lor", "compute", "instance", "ssh", gpu_instance_id, "--",
            "python -u -c " + shlex.quote(REMOTE_BRIDGE),
        ]
        self.proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE, bufsize=0)
        assert self.proc.stdin and self.proc.stdout
        self._lock = threading.Lock()

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                err = self.proc.stderr.read().decode(errors="replace") if self.proc.stderr else ""
                raise EOFError(f"SSH bridge closed (rc={self.proc.poll()}): {err[-400:]}")
            buf.extend(chunk)
        return bytes(buf)

    def send(self, packet: bytes) -> dict[str, Any]:
        with self._lock:
            assert self.proc.stdin
            self.proc.stdin.write(REQ_HDR.pack(0, len(packet)) + packet)
            self.proc.stdin.flush()
            (n,) = LEN.unpack(self._read_exact(4))
            return json.loads(self._read_exact(n))

    def send_stream(self, packet: bytes):
        with self._lock:
            assert self.proc.stdin
            self.proc.stdin.write(REQ_HDR.pack(1, len(packet)) + packet)
            self.proc.stdin.flush()
            while True:
                (n,) = LEN.unpack(self._read_exact(4))
                if n == 0:
                    break
                yield json.loads(self._read_exact(n))

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class LatestFrameBuffer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._last_seen: np.ndarray | None = None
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
            self._last_seen = frame
            self.captured += 1
            self._event.set()

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._last_seen

    def pop(self, timeout: float = 0.1) -> tuple[np.ndarray, float, int] | None:
        if not self._event.wait(timeout):
            return None
        with self._lock:
            item = self._latest
            self._latest = None
            self._event.clear()
            return item


def _get_macos_logical_display() -> tuple[float, float]:
    """Query macOS main display logical CGEvent points (e.g. 1728x1117); fallback on non-macOS."""
    if sys.platform != "darwin":
        return 1728.0, 1117.0
    try:
        cg = C.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGMainDisplayID.restype = C.c_uint32
        cg.CGDisplayPixelsWide.argtypes = [C.c_uint32]
        cg.CGDisplayPixelsWide.restype = C.c_size_t
        cg.CGDisplayPixelsHigh.argtypes = [C.c_uint32]
        cg.CGDisplayPixelsHigh.restype = C.c_size_t
        did = cg.CGMainDisplayID()
        w = float(cg.CGDisplayPixelsWide(did))
        h = float(cg.CGDisplayPixelsHigh(did))
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1728.0, 1117.0


def _load_capture_dylib():
    root = Path(__file__).resolve().parent.parent
    for p in (Path(__file__).resolve().parent / "capture.dylib", root / "live" / "capture.dylib"):
        if p.is_file():
            lib = C.CDLL(str(p))
            lib.fv_preflight_access.argtypes = []
            lib.fv_preflight_access.restype = C.c_int
            lib.fv_stream_run.argtypes = [C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
            lib.fv_stream_run.restype = C.c_int
            lib.fv_stream_synth.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
            lib.fv_stream_synth.restype = C.c_int
            lib.fv_stream_stop.argtypes = []
            lib.fv_stream_stop.restype = None
            return lib
    return None


def _image_to_bgra(path: Path, width: int, height: int) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype=np.uint8)
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]
    bgra[:, :, 1] = rgb[:, :, 1]
    bgra[:, :, 2] = rgb[:, :, 0]
    bgra[:, :, 3] = 255
    return bgra


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "min": round(float(a.min()), 2),
        "p50": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }


def _format_metrics(resp: dict[str, Any], wire_ms: float, enc_ms: float = 0.0, kb: float = 0.0) -> str:
    parts = []
    if resp.get("view_kind"):
        parts.append(f"{resp['view_kind']}:{resp.get('view_size','')}")
    if kb > 0:
        parts.append(f"{kb:5.1f} KB")
    if enc_ms > 0:
        parts.append(f"enc {enc_ms:.1f}ms")
    if resp.get("prompt_tokens"):
        parts.append(f"in {resp['prompt_tokens']}tok")
    if resp.get("ttft_ms"):
        parts.append(f"ttft {resp['ttft_ms']:.0f}ms")
    if resp.get("decode_tok_s"):
        parts.append(f"{resp['decode_tok_s']:.0f} tok/s")
    if resp.get("llm_ms") is not None:
        parts.append(f"llm {resp['llm_ms']:.0f}ms")
    parts.append(f"wire {wire_ms:.0f}ms")
    return " | ".join(parts)


def _make_encoder(args: argparse.Namespace):
    pipe = getattr(args, "pipeline", "optimized")
    codec = getattr(args, "codec", "auto")
    q = getattr(args, "jpeg_quality", 82)
    if codec == "delta":
        return DeltaEncoder(tile=32, key_interval=120)
    if codec == "jpeg" or (codec == "auto" and pipe == "current"):
        return JpegEncoder(quality=q)
    return MultiClusterDeltaEncoder(quality=q, tile=32, pad=16, max_clusters=3, full_threshold=0.45, key_interval=120)


def _encode_frame(enc, frame: np.ndarray, **kw):
    if isinstance(enc, JpegEncoder):
        kw.pop("force_key", None)
        kw.pop("pipeline", None)
        kw.pop("telemetry", None)
    elif isinstance(enc, DeltaEncoder):
        kw.pop("pipeline", None)
        kw.pop("telemetry", None)
    elif isinstance(enc, HybridDeltaEncoder):
        kw.pop("telemetry", None)
    return enc.encode(frame, **kw)


def run_bench_e2e(bridge: Any, args: argparse.Namespace) -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    enc = _make_encoder(args)

    # 1. Ping RTT
    pings = []
    for i in range(10):
        t0 = time.perf_counter_ns()
        r = bridge.send(pack_ping(i + 1))
        t1 = time.perf_counter_ns()
        if not r.get("ok"):
            raise RuntimeError(f"Ping failed: {r}")
        if i >= 2:
            pings.append((t1 - t0) / 1e6)

    # 2. Native 1280x800 IOSurface delta streaming benchmark (10 frames)
    cap_lib = _load_capture_dylib()
    delta_bytes, enc_times, dec_times, wire_times = [], [], [], []
    if cap_lib is not None:
        buf = LatestFrameBuffer(args.width, args.height)
        cb = LIVE_CB(buf.on_native)
        th = threading.Thread(target=lambda: cap_lib.fv_stream_synth(12, args.width, args.height, 30, cb), daemon=True)
        th.start()
        idx = 0
        while th.is_alive() or buf._latest is not None:
            item = buf.pop(0.1)
            if item is None:
                continue
            fr, _age, tcap = item
            ef = _encode_frame(enc, fr, t_capture_ns=tcap, force_key=(idx == 0), infer_after=False, skip_unchanged=True)
            if ef is None:
                continue
            t0 = time.perf_counter_ns()
            r = bridge.send(ef.packet)
            rtt = (time.perf_counter_ns() - t0) / 1e6
            if not r.get("ok"):
                raise RuntimeError(f"Frame error: {r}")
            if idx >= 1:
                delta_bytes.append(ef.wire_bytes)
                enc_times.append(ef.diff_ms + ef.compress_ms)
                dec_times.append(float(r.get("decode_ms", 0.0)))
                wire_times.append(max(0.0, rtt - float(r.get("server_total_ms", 0.0))))
            idx += 1
        th.join(timeout=3.0)
        source_kind = "native_macos_iosurface"
    else:
        base = np.full((args.height, args.width, 4), 240, dtype=np.uint8)
        base[:32] = [40, 48, 56, 255]
        for idx in range(10):
            f = base.copy()
            x, y = (idx * 37) % (args.width - 64), 64 + (idx * 23) % (args.height - 128)
            f[y : y + 48, x : x + 48] = [(idx * 53) % 256, 120, 200, 255]
            ef = _encode_frame(enc, f, force_key=(idx == 0), infer_after=False, skip_unchanged=True)
            if ef is None:
                continue
            t0 = time.perf_counter_ns()
            r = bridge.send(ef.packet)
            rtt = (time.perf_counter_ns() - t0) / 1e6
            if not r.get("ok"):
                raise RuntimeError(f"Frame error: {r}")
            if idx >= 1:
                delta_bytes.append(ef.wire_bytes)
                enc_times.append(ef.diff_ms + ef.compress_ms)
                dec_times.append(float(r.get("decode_ms", 0.0)))
                wire_times.append(max(0.0, rtt - float(r.get("server_total_ms", 0.0))))
        source_kind = "numpy_synthetic"

    # 3. Real desktop screen understanding tests (read + interactive ask)
    qa_results = []
    test_cases = [
        ("fixtures/00.png", "", "describe_screen"),
        ("fixtures/00.png", "Which project row is highlighted in light blue, and who is its owner?", "ask_highlighted_row"),
        ("fixtures/01.png", "List the column headers and tell me which row is highlighted now.", "ask_second_screen"),
    ]
    enc.reset()
    for i, (rel, prompt, label) in enumerate(test_cases):
        p = root / rel
        if not p.is_file():
            continue
        bgra = _image_to_bgra(p, args.width, args.height)
        if i == 1:
            # Test zero-upload OP_INFER against the already-uploaded frame!
            t0 = time.perf_counter_ns()
            r = bridge.send(
                pack_infer(
                    seq=enc.seq + 100 + i,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.effort,
                )
            )
            rtt = (time.perf_counter_ns() - t0) / 1e6
            kb, enc_ms = 0.0, 0.0
        else:
            ef = _encode_frame(
                enc,
                bgra,
                force_key=(i == 0),
                infer_after=True,
                prompt=prompt,
                max_tokens=args.max_tokens,
                reasoning_effort=args.effort,
                skip_unchanged=False,
            )
            assert ef is not None
            t0 = time.perf_counter_ns()
            r = bridge.send(ef.packet)
            rtt = (time.perf_counter_ns() - t0) / 1e6
            kb, enc_ms = round(ef.wire_bytes / 1024, 1), round(ef.diff_ms + ef.compress_ms, 2)
        if not r.get("ok"):
            raise RuntimeError(f"QA {label} failed: {r}")
        qa_results.append(
            {
                "label": label,
                "image": rel,
                "prompt": prompt or "<default_describe>",
                "upload_kb": kb,
                "mac_enc_ms": enc_ms,
                "rtt_ms": round(rtt, 1),
                "wire_ms": round(max(0.0, rtt - float(r.get("server_total_ms", 0.0))), 1),
                "decode_ms": r.get("decode_ms"),
                "jpeg_ms": r.get("jpeg_ms"),
                "ttft_ms": r.get("ttft_ms"),
                "prefill_tok_s": r.get("prefill_tok_s"),
                "decode_tok_s": r.get("decode_tok_s"),
                "llm_ms": r.get("llm_ms"),
                "completion_tokens": r.get("completion_tokens"),
                "answer": r.get("text"),
                "reasoning_preview": (r.get("reasoning") or "")[:160],
            }
        )

    return {
        "model": "meta-models/Muse-Glimmer-1.5-30B (cuda-int4-text-vision)",
        "codec": getattr(args, "codec", "jpeg"),
        "size": f"{args.width}x{args.height}",
        "effort": args.effort,
        "source": source_kind,
        "diff_dylib_loaded": bool(getattr(enc, "diff_fn", False)),
        "ping_rtt_ms": _stats(pings),
        "delta_stream": {
            "bytes": _stats(delta_bytes),
            "mac_enc_ms": _stats(enc_times),
            "gpu_decode_ms": _stats(dec_times),
            "wire_ms": _stats(wire_times),
        },
        "visual_qa": qa_results,
    }


def run_live(bridge: Any, args: argparse.Namespace) -> None:
    cap_lib = _load_capture_dylib()
    if cap_lib is None:
        sys.exit("Missing live/capture.dylib. Compile live/capture.mm on macOS first.")

    disp_w, disp_h = _get_macos_logical_display()
    if getattr(args, "auto_aspect", True):
        exact_w, exact_h = compute_aspect_exact_size(args.height, disp_w, disp_h)
        if exact_w != args.width or exact_h != args.height:
            print(
                f"Aspect-exact calibration: {args.width}x{args.height} -> {exact_w}x{exact_h} "
                f"(matches native {disp_w:.0f}x{disp_h:.0f}, zero ScreenCaptureKit letterboxing!)",
                flush=True,
            )
            args.width, args.height = exact_w, exact_h

    print(
        f"\nSkydive · Muse Glimmer 1.5 ({args.width}x{args.height} @ up to {args.fps} FPS, "
        f"pipeline={args.pipeline}, effort={args.effort})",
        flush=True,
    )
    if not cap_lib.fv_preflight_access():
        print(
            "\n[!] macOS Screen Recording permission is not granted to Terminal yet.\n"
            "    Enable Terminal in System Settings -> Privacy & Security -> Screen & System Audio Recording,\n"
            "    then quit & reopen Terminal and run Skydive Glimmer.command again.\n",
            flush=True,
        )

    buf = LatestFrameBuffer(args.width, args.height)
    cb = LIVE_CB(buf.on_native)
    stop_ev = threading.Event()
    effort_box = [args.effort]
    auto_read = [args.mode == "read"]
    log_path = Path(args.log_jsonl)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_sigint(_sig, _frame):
        print("\nStopping live stream...", flush=True)
        stop_ev.set()
        cap_lib.fv_stream_stop()

    signal.signal(signal.SIGINT, _on_sigint)

    enc = _make_encoder(args)
    tele_probe = MacTelemetryProbe()
    has_uploaded = threading.Event()
    use_mux_nonblocking = isinstance(bridge, MuxBridge)

    def _stream_worker():
        idx = 0
        # In agent mode, ClosedLoopAgent uploads each turn's settled frame directly on CH1,
        # while 30 FPS capture stays purely local for settle detection & pre-click pixel guards
        # (prevents CH0 from flooding the shared SSH pipe and causing multi-second backlogs!).
        if args.mode == "agent":
            while not stop_ev.is_set():
                if buf.latest_frame() is not None:
                    has_uploaded.set()
                    break
                time.sleep(0.03)
            return
        with log_path.open("a", encoding="utf-8") as logf:
            while not stop_ev.is_set():
                item = buf.pop(0.1)
                if item is None:
                    continue
                frame, _age, tcap = item
                do_infer = auto_read[0]
                tele_hdr = tele_probe.sample().to_header() if do_infer else ""
                ef = _encode_frame(
                    enc,
                    frame,
                    t_capture_ns=tcap,
                    force_key=(idx == 0),
                    infer_after=do_infer,
                    prompt="",
                    max_tokens=args.max_tokens,
                    reasoning_effort=effort_box[0],
                    pipeline="delta" if args.pipeline == "optimized" else "full",
                    telemetry=tele_hdr,
                    skip_unchanged=True,
                )
                if ef is None:
                    continue
                # In ask/agent modes on MuxBridge, push frames non-blocking on CH0 so CH1 never blocks!
                if not do_infer and use_mux_nonblocking and idx > 0:
                    bridge.push_frame_nonblocking(ef.packet)
                    has_uploaded.set()
                    idx += 1
                    continue
                t0 = time.perf_counter_ns()
                try:
                    resp = bridge.send(ef.packet)
                except Exception as exc:
                    if not stop_ev.is_set():
                        print(f"\n[ERROR] stream interrupted: {exc}", flush=True)
                        stop_ev.set()
                        cap_lib.fv_stream_stop()
                    break
                rtt_ms = (time.perf_counter_ns() - t0) / 1e6
                has_uploaded.set()
                idx += 1
                if not resp.get("ok"):
                    print(f"[WARN] server error: {resp.get('error')}", flush=True)
                    continue
                if do_infer:
                    wire_ms = max(0.0, rtt_ms - float(resp.get("server_total_ms", 0.0)))
                    ts = datetime.now().strftime("%H:%M:%S")
                    m = _format_metrics(resp, wire_ms, ef.diff_ms + ef.compress_ms, ef.wire_bytes / 1024)
                    print(f"[{ts} | #{ef.seq:04d} | {m}]\n  {resp.get('text', '')}\n", flush=True)
                    logf.write(json.dumps({"ts": ts, "mode": "read", "seq": ef.seq, "text": resp.get("text", ""), "llm_ms": resp.get("llm_ms"), "wire_ms": round(wire_ms, 1)}) + "\n")
                    logf.flush()

    def _ask_worker():
        # Wait for first screen frame to land on the GPU
        has_uploaded.wait(timeout=15.0)
        print(
            "\nLive screen streaming active in background!\n"
            "Type any question about your screen and press Enter (empty Enter = describe screen,\n"
            "commands: /effort low|medium|high, /read to toggle auto-read, /quit to exit):\n",
            flush=True,
        )
        req_seq = 100000
        with log_path.open("a", encoding="utf-8") as logf:
            while not stop_ev.is_set():
                try:
                    sys.stdout.write("glimmer> ")
                    sys.stdout.flush()
                    line = sys.stdin.readline()
                except Exception:
                    break
                if not line:
                    break
                q = line.strip()
                if q in ("/quit", "/exit", "quit", "exit"):
                    stop_ev.set()
                    cap_lib.fv_stream_stop()
                    break
                if q.startswith("/effort "):
                    val = q.split(None, 1)[1].strip()
                    if val in ("low", "medium", "high", "xhigh"):
                        effort_box[0] = val
                        print(f"  reasoning_effort -> {val}\n", flush=True)
                    else:
                        print("  Use: /effort low | medium | high | xhigh\n", flush=True)
                    continue
                if q == "/read":
                    auto_read[0] = not auto_read[0]
                    print(f"  continuous auto-read -> {'ON' if auto_read[0] else 'OFF'}\n", flush=True)
                    continue

                req_seq += 1
                t0 = time.perf_counter_ns()
                tele = tele_probe.sample()
                try:
                    resp = bridge.send(
                        pack_infer(
                            seq=req_seq,
                            prompt=q,
                            max_tokens=args.max_tokens,
                            reasoning_effort=effort_box[0],
                            telemetry=tele.to_header(),
                        )
                    )
                except Exception as exc:
                    print(f"  [ERROR] {exc}\n", flush=True)
                    continue
                rtt_ms = (time.perf_counter_ns() - t0) / 1e6
                if not resp.get("ok"):
                    print(f"  [ERROR] {resp.get('error')}\n", flush=True)
                    continue
                wire_ms = max(0.0, rtt_ms - float(resp.get("server_total_ms", 0.0)))
                m = _format_metrics(resp, wire_ms)
                print(f"  [{m}]\n  {resp.get('text', '')}\n", flush=True)
                logf.write(json.dumps({"ts": datetime.now().strftime("%H:%M:%S"), "mode": "ask", "prompt": q, "text": resp.get("text", ""), "llm_ms": resp.get("llm_ms"), "wire_ms": round(wire_ms, 1)}) + "\n")
                logf.flush()

    def _agent_worker():
        disp_w, disp_h = _get_macos_logical_display()
        has_uploaded.wait(timeout=15.0)
        exec_mode = getattr(args, "exec_mode", "dry-run")

        if exec_mode == "dry-run":
            print(
                f"\nRISC-v2 Streaming Agent (DRY-RUN — no clicks/keys; display={disp_w:.0f}x{disp_h:.0f} pt)\n"
                "Type a task (or multiple tasks separated by ' && '; /effort low|medium, /quit):\n",
                flush=True,
            )
            actuator: Any = None
        else:
            actuator = NativeMacActuator()
            if not actuator.has_accessibility():
                print(
                    "\n[!] macOS Accessibility permission is NOT granted to Terminal yet.\n"
                    "    Enable Terminal under System Settings -> Privacy & Security -> Accessibility,\n"
                    "    then reopen Terminal to execute live clicks/keys.\n",
                    flush=True,
                )
            actuator.start_watchdog()
            print(
                f"\nRISC-v2 Closed-Loop Agent (mode={exec_mode.upper()}, display={disp_w:.0f}x{disp_h:.0f} pt)\n"
                "Safety: Esc or moving/clicking your mouse aborts immediately; Send/Delete/Pay/Submit ALWAYS confirm.\n"
                "Type a task (or multiple tasks separated by ' && '; /effort low|medium, /quit):\n",
                flush=True,
            )

        def _confirm_safety(reason: str) -> bool:
            sys.stdout.write(f"\n  [!] {reason} [y/N]: ")
            sys.stdout.flush()
            ans = sys.stdin.readline().strip().lower()
            return ans in ("y", "yes")

        def _confirm_batch(actions: list[Action]) -> str:
            sys.stdout.write("  Execute batch? [Enter=run / s=skip / q=stop]: ")
            sys.stdout.flush()
            ans = sys.stdin.readline().strip().lower()
            if ans in ("q", "quit", "stop"):
                return "stop"
            if ans in ("s", "skip"):
                return "skip"
            return "run"

        def _ask_user(msg: str) -> str:
            sys.stdout.write(f"\n  [AGENT ASKS] {msg}\n  your reply> ")
            sys.stdout.flush()
            return sys.stdin.readline().strip()

        def _get_live_frame() -> np.ndarray | None:
            return buf.latest_frame()

        initial_task = (getattr(args, "task", "") or "").strip()
        try:
            while not stop_ev.is_set():
                if initial_task:
                    raw_line = initial_task
                    initial_task = ""
                    print(f"agent({exec_mode})> {raw_line}", flush=True)
                else:
                    try:
                        sys.stdout.write(f"agent({exec_mode})> ")
                        sys.stdout.flush()
                        line = sys.stdin.readline()
                    except Exception:
                        break
                    if not line:
                        break
                    raw_line = line.strip()
                if not raw_line:
                    continue
                if raw_line in ("/quit", "/exit", "quit", "exit"):
                    stop_ev.set()
                    cap_lib.fv_stream_stop()
                    break
                if raw_line.startswith("/effort "):
                    val = raw_line.split(None, 1)[1].strip()
                    if val in ("low", "medium", "high", "xhigh"):
                        effort_box[0] = val
                        print(f"  reasoning_effort -> {val}\n", flush=True)
                    continue

                tasks = [t.strip() for t in raw_line.split(" && ") if t.strip()]
                writer = WriterHarness(hook_cmd=getattr(args, "writer_hook", ""))
                if exec_mode == "dry-run":
                    from glimmer.executor import MockActuator
                    ex = ActionExecutor(MockActuator(), disp_w, disp_h, confirm_cb=_confirm_safety, telemetry_probe=tele_probe, writer=writer)
                else:
                    ex = ActionExecutor(actuator, disp_w, disp_h, confirm_cb=_confirm_safety, telemetry_probe=tele_probe, writer=writer)

                agent = ClosedLoopAgent(
                    bridge=bridge,
                    executor=ex,
                    get_frame=_get_live_frame,
                    exec_mode=exec_mode,
                    base_effort=effort_box[0],
                    adaptive_effort=True,
                    max_turns=int(getattr(args, "max_turns", 15)),
                    max_tokens=args.max_tokens,
                    confirm_batch_cb=_confirm_batch if exec_mode == "confirm" else None,
                    ask_user_cb=_ask_user,
                    telemetry_probe=tele_probe,
                )
                results = agent.run_tasks(tasks)
                with log_path.open("a", encoding="utf-8") as logf:
                    for r in results:
                        logf.write(json.dumps({"ts": datetime.now().strftime("%H:%M:%S"), "mode": f"agent_{exec_mode}", "goal": r.goal, "status": r.status, "message": r.message, "turns": r.turns, "actions": r.total_actions}) + "\n")
                        logf.flush()
        finally:
            if actuator is not None:
                actuator.release_modifiers()
                actuator.stop_watchdog()

    st = threading.Thread(target=_stream_worker, daemon=True)
    st.start()
    ask_t = None
    if args.mode == "ask":
        ask_t = threading.Thread(target=_ask_worker, daemon=True)
        ask_t.start()
    elif args.mode == "agent":
        ask_t = threading.Thread(target=_agent_worker, daemon=True)
        ask_t.start()

    rc = cap_lib.fv_stream_run(float(args.seconds), args.width, args.height, args.fps, 1, cb)
    stop_ev.set()
    st.join(timeout=4.0)
    if ask_t is not None:
        ask_t.join(timeout=2.0)
    if rc == 2:
        print(
            "\nScreenCaptureKit returned code 2 (Screen Recording permission needed for Terminal).\n"
            "Enable Terminal in System Settings -> Privacy & Security -> Screen & System Audio Recording, then reopen.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Skydive Muse Glimmer 1.5 live Mac client")
    ap.add_argument("--gpu-instance-id", default="", help="Running Mumbai H100 GPU instance UUID")
    ap.add_argument("--local-port", type=int, default=0, help="Connect directly to 127.0.0.1:<port> (for mock/local tests)")
    ap.add_argument("--mode", choices=["ask", "read", "agent", "bench-e2e"], default="ask")
    ap.add_argument("--exec-mode", choices=["dry-run", "confirm", "auto"], default="confirm",
                    help="Agent execution mode: dry-run (log only), confirm (approve each batch), auto (streaming live execution)")
    ap.add_argument("--max-turns", type=int, default=15, help="Max closed-loop turns per task")
    ap.add_argument("--writer-hook", default="", help="Optional external writer/formatter shell command for the `write` opcode (JSON stdin -> JSON/Markdown stdout)")
    ap.add_argument("--task", default="", help="Initial task(s) for --mode agent (use ' && ' for multi-task queue)")
    ap.add_argument("--pipeline", choices=["current", "optimized"], default="optimized",
                    help="current = full-frame JPEG stateless; optimized = hybrid dirty-crop JPEG + delta-ROI perception + bounded KV")
    ap.add_argument("--width", type=int, default=928)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--no-auto-aspect", dest="auto_aspect", action="store_false", default=True,
                    help="Disable automatic aspect-ratio matching to native macOS display")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--codec", choices=["auto", "jpeg", "delta"], default="auto")
    ap.add_argument("--jpeg-quality", type=int, default=82)
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="low")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--log-jsonl", default=str(Path(__file__).resolve().parent / ".run" / "glimmer_feed.jsonl"))
    args = ap.parse_args()

    if args.local_port:
        bridge: Any = MuxBridge.connect_local(args.local_port)
    elif args.gpu_instance_id:
        print(f"Connecting dual-channel mux stream to Muse Glimmer 1.5 GPU ({args.gpu_instance_id})...", flush=True)
        bridge = MuxBridge.connect_ssh(args.gpu_instance_id)
    else:
        sys.exit("Pass --gpu-instance-id <uuid> or --local-port <port>.")

    try:
        ping = bridge.send(pack_ping(0))
        if not ping.get("ok"):
            raise RuntimeError(f"Gateway ping failed: {ping}")
        if args.mode == "bench-e2e":
            out = run_bench_e2e(bridge, args)
            print(json.dumps(out, indent=2), flush=True)
        else:
            run_live(bridge, args)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
