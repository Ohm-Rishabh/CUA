"""Continuous live macOS ScreenCaptureKit -> Mumbai H100 MiniCPMO (Sage-Interaction) screen reader.

Captures real hardware-scaled 560x364 BGRA frames via live/capture.dylib, computes NEON
incremental LZ4 deltas via live/wire.py, streams over ONE persistent `lor compute instance ssh`
binary stdio relay to live/server.py on the GPU, and prints live screen descriptions continuously.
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

from live.wire import DeltaEncoder, pack_ping

LIVE_CB = C.CFUNCTYPE(None, C.POINTER(C.c_uint8), C.c_int, C.c_int, C.c_int, C.c_double, C.c_int)
LEN = struct.Struct("!I")

# Runs inside the GPU instance over stdio; keeps one TCP_NODELAY HTTP/1.1 connection to live.server.
REMOTE_BRIDGE = r"""
import http.client, socket, struct, sys
LEN = struct.Struct("!I")
def read_exact(src, n):
    out = bytearray()
    while len(out) < n:
        c = src.read(n - len(out))
        if not c:
            raise EOFError()
        out.extend(c)
    return bytes(out)

conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=30)
conn.connect()
if conn.sock:
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

src, dst = sys.stdin.buffer, sys.stdout.buffer
hdr = {"Content-Type": "application/octet-stream", "Connection": "keep-alive"}
while True:
    try:
        (n,) = LEN.unpack(read_exact(src, 4))
        pkt = read_exact(src, n)
    except EOFError:
        break
    conn.request("POST", "/v1/skydive/packet", body=pkt, headers=hdr)
    r = conn.getresponse()
    body = r.read()
    dst.write(LEN.pack(len(body)) + body)
    dst.flush()
"""


class PersistentSSHBridge:
    """Single long-lived `lor compute instance ssh` binary stdio pipe to GPU live.server."""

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
            self.proc.stdin.write(LEN.pack(len(packet)) + packet)
            self.proc.stdin.flush()
            (n,) = LEN.unpack(self._read_exact(4))
            raw = self._read_exact(n)
            return json.loads(raw)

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

    def pop(self, timeout: float = 0.1) -> tuple[np.ndarray, float, int] | None:
        if not self._event.wait(timeout):
            return None
        with self._lock:
            item = self._latest
            self._latest = None
            self._event.clear()
            return item


def main() -> None:
    ap = argparse.ArgumentParser(description="Continuous live Mac screen reader powered by GPU Sage-Interaction (MiniCPMO)")
    ap.add_argument("--gpu-instance-id", required=True, help="Running Mumbai H100 GPU instance UUID")
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=364)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--min-interval-ms", type=float, default=0.0, help="Optional floor between inference emissions")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = run continuously until Ctrl-C")
    ap.add_argument("--log-jsonl", default=str(Path(__file__).resolve().parent / ".run" / "screen_feed.jsonl"))
    args = ap.parse_args()

    dylib_path = Path(__file__).resolve().parent / "capture.dylib"
    if not dylib_path.is_file():
        sys.exit(f"Missing {dylib_path}. Compile live/capture.mm first.")
    cap_lib = C.CDLL(str(dylib_path))
    cap_lib.fv_preflight_access.argtypes = []
    cap_lib.fv_preflight_access.restype = C.c_int
    cap_lib.fv_stream_run.argtypes = [C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, LIVE_CB]
    cap_lib.fv_stream_run.restype = C.c_int
    cap_lib.fv_stream_stop.argtypes = []
    cap_lib.fv_stream_stop.restype = None

    print("\nSkydive Live Screen Reader  ·  MiniCPMO (internlm/Sage-Interaction ONLY)", flush=True)
    print(f"GPU instance : {args.gpu_instance_id}", flush=True)
    print(f"Capture size : {args.width}x{args.height} @ up to {args.fps} FPS (hardware-scaled ScreenCaptureKit)", flush=True)
    if not cap_lib.fv_preflight_access():
        print(
            "\n[!] macOS Screen Recording permission is not yet granted to this app.\n"
            "    If prompted, click 'Open System Settings' -> enable Terminal under\n"
            "    Privacy & Security -> Screen & System Audio Recording, then reopen this launcher.\n",
            flush=True,
        )

    print("Connecting persistent binary stream to Mumbai H100...", flush=True)
    t_conn = time.perf_counter()
    bridge = PersistentSSHBridge(args.gpu_instance_id)
    ping = bridge.send(pack_ping(0))
    if not ping.get("ok"):
        bridge.close()
        sys.exit(f"Ping failed: {ping}")
    print(f"Connected in {time.perf_counter() - t_conn:.2f}s. Streaming live screen changes (Ctrl-C to stop)...\n", flush=True)

    log_path = Path(args.log_jsonl)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    buf = LatestFrameBuffer(args.width, args.height)
    cb = LIVE_CB(buf.on_native)
    stop_ev = threading.Event()

    def _on_sigint(_sig, _frame):
        print("\nStopping live screen stream...", flush=True)
        stop_ev.set()
        cap_lib.fv_stream_stop()

    signal.signal(signal.SIGINT, _on_sigint)

    def _worker():
        enc = DeltaEncoder(tile=32, key_interval=120)
        idx = 0
        last_emit = 0.0
        with log_path.open("a", encoding="utf-8") as logf:
            while not stop_ev.is_set():
                item = buf.pop(0.1)
                if item is None:
                    continue
                if args.min_interval_ms > 0:
                    now_m = time.monotonic() * 1000.0
                    if now_m - last_emit < args.min_interval_ms:
                        continue
                frame, cap_age, t_cap = item
                ef = enc.encode(
                    frame,
                    t_capture_ns=t_cap,
                    force_key=(idx == 0),
                    infer_after=True,
                    max_tokens=args.max_tokens,
                    skip_unchanged=True,
                )
                if ef is None:
                    continue
                t0 = time.perf_counter_ns()
                try:
                    resp = bridge.send(ef.packet)
                except Exception as exc:
                    if not stop_ev.is_set():
                        print(f"[ERROR] stream interrupted: {exc}", flush=True)
                        stop_ev.set()
                        cap_lib.fv_stream_stop()
                    break
                rtt_ms = (time.perf_counter_ns() - t0) / 1e6
                srv_ms = float(resp.get("server_total_ms", 0.0))
                wire_ms = max(0.0, rtt_ms - srv_ms)
                enc_ms = ef.diff_ms + ef.compress_ms
                vis_ms = float(resp.get("vision_ms", 0.0))
                ttft_ms = float(resp.get("ttft_ms", 0.0))
                llm_ms = float(resp.get("llm_ms", 0.0))
                text = str(resp.get("text", "")).strip()
                ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                print(
                    f"[{ts} | #{ef.seq:04d} | {ef.wire_bytes/1024:5.1f} KB | "
                    f"enc {enc_ms:4.1f}ms | vis {vis_ms:4.1f}ms | ttft {ttft_ms:4.1f}ms | "
                    f"llm {llm_ms:5.1f}ms | wire {wire_ms:5.0f}ms]\n  -> {text}\n",
                    flush=True,
                )
                rec = {
                    "ts": ts,
                    "seq": ef.seq,
                    "bytes": ef.wire_bytes,
                    "capture_age_ms": round(cap_age, 2),
                    "enc_ms": round(enc_ms, 2),
                    "wire_ms": round(wire_ms, 2),
                    "vision_ms": vis_ms,
                    "ttft_ms": ttft_ms,
                    "llm_ms": llm_ms,
                    "tokens": resp.get("tokens_out", 0),
                    "text": text,
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                last_emit = time.monotonic() * 1000.0
                idx += 1

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    rc = cap_lib.fv_stream_run(float(args.seconds), args.width, args.height, args.fps, 1, cb)
    stop_ev.set()
    th.join(timeout=5.0)
    bridge.close()
    if rc == 2:
        print(
            "\nScreenCaptureKit returned code 2 (permission denied or display unavailable).\n"
            "Enable Screen & System Audio Recording for Terminal in System Settings, quit & reopen Terminal, and run again.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)
    print(f"Done (captured={buf.captured}, dropped={buf.dropped}, idle={buf.idle}, rc={rc}).", flush=True)


if __name__ == "__main__":
    main()
