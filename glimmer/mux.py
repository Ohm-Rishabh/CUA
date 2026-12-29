"""M1 Dual-Channel Multiplexed Non-Blocking Transport (CH0 frames + CH1 streamed actions + ABORT).

Eliminates head-of-line blocking:
  - CH0 (CH_FRAME = 0): non-blocking 30 FPS multi-cluster delta frame uploads (drops stale queued
    frames automatically so the GPU framebuffer stays fresh EVEN while Muse Glimmer 1.5 is thinking!)
  - CH1 (CH_ACTION = 1): full-duplex SSE line-streamed RISC-v2 actions + instant MSG_ABORT cancel

Framed with 10-byte MUX_HDR = !BBII (channel:u8, msg_type:u8, req_id:u32, payload_len:u32) over ONE
persistent stdio pipe (works over `lor compute instance ssh` OR local subprocess for tests).
"""
from __future__ import annotations

import json
import queue
import shlex
import struct
import subprocess as sp
import sys
import threading
import time
from typing import Any, Iterator

CH_FRAME = 0
CH_ACTION = 1

MSG_REQ = 1
MSG_RESP = 2
MSG_STREAM_ITEM = 3
MSG_STREAM_END = 4
MSG_ABORT = 5
MSG_ABORT_ACK = 6

MUX_HDR = struct.Struct("!BBII")

# Remote multiplexed relay running inside the GPU pod over persistent SSH stdio.
# Uses two independent keep-alive HTTP connections (CH0 -> /v1/glimmer/packet, CH1 -> /v1/glimmer/stream)
# plus instant ABORT cancellation of any in-flight CH1 stream.
MUX_REMOTE_BRIDGE = r"""
import http.client, json, queue, socket, struct, sys, threading

CH_FRAME, CH_ACTION = 0, 1
MSG_REQ, MSG_RESP, MSG_STREAM_ITEM, MSG_STREAM_END, MSG_ABORT, MSG_ABORT_ACK = 1, 2, 3, 4, 5, 6
MUX_HDR = struct.Struct("!BBII")
PORT = __PORT__

def read_exact(src, n):
    out = bytearray()
    while len(out) < n:
        c = src.read(n - len(out))
        if not c:
            raise EOFError()
        out.extend(c)
    return bytes(out)

def open_conn():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    c.connect()
    if c.sock:
        c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return c

src, dst = sys.stdin.buffer, sys.stdout.buffer
write_lock = threading.Lock()
def send_frame(ch, mtype, req_id, payload=b""):
    with write_lock:
        dst.write(MUX_HDR.pack(ch, mtype, req_id, len(payload)) + payload)
        dst.flush()

ch0_q = queue.Queue()
ch1_q = queue.Queue()
abort_lock = threading.Lock()
abort_events = {}
active_conns = {}
stop_all = threading.Event()

def ch0_worker():
    conn = open_conn()
    hdr = {"Content-Type": "application/octet-stream", "Connection": "keep-alive"}
    while not stop_all.is_set():
        item = ch0_q.get()
        if item is None:
            break
        req_id, pkt = item
        try:
            conn.request("POST", "/v1/glimmer/packet", body=pkt, headers=hdr)
            r = conn.getresponse()
            body = r.read()
        except Exception as exc:
            try: conn.close()
            except Exception: pass
            conn = open_conn()
            body = json.dumps({"ok": False, "error": str(exc)}).encode()
        send_frame(CH_FRAME, MSG_RESP, req_id, body)

def ch1_worker():
    hdr = {"Content-Type": "application/octet-stream", "Connection": "close"}
    while not stop_all.is_set():
        item = ch1_q.get()
        if item is None:
            break
        req_id, pkt = item
        ev = threading.Event()
        conn = None
        try:
            conn = open_conn()
            with abort_lock:
                abort_events[req_id] = ev
                active_conns[req_id] = conn
            conn.request("POST", "/v1/glimmer/stream", body=pkt, headers=hdr)
            r = conn.getresponse()
            while not ev.is_set():
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                if ev.is_set():
                    break
                send_frame(CH_ACTION, MSG_STREAM_ITEM, req_id, line)
            if ev.is_set():
                send_frame(CH_ACTION, MSG_ABORT_ACK, req_id, b'{"type":"aborted","ok":true}')
            else:
                send_frame(CH_ACTION, MSG_STREAM_END, req_id, b"")
        except Exception as exc:
            if ev.is_set():
                send_frame(CH_ACTION, MSG_ABORT_ACK, req_id, b'{"type":"aborted","ok":true}')
            else:
                err = json.dumps({"type": "error", "ok": False, "error": str(exc)}).encode()
                send_frame(CH_ACTION, MSG_STREAM_ITEM, req_id, err)
                send_frame(CH_ACTION, MSG_STREAM_END, req_id, b"")
        finally:
            with abort_lock:
                abort_events.pop(req_id, None)
                active_conns.pop(req_id, None)
            if conn is not None:
                try: conn.close()
                except Exception: pass

t0 = threading.Thread(target=ch0_worker, daemon=True)
t1 = threading.Thread(target=ch1_worker, daemon=True)
t0.start(); t1.start()

try:
    while True:
        ch, mtype, req_id, n = MUX_HDR.unpack(read_exact(src, MUX_HDR.size))
        payload = read_exact(src, n) if n else b""
        if ch == CH_FRAME and mtype == MSG_REQ:
            ch0_q.put((req_id, payload))
        elif ch == CH_ACTION and mtype == MSG_REQ:
            ch1_q.put((req_id, payload))
        elif ch == CH_ACTION and mtype == MSG_ABORT:
            with abort_lock:
                ev = abort_events.get(req_id)
                c = active_conns.get(req_id)
                if ev:
                    ev.set()
                if c and c.sock:
                    try: c.sock.shutdown(socket.SHUT_RDWR)
                    except Exception: pass
except EOFError:
    pass
finally:
    stop_all.set()
    ch0_q.put(None); ch1_q.put(None)
"""


class MuxBridge:
    """Dual-channel non-blocking multiplexed client bridge (CH0 frames, CH1 streamed actions + ABORT)."""

    def __init__(self, proc: sp.Popen):
        self.proc = proc
        assert proc.stdin and proc.stdout
        self._stop = threading.Event()
        self._write_q: queue.Queue[bytes | None] = queue.Queue()
        self._seq_lock = threading.Lock()
        self._next_id = 0
        self._pending_ch0: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._pending_ch1: dict[int, queue.Queue[tuple[int, dict[str, Any] | None]]] = {}
        self._pend_lock = threading.Lock()
        self._error: str | None = None

        # Non-blocking latest-frame slot for continuous CH0 streaming
        self._latest_lock = threading.Lock()
        self._latest_pkt: bytes | None = None
        self._latest_ev = threading.Event()
        self.ch0_sent = 0
        self.ch0_acked = 0
        self.ch0_dropped = 0
        self.last_ch0_resp: dict[str, Any] | None = None

        self._wt = threading.Thread(target=self._writer_loop, daemon=True)
        self._rt = threading.Thread(target=self._reader_loop, daemon=True)
        self._ft = threading.Thread(target=self._ch0_pump_loop, daemon=True)
        self._wt.start()
        self._rt.start()
        self._ft.start()

    @classmethod
    def connect_ssh(cls, gpu_instance_id: str, remote_port: int = 8001) -> "MuxBridge":
        code = MUX_REMOTE_BRIDGE.replace("__PORT__", str(remote_port))
        cmd = ["lor", "compute", "instance", "ssh", gpu_instance_id, "--", "python -u -c " + shlex.quote(code)]
        return cls(sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE, bufsize=0))

    @classmethod
    def connect_local(cls, port: int = 8001) -> "MuxBridge":
        code = MUX_REMOTE_BRIDGE.replace("__PORT__", str(port))
        cmd = [sys.executable, "-u", "-c", code]
        return cls(sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE, bufsize=0))

    def _alloc_id(self) -> int:
        with self._seq_lock:
            self._next_id += 1
            return self._next_id

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout
        out = bytearray()
        while len(out) < n:
            c = self.proc.stdout.read(n - len(out))
            if not c:
                err = self.proc.stderr.read().decode(errors="replace") if self.proc.stderr else ""
                raise EOFError(f"MuxBridge closed (rc={self.proc.poll()}): {err[-300:]}")
            out.extend(c)
        return bytes(out)

    def _writer_loop(self) -> None:
        assert self.proc.stdin
        while not self._stop.is_set():
            blob = self._write_q.get()
            if blob is None:
                break
            try:
                self.proc.stdin.write(blob)
                self.proc.stdin.flush()
            except OSError as exc:
                self._error = str(exc)
                break

    def _reader_loop(self) -> None:
        try:
            while not self._stop.is_set():
                ch, mtype, req_id, n = MUX_HDR.unpack(self._read_exact(MUX_HDR.size))
                payload = self._read_exact(n) if n else b""
                if ch == CH_FRAME and mtype == MSG_RESP:
                    obj = json.loads(payload) if payload else {"ok": False}
                    with self._pend_lock:
                        q = self._pending_ch0.pop(req_id, None)
                    if q is not None:
                        q.put(obj)
                    else:
                        self.ch0_acked += 1
                        self.last_ch0_resp = obj
                elif ch == CH_ACTION:
                    with self._pend_lock:
                        q1 = self._pending_ch1.get(req_id)
                    if q1 is not None:
                        obj = json.loads(payload) if payload else None
                        q1.put((mtype, obj))
        except EOFError as exc:
            self._error = str(exc)
        finally:
            # Unblock any waiters
            with self._pend_lock:
                for q in self._pending_ch0.values():
                    q.put({"ok": False, "error": self._error or "closed"})
                for q1 in self._pending_ch1.values():
                    q1.put((MSG_STREAM_END, None))

    def _ch0_pump_loop(self) -> None:
        """Continuously drains latest CH0 frame onto the wire without ever blocking CH1."""
        while not self._stop.is_set():
            if not self._latest_ev.wait(0.05):
                continue
            with self._latest_lock:
                pkt = self._latest_pkt
                self._latest_pkt = None
                self._latest_ev.clear()
            if pkt is None:
                continue
            rid = self._alloc_id()
            self.ch0_sent += 1
            self._write_q.put(MUX_HDR.pack(CH_FRAME, MSG_REQ, rid, len(pkt)) + pkt)

    def push_frame_nonblocking(self, packet: bytes) -> None:
        """Queue freshest delta frame on CH0 immediately (drops superseded queued frame; never blocks)."""
        with self._latest_lock:
            if self._latest_pkt is not None:
                self.ch0_dropped += 1
            self._latest_pkt = packet
            self._latest_ev.set()

    def send(self, packet: bytes, timeout: float = 180.0) -> dict[str, Any]:
        """Send a synchronous CH0 packet (ping, frame, or unary infer) without blocking CH1."""
        rid = self._alloc_id()
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._pend_lock:
            self._pending_ch0[rid] = q
        self._write_q.put(MUX_HDR.pack(CH_FRAME, MSG_REQ, rid, len(packet)) + packet)
        return q.get(timeout=timeout)

    def start_stream(self, packet: bytes) -> tuple[int, Iterator[dict[str, Any]]]:
        """Start a streaming CH1 action request; returns (req_id, event_iterator) so caller can call abort(req_id)."""
        rid = self._alloc_id()
        q: queue.Queue[tuple[int, dict[str, Any] | None]] = queue.Queue()
        with self._pend_lock:
            self._pending_ch1[rid] = q
        self._write_q.put(MUX_HDR.pack(CH_ACTION, MSG_REQ, rid, len(packet)) + packet)

        def _iter() -> Iterator[dict[str, Any]]:
            try:
                while True:
                    mtype, obj = q.get(timeout=180.0)
                    if mtype == MSG_STREAM_ITEM and obj is not None:
                        yield obj
                    elif mtype == MSG_ABORT_ACK:
                        yield obj or {"type": "aborted", "ok": True}
                        break
                    elif mtype == MSG_STREAM_END:
                        break
            finally:
                with self._pend_lock:
                    self._pending_ch1.pop(rid, None)

        return rid, _iter()

    def send_stream(self, packet: bytes) -> Iterator[dict[str, Any]]:
        _, it = self.start_stream(packet)
        return it

    def abort(self, req_id: int) -> None:
        """Send immediate CH1 ABORT signal to cancel an in-flight action stream."""
        self._write_q.put(MUX_HDR.pack(CH_ACTION, MSG_ABORT, req_id, 0))

    def close(self) -> None:
        self._stop.set()
        self._write_q.put(None)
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
