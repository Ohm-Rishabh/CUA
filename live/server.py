"""Low-latency async binary WebSocket + HTTP keep-alive server for GPU Sage-Interaction."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import sys
import time
from typing import Any

from aiohttp import WSMsgType, web
import numpy as np

from live.wire import (
    DeltaDecoder,
    OP_AUDIO,
    OP_FRAME_AND_INFER,
    OP_FRAME_DELTA,
    OP_FRAME_KEY,
    OP_INFER,
    OP_PING,
)


class MockEngine:
    """CPU-only stand-in for local unit/loopback testing before renting a GPU."""

    def __init__(self, width: int = 560, height: int = 364):
        self.device = "CPU-Mock"
        self.model_name = "mock-sage-interaction"
        self.width = width
        self.height = height
        self.has_vision = False
        self.audio = np.zeros(32000, dtype=np.int16)
        self.audio_samples = 0

    def observe_bgra(self, bgra: np.ndarray) -> float:
        t0 = time.perf_counter_ns()
        if bgra.shape != (self.height, self.width, 4):
            raise ValueError(f"Expected {(self.height, self.width, 4)}, got {bgra.shape}")
        _ = int(bgra[0, 0, 0])
        self.has_vision = True
        return (time.perf_counter_ns() - t0) / 1e6

    def push_audio(self, pcm_bytes: bytes) -> int:
        chunk = np.frombuffer(pcm_bytes, dtype="<i2")
        n = len(chunk)
        if n >= len(self.audio):
            self.audio[:] = chunk[-len(self.audio) :]
        elif n > 0:
            self.audio[:-n] = self.audio[n:]
            self.audio[-n:] = chunk
        self.audio_samples = min(len(self.audio), self.audio_samples + n)
        return n

    def infer(self, max_tokens: int = 8, use_audio: bool = False, prompt: str = "") -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        if not self.has_vision:
            raise RuntimeError("No frame observed yet")
        ms = (time.perf_counter_ns() - t0) / 1e6
        return {
            "text": "OK",
            "tokens_out": 1,
            "audio_ms": 0.0,
            "ttft_ms": ms,
            "llm_ms": ms,
        }


class SessionState:
    def __init__(self, engine: Any):
        self.engine = engine
        self.decoder = DeltaDecoder()

    def handle_packet(self, data: bytes) -> dict[str, Any]:
        t_recv = time.perf_counter_ns()
        pkt = self.decoder.decode(data)
        resp: dict[str, Any] = {
            "ok": True,
            "op": pkt.op,
            "seq": pkt.seq,
            "t_capture_ns": pkt.t_capture_ns,
            "t_send_ns": pkt.t_send_ns,
            "t_server_recv_ns": t_recv,
            "bytes_in": len(data),
            "decode_ms": round(pkt.decode_ms, 3),
        }
        if pkt.op == OP_PING:
            resp["t_server_send_ns"] = time.perf_counter_ns()
            return resp

        if pkt.op == OP_AUDIO:
            n = self.engine.push_audio(pkt.audio_pcm or b"")
            resp["samples"] = n
            resp["t_server_send_ns"] = time.perf_counter_ns()
            return resp

        if pkt.op in (OP_FRAME_KEY, OP_FRAME_DELTA, OP_FRAME_AND_INFER):
            resp["changed"] = pkt.changed
            resp["n_rects"] = pkt.n_rects
            if pkt.changed or not self.engine.has_vision:
                vis_ms = self.engine.observe_bgra(pkt.frame)
            else:
                vis_ms = 0.0
            resp["vision_ms"] = round(vis_ms, 3)

        if pkt.op in (OP_INFER, OP_FRAME_AND_INFER):
            out = self.engine.infer(
                max_tokens=max(1, min(int(pkt.max_tokens), 64)),
                use_audio=pkt.use_audio,
                prompt=pkt.prompt,
            )
            resp.update(
                {
                    "text": out["text"],
                    "tokens_out": out["tokens_out"],
                    "audio_ms": round(out["audio_ms"], 3),
                    "ttft_ms": round(out["ttft_ms"], 3),
                    "llm_ms": round(out["llm_ms"], 3),
                }
            )

        resp["t_server_send_ns"] = time.perf_counter_ns()
        resp["server_total_ms"] = round((resp["t_server_send_ns"] - t_recv) / 1e6, 3)
        return resp


def _enable_tcp_nodelay(request: web.Request) -> None:
    transport = request.transport
    if transport is not None:
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


def build_app(engine: Any) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)
    # Single worker thread owns the CUDA context and static buffers serially.
    gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sage-gpu")
    http_session = SessionState(engine)

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "device": engine.device,
                "model": engine.model_name,
                "width": engine.width,
                "height": engine.height,
            }
        )

    async def models(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": engine.model_name,
                        "object": "model",
                        "device": engine.device,
                        "width": engine.width,
                        "height": engine.height,
                    }
                ],
            }
        )

    async def post_packet(request: web.Request) -> web.Response:
        _enable_tcp_nodelay(request)
        data = await request.read()
        loop = asyncio.get_running_loop()
        try:
            resp = await loop.run_in_executor(gpu_exec, http_session.handle_packet, data)
            return web.json_response(resp)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        _enable_tcp_nodelay(request)
        ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024, compress=False, heartbeat=20.0)
        await ws.prepare(request)
        sess = SessionState(engine)
        loop = asyncio.get_running_loop()
        await ws.send_str(
            json.dumps(
                {
                    "ok": True,
                    "type": "ready",
                    "device": engine.device,
                    "model": engine.model_name,
                    "width": engine.width,
                    "height": engine.height,
                },
                separators=(",", ":"),
            )
        )
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                try:
                    resp = await loop.run_in_executor(gpu_exec, sess.handle_packet, msg.data)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                await ws.send_str(json.dumps(resp, separators=(",", ":")))
            elif msg.type == WSMsgType.TEXT:
                if msg.data == "reset":
                    sess.decoder.reset()
                    await ws.send_str('{"ok":true,"type":"reset"}')
            elif msg.type == WSMsgType.ERROR:
                break
        return ws

    async def on_cleanup(_app: web.Application) -> None:
        gpu_exec.shutdown(wait=False)

    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/healthz", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/skydive/packet", post_packet)
    app.router.add_post("/v1/chat/completions", post_packet)  # Fallback if proxy restricts paths
    app.router.add_get("/v1/skydive/ws", ws_handler)
    app.router.add_get("/ws", ws_handler)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=364)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--max-gen", type=int, default=16)
    args = ap.parse_args()

    if args.mock:
        engine: Any = MockEngine(args.width, args.height)
    else:
        from live.sage_engine import SageLiveEngine

        engine = SageLiveEngine(width=args.width, height=args.height, max_gen=args.max_gen)

    print(
        f"SKYDIVE_SERVER_READY host={args.host} port={args.port} "
        f"device={engine.device} size={engine.width}x{engine.height}",
        flush=True,
    )
    app = build_app(engine)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
