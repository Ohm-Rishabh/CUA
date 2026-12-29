"""GPU-side gateway for Muse Glimmer 1.5 supporting BOTH pipelines side-by-side:

  1. current   (pipeline="full")  : full-frame direct JPEG, stateless single-turn inference
  2. optimized (pipeline="delta") : hybrid JPEG dirty-crop comms (~2-15 KB) + delta-only visual
                                    inference (5-10x fewer visual tokens on partial updates) +
                                    strictly bounded rolling screen memory (zero KV growth)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
import io
import json
import socket
import time
from typing import Any

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
import numpy as np
from PIL import Image

from glimmer.isa import AGENT_SYSTEM_PROMPT, Action, LineStreamParser, ParseError
from glimmer.wire import (
    DeltaDecoder,
    OP_CLUSTER_AND_INFER,
    OP_CLUSTER_FRAME,
    OP_FRAME_AND_INFER,
    OP_FRAME_DELTA,
    OP_FRAME_KEY,
    OP_HYBRID_AND_INFER,
    OP_HYBRID_FRAME,
    OP_INFER,
    OP_JPEG_AND_INFER,
    OP_JPEG_FRAME,
    OP_PING,
)

DEFAULT_SYSTEM = (
    "You are watching a live macOS desktop screen. Be concise, accurate, and grounded ONLY in "
    "what is actually visible on screen. Never invent text or UI elements you cannot clearly read."
)
DEFAULT_READ_PROMPT = (
    "Briefly describe what is currently visible on this screen: active app, window title or URL, "
    "and main content or state in 1-2 short sentences."
)
DELTA_SYSTEM = (
    "You are watching a live macOS desktop screen through an incremental visual stream. "
    "On partial updates you receive ONLY the newly changed rectangular crop plus a short prior "
    "screen state summary. State concisely what changed in this crop and the updated screen state, "
    "grounded ONLY in what is visibly readable."
)
TIMINGS_HEADER = "x-muse-inference-timings"


class BoundedScreenMemory:
    """Strictly fixed-size rolling memory so prompt tokens & KV cache NEVER grow unboundedly."""

    def __init__(self, max_scene_chars: int = 300, max_events: int = 4, max_event_chars: int = 120):
        self.max_scene_chars = max_scene_chars
        self.max_event_chars = max_event_chars
        self.scene: str = ""
        self.events: deque[str] = deque(maxlen=max_events)
        self.updates: int = 0

    def reset(self) -> None:
        self.scene = ""
        self.events.clear()
        self.updates = 0

    def set_scene(self, text: str) -> None:
        clean = " ".join(text.split())
        self.scene = clean[: self.max_scene_chars]
        self.events.clear()
        self.updates += 1

    def add_delta(self, box_desc: str, text: str) -> None:
        clean = " ".join(text.split())[: self.max_event_chars]
        if clean:
            self.events.append(f"[{box_desc}] {clean}")
        self.updates += 1

    def render(self) -> str:
        parts = []
        if self.scene:
            parts.append(f"Base screen: {self.scene}")
        if self.events:
            parts.append("Recent updates:\n" + "\n".join(f"- {e}" for e in self.events))
        return "\n".join(parts)

    def char_len(self) -> int:
        return len(self.render())


def rgb_to_jpeg(rgb: np.ndarray, quality: int = 82) -> tuple[bytes, float]:
    t0 = time.perf_counter_ns()
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue(), (time.perf_counter_ns() - t0) / 1e6


def jpeg_to_data_url(jpg: bytes) -> tuple[str, float]:
    t0 = time.perf_counter_ns()
    url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
    return url, (time.perf_counter_ns() - t0) / 1e6


def compose_cluster_strip(
    clusters: list[tuple[tuple[int, int, int, int], bytes]], quality: int = 82
) -> tuple[bytes, tuple[int, int]]:
    """Combine 1-3 dirty crops into a single compact JPEG contact strip for delta-only inference."""
    if len(clusters) == 1:
        box, jpg = clusters[0]
        return jpg, (box[2], box[3])
    imgs = [Image.open(io.BytesIO(jpg)).convert("RGB") for _, jpg in clusters]
    sep = 6
    max_w = max(im.width for im in imgs)
    tot_h = sum(im.height for im in imgs) + sep * (len(imgs) - 1)
    strip = Image.new("RGB", (max_w, tot_h), (24, 24, 32))
    y = 0
    for im in imgs:
        strip.paste(im, (0, y))
        y += im.height + sep
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue(), (max_w, tot_h)


class MuseBackend:
    """Async keep-alive client talking to local `muse-inference serve` (or any OpenAI-compatible VLM)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "glimmer_1_5",
        mock: bool = False,
        mock_delay_ms: float = 5.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.mock = mock
        self.mock_delay_ms = mock_delay_ms
        self._session: ClientSession | None = None
        self._data_url_cache: tuple[int, str, int] | None = None

    async def start(self) -> None:
        if self._session is None:
            self._session = ClientSession(
                connector=TCPConnector(limit=4, force_close=False),
                timeout=ClientTimeout(total=180),
            )
        if not self.mock:
            try:
                async with self._session.get(f"{self.base_url}/models") as r:
                    if r.status == 200:
                        data = await r.json()
                        items = data.get("data") or []
                        if items and items[0].get("id"):
                            self.model = items[0]["id"]
            except Exception:
                pass

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def infer_jpeg(
        self,
        jpg: bytes,
        prompt: str,
        system: str,
        max_tokens: int = 384,
        reasoning_effort: str = "low",
        cache_key: int = 0,
        view_kind: str = "full",
        view_dims: tuple[int, int] = (0, 0),
    ) -> dict[str, Any]:
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        if self._data_url_cache and cache_key and self._data_url_cache[0] == cache_key:
            data_url, b64_ms, jpeg_bytes = self._data_url_cache[1], 0.0, self._data_url_cache[2]
        else:
            data_url, b64_ms = jpeg_to_data_url(jpg)
            jpeg_bytes = len(jpg)
            if cache_key:
                self._data_url_cache = (cache_key, data_url, jpeg_bytes)

        if self.mock:
            w, h = view_dims
            # Simulate realistic visual token scaling proportional to view area (for local bounded-KV tests)
            est_vis_tok = max(64, int((w * h) / 600)) if (w and h) else 400
            est_txt_tok = max(16, (len(system) + len(prompt)) // 4)
            return {
                "text": f"[mock {view_kind} {w}x{h}] {prompt[:70]}",
                "reasoning": "mock reasoning",
                "jpeg_ms": round(b64_ms, 2),
                "jpeg_bytes": jpeg_bytes,
                "view_kind": view_kind,
                "view_size": f"{w}x{h}",
                "llm_ms": 1.0,
                "ttft_ms": 0.5,
                "prefill_tok_s": 0.0,
                "decode_tok_s": 0.0,
                "prompt_tokens": est_vis_tok + est_txt_tok,
                "completion_tokens": 18,
                "reasoning_effort": reasoning_effort,
            }

        assert self._session is not None
        payload = {
            "model": self.model,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max(64, min(int(max_tokens), 2048)),
            "temperature": 0.6,
            "top_p": 0.95,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        }
        t0 = time.perf_counter_ns()
        async with self._session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={TIMINGS_HEADER: "1"},
        ) as r:
            body_text = await r.text()
            llm_ms = (time.perf_counter_ns() - t0) / 1e6
            if r.status != 200:
                raise RuntimeError(f"muse-inference HTTP {r.status}: {body_text[:400]}")
            data = json.loads(body_text)
            timings: dict[str, Any] = {}
            raw_t = r.headers.get(TIMINGS_HEADER)
            if raw_t:
                try:
                    timings = json.loads(raw_t)
                except ValueError:
                    pass

        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        usage = data.get("usage") or {}
        w, h = view_dims
        return {
            "text": content,
            "reasoning": reasoning,
            "jpeg_ms": round(b64_ms, 2),
            "jpeg_bytes": jpeg_bytes,
            "view_kind": view_kind,
            "view_size": f"{w}x{h}",
            "llm_ms": round(llm_ms, 2),
            "ttft_ms": round(float(timings.get("ttft_ms") or 0.0), 2),
            "prefill_tok_s": round(float(timings.get("prefill_tok_s") or 0.0), 1),
            "decode_tok_s": round(float(timings.get("decode_tok_s") or 0.0), 1),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_effort": reasoning_effort,
        }

    async def stream_agent(
        self,
        jpg: bytes,
        task_prompt: str,
        system: str = "",
        max_tokens: int = 384,
        reasoning_effort: str = "low",
        cache_key: int = 0,
        view_kind: str = "full_frame",
        view_dims: tuple[int, int] = (0, 0),
    ):
        """Stream SSE tokens from muse-inference and yield parsed RISC Action events line-by-line."""
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        if self._data_url_cache and cache_key and self._data_url_cache[0] == cache_key:
            data_url, b64_ms, jpeg_bytes = self._data_url_cache[1], 0.0, self._data_url_cache[2]
        else:
            data_url, b64_ms = jpeg_to_data_url(jpg)
            jpeg_bytes = len(jpg)
            if cache_key:
                self._data_url_cache = (cache_key, data_url, jpeg_bytes)

        t0 = time.perf_counter_ns()
        parser = LineStreamParser()
        line_no = 0
        first_token_ms = 0.0
        first_content_ms = 0.0
        first_action_ms = 0.0
        reasoning_chars = 0
        usage: dict[str, Any] = {}
        w, h = view_dims

        if self.mock:
            mock_chunks = [
                "o Google ", "Chrome\n",
                "k cmd+l\n",
                "t https://www.youtube.com/results?", "search_query=mkbhd\n",
                "k enter\n",
            ]
            for ch in mock_chunks:
                await asyncio.sleep(self.mock_delay_ms / 1000.0)
                now_ms = (time.perf_counter_ns() - t0) / 1e6
                if not first_token_ms:
                    first_token_ms = now_ms
                if not first_content_ms:
                    first_content_ms = now_ms
                for item in parser.feed(ch):
                    line_no += 1
                    if isinstance(item, Action):
                        if not first_action_ms:
                            first_action_ms = now_ms
                        yield {"type": "action", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
                    else:
                        yield {"type": "parse_error", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
                        break
            for item in parser.flush():
                line_no += 1
                now_ms = (time.perf_counter_ns() - t0) / 1e6
                if isinstance(item, Action):
                    yield {"type": "action", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
                else:
                    yield {"type": "parse_error", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
            yield {
                "type": "done",
                "ok": True,
                "view_kind": view_kind,
                "view_size": f"{w}x{h}",
                "jpeg_ms": round(b64_ms, 2),
                "jpeg_bytes": jpeg_bytes,
                "first_token_ms": round(first_token_ms, 2),
                "first_content_ms": round(first_content_ms, 2),
                "first_action_ms": round(first_action_ms, 2),
                "total_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
                "actions": line_no,
                "reasoning_chars": 0,
                "prompt_tokens": 500,
                "completion_tokens": 24,
            }
            return

        assert self._session is not None
        payload = {
            "model": self.model,
            "stream": True,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max(64, min(int(max_tokens), 2048)),
            "temperature": 0.2,
            "top_p": 0.95,
            "messages": [
                {"role": "system", "content": system.strip() or AGENT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": task_prompt},
                    ],
                },
            ],
        }

        aborted = False
        parse_errors = 0
        actions_ok = 0
        async with self._session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={TIMINGS_HEADER: "1"},
        ) as r:
            if r.status != 200:
                body_text = await r.text()
                raise RuntimeError(f"muse-inference stream HTTP {r.status}: {body_text[:400]}")
            buf = b""
            async for raw_chunk in r.content.iter_any():
                buf += raw_chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data_str)
                    except ValueError:
                        continue
                    if ev.get("usage"):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    now_ms = (time.perf_counter_ns() - t0) / 1e6
                    r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c_tok = delta.get("content") or ""
                    if (r_tok or c_tok) and not first_token_ms:
                        first_token_ms = now_ms
                    if r_tok:
                        reasoning_chars += len(r_tok)
                    if c_tok:
                        if not first_content_ms:
                            first_content_ms = now_ms
                        for item in parser.feed(c_tok):
                            line_no += 1
                            if isinstance(item, Action):
                                actions_ok += 1
                                if not first_action_ms:
                                    first_action_ms = now_ms
                                yield {
                                    "type": "action",
                                    "line_no": line_no,
                                    **item.to_dict(),
                                    "elapsed_ms": round(now_ms, 2),
                                }
                            else:
                                # Muse Glimmer 1.5 sometimes emits a leading `commentary` sentence
                                # into delta.content before opcodes. Emit as non-fatal commentary if
                                # it is pure leading prose (unknown opcode before any action ran);
                                # still fail-closed immediately on any malformed opcode or mid-batch error!
                                if actions_ok == 0 and item.reason.startswith("unknown opcode"):
                                    yield {
                                        "type": "commentary",
                                        "line_no": line_no,
                                        "text": item.raw,
                                        "elapsed_ms": round(now_ms, 2),
                                    }
                                else:
                                    parse_errors += 1
                                    aborted = True
                                    yield {
                                        "type": "parse_error",
                                        "line_no": line_no,
                                        **item.to_dict(),
                                        "elapsed_ms": round(now_ms, 2),
                                    }
                                    break
                    if aborted:
                        break
                if aborted:
                    break

        if not aborted:
            now_ms = (time.perf_counter_ns() - t0) / 1e6
            for item in parser.flush():
                line_no += 1
                if isinstance(item, Action):
                    actions_ok += 1
                    if not first_action_ms:
                        first_action_ms = now_ms
                    yield {"type": "action", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
                elif actions_ok == 0 and item.reason.startswith("unknown opcode"):
                    yield {"type": "commentary", "line_no": line_no, "text": item.raw, "elapsed_ms": round(now_ms, 2)}
                else:
                    parse_errors += 1
                    yield {"type": "parse_error", "line_no": line_no, **item.to_dict(), "elapsed_ms": round(now_ms, 2)}
                    break

        yield {
            "type": "done",
            "ok": True,
            "view_kind": view_kind,
            "view_size": f"{w}x{h}",
            "jpeg_ms": round(b64_ms, 2),
            "jpeg_bytes": jpeg_bytes,
            "first_token_ms": round(first_token_ms, 2),
            "first_content_ms": round(first_content_ms, 2),
            "first_action_ms": round(first_action_ms, 2),
            "total_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
            "actions": actions_ok,
            "parse_errors": parse_errors,
            "reasoning_chars": reasoning_chars,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }


def _enable_tcp_nodelay(request: web.Request) -> None:
    if request.transport is not None:
        sock = request.transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


def build_app(backend: MuseBackend, jpeg_quality: int = 82) -> web.Application:
    app = web.Application(client_max_size=32 * 1024 * 1024)
    decoder = DeltaDecoder()
    memory = BoundedScreenMemory()
    frame_lock = asyncio.Lock()
    infer_lock = asyncio.Lock()

    # Persistent server framebuffer state:
    # - canvas_rgb: full reconstructed HxWx3 RGB screen (updated by both full JPEGs & dirty crops!)
    # - full_jpeg: latest full-frame JPEG bytes (lazily re-encoded from canvas_rgb only when needed)
    # - last_crop_jpeg / last_crop_box: most recent dirty crop for delta-only inference
    state: dict[str, Any] = {
        "canvas_rgb": None,
        "full_jpeg": None,
        "full_jpeg_seq": 0,
        "last_crop_jpeg": None,
        "last_crop_box": None,
        "last_clusters": None,
        "is_full": True,
        "seq": 0,
        "size": (0, 0),  # (W, H)
    }

    async def on_startup(_app: web.Application) -> None:
        await backend.start()

    async def on_cleanup(_app: web.Application) -> None:
        await backend.close()

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "model": backend.model,
                "mock": backend.mock,
                "has_frame": state["canvas_rgb"] is not None or state["full_jpeg"] is not None,
                "frame_seq": state["seq"],
                "frame_size": list(state["size"]),
                "memory_chars": memory.char_len(),
                "memory_updates": memory.updates,
            }
        )

    def _apply_hybrid_jpeg(w: int, h: int, is_full: bool, box: tuple[int, int, int, int], jpg: bytes, seq: int) -> float:
        t0 = time.perf_counter_ns()
        cx, cy, cw, ch = box
        if jpg:
            patch_rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)
            if is_full or state["canvas_rgb"] is None or state["canvas_rgb"].shape != (h, w, 3):
                state["canvas_rgb"] = patch_rgb.copy()
                state["full_jpeg"] = jpg
                state["full_jpeg_seq"] = seq
            else:
                ph, pw = patch_rgb.shape[:2]
                state["canvas_rgb"][cy : cy + ph, cx : cx + pw] = patch_rgb
                state["full_jpeg"] = None  # Dirty; re-encode only if full view requested
        state["last_crop_jpeg"] = jpg if (not is_full and jpg) else None
        state["last_crop_box"] = box
        state["is_full"] = is_full
        state["seq"] = seq
        state["size"] = (w, h)
        return (time.perf_counter_ns() - t0) / 1e6

    def _apply_clusters(
        w: int,
        h: int,
        is_full: bool,
        clusters: list[tuple[tuple[int, int, int, int], bytes]],
        seq: int,
    ) -> float:
        t0 = time.perf_counter_ns()
        if is_full and clusters:
            _, jpg = clusters[0]
            rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)
            state["canvas_rgb"] = rgb.copy()
            state["full_jpeg"] = jpg
            state["full_jpeg_seq"] = seq
            state["last_crop_jpeg"] = None
            state["last_crop_box"] = (0, 0, w, h)
            state["last_clusters"] = None
        else:
            for (cx, cy, cw, ch), jpg in clusters:
                if not jpg:
                    continue
                patch_rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)
                if state["canvas_rgb"] is None or state["canvas_rgb"].shape != (h, w, 3):
                    state["canvas_rgb"] = np.zeros((h, w, 3), dtype=np.uint8)
                ph, pw = patch_rgb.shape[:2]
                state["canvas_rgb"][cy : cy + ph, cx : cx + pw] = patch_rgb
            state["full_jpeg"] = None
            state["last_clusters"] = clusters if clusters else None
            state["last_crop_jpeg"] = clusters[0][1] if clusters else None
            state["last_crop_box"] = clusters[0][0] if clusters else None
        state["is_full"] = is_full
        state["seq"] = seq
        state["size"] = (w, h)
        return (time.perf_counter_ns() - t0) / 1e6

    def _ingest_packet_locked(pkt) -> float:
        paste_ms = 0.0
        if pkt.op in (OP_FRAME_KEY, OP_FRAME_DELTA, OP_FRAME_AND_INFER) and pkt.frame is not None:
            state["canvas_rgb"] = np.ascontiguousarray(pkt.frame[:, :, 2::-1])
            state["full_jpeg"] = None
            state["last_crop_jpeg"] = None
            state["last_crop_box"] = (0, 0, pkt.width, pkt.height)
            state["last_clusters"] = None
            state["is_full"] = True
            state["seq"] = pkt.seq
            state["size"] = (pkt.width, pkt.height)
        elif pkt.op in (OP_JPEG_FRAME, OP_JPEG_AND_INFER) and pkt.jpeg_bytes is not None:
            state["canvas_rgb"] = None
            state["full_jpeg"] = pkt.jpeg_bytes
            state["full_jpeg_seq"] = pkt.seq
            state["last_crop_jpeg"] = None
            state["last_crop_box"] = (0, 0, pkt.width, pkt.height)
            state["last_clusters"] = None
            state["is_full"] = True
            state["seq"] = pkt.seq
            state["size"] = (pkt.width, pkt.height)
        elif pkt.op in (OP_HYBRID_FRAME, OP_HYBRID_AND_INFER):
            assert pkt.crop_box is not None
            paste_ms = _apply_hybrid_jpeg(
                pkt.width, pkt.height, pkt.is_full_image, pkt.crop_box, pkt.jpeg_bytes or b"", pkt.seq
            )
            state["last_clusters"] = [(pkt.crop_box, pkt.jpeg_bytes or b"")] if (not pkt.is_full_image and pkt.jpeg_bytes) else None
        elif pkt.op in (OP_CLUSTER_FRAME, OP_CLUSTER_AND_INFER):
            paste_ms = _apply_clusters(pkt.width, pkt.height, pkt.is_full_image, pkt.clusters or [], pkt.seq)
        return paste_ms

    async def post_packet(request: web.Request) -> web.Response:
        _enable_tcp_nodelay(request)
        t_recv = time.perf_counter_ns()
        data = await request.read()
        try:
            async with frame_lock:
                pkt = decoder.decode(data)
                meta = pkt.meta or {}
                if meta.get("reset_memory"):
                    memory.reset()
                paste_ms = _ingest_packet_locked(pkt)

                cur_seq = int(state["seq"])
                w, h = state["size"]
                snap_is_full = bool(state["is_full"])
                snap_crop_jpeg = state["last_crop_jpeg"]
                snap_crop_box = state["last_crop_box"]
                snap_clusters = list(state["last_clusters"]) if state["last_clusters"] else None
                snap_full_jpeg = state["full_jpeg"] if state["full_jpeg_seq"] == cur_seq else None
                snap_canvas = state["canvas_rgb"].copy() if (snap_full_jpeg is None and state["canvas_rgb"] is not None) else None

            resp: dict[str, Any] = {
                "ok": True,
                "op": pkt.op,
                "seq": pkt.seq,
                "frame_seq": cur_seq,
                "bytes_in": len(data),
                "decode_ms": round(pkt.decode_ms + paste_ms, 3),
                "t_capture_ns": pkt.t_capture_ns,
                "t_send_ns": pkt.t_send_ns,
                "t_server_recv_ns": t_recv,
            }
            if pkt.op == OP_PING:
                resp["model"] = backend.model
                resp["t_server_send_ns"] = time.perf_counter_ns()
                resp["server_total_ms"] = round((resp["t_server_send_ns"] - t_recv) / 1e6, 3)
                return web.json_response(resp)

            if pkt.op in (OP_FRAME_KEY, OP_FRAME_DELTA, OP_JPEG_FRAME, OP_HYBRID_FRAME, OP_CLUSTER_FRAME):
                resp["changed"] = pkt.changed
                resp["is_full"] = snap_is_full
                if snap_clusters:
                    resp["clusters"] = [list(b) for b, _ in snap_clusters]
                elif snap_crop_box:
                    resp["crop_box"] = list(snap_crop_box)
                resp["t_server_send_ns"] = time.perf_counter_ns()
                resp["server_total_ms"] = round((resp["t_server_send_ns"] - t_recv) / 1e6, 3)
                return web.json_response(resp)

            if pkt.op in (OP_INFER, OP_FRAME_AND_INFER, OP_JPEG_AND_INFER, OP_HYBRID_AND_INFER, OP_CLUSTER_AND_INFER):
                if snap_full_jpeg is None and snap_canvas is None and snap_crop_jpeg is None:
                    return web.json_response({"ok": False, "error": "No screen frame uploaded yet"}, status=400)

                pipeline = str(meta.get("pipeline") or ("delta" if pkt.op in (OP_HYBRID_AND_INFER, OP_CLUSTER_AND_INFER) else "full"))
                raw_prompt = str(meta.get("prompt") or "").strip()
                raw_system = str(meta.get("system") or "").strip()
                telemetry = str(meta.get("telemetry") or "").strip()
                max_tokens = int(meta.get("max_tokens") or 384)
                effort = str(meta.get("reasoning_effort") or "low")
                tele_prefix = f"{telemetry}\n" if telemetry else ""

                async with infer_lock:
                    use_delta_crop = (
                        pipeline == "delta"
                        and not snap_is_full
                        and (snap_clusters is not None or snap_crop_jpeg is not None)
                        and pkt.op != OP_INFER
                    )

                    if use_delta_crop:
                        clusters = snap_clusters or [(snap_crop_box, snap_crop_jpeg)]
                        strip_jpg, (sw, sh) = compose_cluster_strip(clusters, quality=jpeg_quality)
                        box_descs = []
                        for i_c, ((cx, cy, cw, ch), _) in enumerate(clusters, 1):
                            bp = f"x={int(100*cx/max(1,w))}-{int(100*(cx+cw)/max(1,w))}%, y={int(100*cy/max(1,h))}-{int(100*(cy+ch)/max(1,h))}%"
                            box_descs.append(f"Region {i_c} ({bp}, {cw}x{ch}px)")
                        joined_boxes = "; ".join(box_descs)
                        mem_ctx = memory.render()
                        ctx_prefix = f"{tele_prefix}{mem_ctx}\n\n" if mem_ctx else tele_prefix
                        q = raw_prompt or (
                            f"Only these screen region(s) changed ({joined_boxes} out of {w}x{h}px). "
                            "Briefly describe what changed or is now visible in 1 short sentence."
                        )
                        out = await backend.infer_jpeg(
                            strip_jpg,
                            prompt=ctx_prefix + q,
                            system=raw_system or DELTA_SYSTEM,
                            max_tokens=max_tokens,
                            reasoning_effort=effort,
                            cache_key=cur_seq * 2 + 1,
                            view_kind="delta_strip" if len(clusters) > 1 else "delta_crop",
                            view_dims=(sw, sh),
                        )
                        memory.add_delta(joined_boxes[:64], out["text"])
                        resp["clusters"] = [list(b) for b, _ in clusters]
                    else:
                        reenc_ms = 0.0
                        if snap_full_jpeg is None:
                            assert snap_canvas is not None
                            snap_full_jpeg, reenc_ms = rgb_to_jpeg(snap_canvas, quality=jpeg_quality)
                            async with frame_lock:
                                if state["seq"] == cur_seq:
                                    state["full_jpeg"] = snap_full_jpeg
                                    state["full_jpeg_seq"] = cur_seq
                        sys_prompt = raw_system or DEFAULT_SYSTEM
                        if pipeline == "delta" and pkt.op == OP_INFER and memory.render():
                            q = f"{tele_prefix}{memory.render()}\n\nUser question about current screen: {raw_prompt or DEFAULT_READ_PROMPT}"
                        else:
                            q = f"{tele_prefix}{raw_prompt or DEFAULT_READ_PROMPT}"
                        out = await backend.infer_jpeg(
                            snap_full_jpeg,
                            prompt=q,
                            system=sys_prompt,
                            max_tokens=max_tokens,
                            reasoning_effort=effort,
                            cache_key=cur_seq * 2,
                            view_kind="full_frame",
                            view_dims=(w, h),
                        )
                        if reenc_ms:
                            out["jpeg_ms"] = round(float(out.get("jpeg_ms", 0.0)) + reenc_ms, 2)
                        if pipeline == "delta" and pkt.op != OP_INFER:
                            memory.set_scene(out["text"])

                resp.update(out)
                resp["pipeline"] = pipeline
                resp["memory_chars"] = memory.char_len()
                resp["memory_updates"] = memory.updates
                resp["t_server_send_ns"] = time.perf_counter_ns()
                resp["server_total_ms"] = round((resp["t_server_send_ns"] - t_recv) / 1e6, 3)
                return web.json_response(resp)

            return web.json_response({"ok": False, "error": f"Unhandled op {pkt.op}"}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def post_stream(request: web.Request) -> web.StreamResponse:
        _enable_tcp_nodelay(request)
        t_recv = time.perf_counter_ns()
        data = await request.read()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)

        async def emit(obj: dict[str, Any]) -> None:
            await resp.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))

        try:
            async with frame_lock:
                pkt = decoder.decode(data)
                meta = pkt.meta or {}
                if meta.get("reset_memory"):
                    memory.reset()
                paste_ms = _ingest_packet_locked(pkt)

                cur_seq = int(state["seq"])
                w, h = state["size"]
                snap_full_jpeg = state["full_jpeg"] if state["full_jpeg_seq"] == cur_seq else None
                snap_canvas = state["canvas_rgb"].copy() if (snap_full_jpeg is None and state["canvas_rgb"] is not None) else None

            if snap_full_jpeg is None:
                if snap_canvas is None:
                    await emit({"type": "error", "ok": False, "error": "No screen frame uploaded yet"})
                    await resp.write_eof()
                    return resp
                snap_full_jpeg, _ = rgb_to_jpeg(snap_canvas, quality=jpeg_quality)

            telemetry = str(meta.get("telemetry") or "").strip()
            base_task = str(meta.get("prompt") or "Observe the screen and emit done if no task was given.").strip()
            task_prompt = f"{telemetry}\n{base_task}" if telemetry else base_task
            sys_prompt = str(meta.get("system") or "").strip()
            max_tokens = int(meta.get("max_tokens") or 384)
            effort = str(meta.get("reasoning_effort") or "low")

            async with infer_lock:
                async for ev in backend.stream_agent(
                    snap_full_jpeg,
                    task_prompt=task_prompt,
                    system=sys_prompt,
                    max_tokens=max_tokens,
                    reasoning_effort=effort,
                    cache_key=cur_seq * 2,
                    view_kind="full_frame",
                    view_dims=(w, h),
                ):
                    if ev.get("type") == "done":
                        ev["decode_ms"] = round(pkt.decode_ms + paste_ms, 3)
                        ev["bytes_in"] = len(data)
                        ev["server_total_ms"] = round((time.perf_counter_ns() - t_recv) / 1e6, 3)
                    await emit(ev)
        except Exception as exc:
            await emit({"type": "error", "ok": False, "error": str(exc)})
        await resp.write_eof()
        return resp

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/healthz", health)
    app.router.add_post("/v1/glimmer/packet", post_packet)
    app.router.add_post("/v1/glimmer/stream", post_stream)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--muse-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--jpeg-quality", type=int, default=82)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-delay-ms", type=float, default=5.0)
    args = ap.parse_args()

    backend = MuseBackend(base_url=args.muse_url, model=args.model, mock=args.mock, mock_delay_ms=args.mock_delay_ms)
    print(
        f"GLIMMER_GATEWAY_READY host={args.host} port={args.port} muse={args.muse_url} mock={args.mock}",
        flush=True,
    )
    web.run_app(build_app(backend, jpeg_quality=args.jpeg_quality), host=args.host, port=args.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
