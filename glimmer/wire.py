"""Binary incremental BGRA tile-delta protocol for high-res (1280x800) Mac -> Muse Glimmer 1.5.

Supports:
  - OP_PING            (1): pure transport RTT check
  - OP_FRAME_KEY       (2): LZ4-compressed full BGRA keyframe + XXH3-128 digest
  - OP_FRAME_DELTA     (3): LZ4-compressed dirty 32x32 BGRA tiles + XXH3-128 digest
  - OP_INFER           (5): ask Muse Glimmer 1.5 about the freshest GPU-resident frame
  - OP_FRAME_AND_INFER (6): fused single-RTT delta/keyframe upload + Muse Glimmer 1.5 inference
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import time
from typing import Any

import lz4.block
import numpy as np
import xxhash

OP_PING = 1
OP_FRAME_KEY = 2
OP_FRAME_DELTA = 3
OP_INFER = 5
OP_FRAME_AND_INFER = 6
OP_JPEG_FRAME = 7
OP_JPEG_AND_INFER = 8
OP_HYBRID_FRAME = 9
OP_HYBRID_AND_INFER = 10
OP_CLUSTER_FRAME = 11
OP_CLUSTER_AND_INFER = 12

# Hybrid crop box: is_full(u8), pad(u8), x(u16), y(u16), cw(u16), ch(u16) => 10 bytes
CROP_BOX = struct.Struct("!BBHHHH")
# Cluster header: is_full(u8), count(u8) => 2 bytes; each entry: x(u16), y(u16), cw(u16), ch(u16), jpeg_len(u32) => 12 bytes
CLUSTER_HDR = struct.Struct("!BB")
CLUSTER_ENTRY = struct.Struct("!HHHHI")

FLAG_LZ4 = 1 << 0
FLAG_IS_KEY = 1 << 1

# op(u8), flags(u8), width(u16), height(u16), seq(u32), base_seq(u32),
# t_capture_ns(u64), t_send_ns(u64) => 30 bytes
HEADER = struct.Struct("!BBHHIIQQ")
DIGEST_LEN = 16
META_LEN = struct.Struct("!I")
MAX_PACKET = 32 * 1024 * 1024

_DIFF_FN = None


def load_diff_dylib():
    global _DIFF_FN
    if _DIFF_FN is not None:
        return _DIFF_FN
    root = Path(__file__).resolve().parent.parent
    for p in (
        Path(__file__).resolve().parent / "diff.dylib",
        root / "fivt" / "wire" / "diff.dylib",
    ):
        if p.is_file():
            try:
                lib = C.CDLL(str(p))
                fn = lib.fv_diff
                fn.argtypes = [
                    C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p
                ]
                fn.restype = C.c_int
                _DIFF_FN = fn
                return fn
            except OSError:
                continue
    _DIFF_FN = False
    return False


def frame_digest(bgra: np.ndarray) -> bytes:
    return xxhash.xxh3_128_digest(memoryview(bgra).cast("B"))


def pack_ping(seq: int) -> bytes:
    now = time.perf_counter_ns()
    return HEADER.pack(OP_PING, 0, 0, 0, seq, 0, now, now)


def pack_infer(
    seq: int,
    prompt: str = "",
    max_tokens: int = 256,
    reasoning_effort: str = "low",
    system: str = "",
    telemetry: str = "",
    t_capture_ns: int | None = None,
) -> bytes:
    now = time.perf_counter_ns()
    obj: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort,
        "system": system,
    }
    if telemetry:
        obj["telemetry"] = telemetry
    meta = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return HEADER.pack(OP_INFER, 0, 0, 0, seq, 0, t_capture_ns or now, now) + META_LEN.pack(len(meta)) + meta


@dataclass
class EncodedFrame:
    seq: int
    op: int
    packet: bytes
    raw_bytes: int
    wire_bytes: int
    n_rects: int
    diff_ms: float
    compress_ms: float


class DeltaEncoder:
    """Lossless 32x32 BGRA tile-delta encoder with native NEON diff + LZ4."""

    def __init__(self, tile: int = 32, key_interval: int = 120, use_native_diff: bool = True):
        self.tile = tile
        self.key_interval = key_interval
        self.diff_fn = load_diff_dylib() if use_native_diff else False
        self.ref: np.ndarray | None = None
        self.seq = 0
        self._zero_blit = np.zeros(6, dtype=np.int32)
        self._pool: np.ndarray | None = None

    def reset(self) -> None:
        self.ref = None

    def _find_rects(self, frame: np.ndarray) -> np.ndarray | None:
        h, w = frame.shape[:2]
        t = self.tile
        if self.diff_fn:
            cap = ((w + t - 1) // t) * ((h + t - 1) // t)
            if self._pool is None or len(self._pool) < cap:
                self._pool = np.empty((cap, 4), dtype=np.int32)
            n = self.diff_fn(
                frame.ctypes.data,
                self.ref.ctypes.data,
                w,
                h,
                t,
                self._zero_blit.ctypes.data,
                self._pool.ctypes.data,
            )
            if n == 0:
                return np.empty((0, 4), dtype=np.int32)
            if n > 4096:
                return None
            return self._pool[:n]

        cur32 = frame.view(np.uint32).reshape(h, w)
        ref32 = self.ref.view(np.uint32).reshape(h, w)
        diff = cur32 != ref32
        if not diff.any():
            return np.empty((0, 4), dtype=np.int32)
        gh, gw = (h + t - 1) // t, (w + t - 1) // t
        ph, pw = gh * t, gw * t
        if ph != h or pw != w:
            padded = np.zeros((ph, pw), dtype=bool)
            padded[:h, :w] = diff
        else:
            padded = diff
        ys, xs = np.nonzero(padded.reshape(gh, t, gw, t).any(axis=(1, 3)))
        if len(xs) > 4096:
            return None
        rects = np.empty((len(xs), 4), dtype=np.int32)
        rects[:, 0] = xs * t
        rects[:, 1] = ys * t
        rects[:, 2] = np.minimum(t, w - rects[:, 0])
        rects[:, 3] = np.minimum(t, h - rects[:, 1])
        return rects

    def encode(
        self,
        bgra: np.ndarray,
        t_capture_ns: int | None = None,
        force_key: bool = False,
        infer_after: bool = False,
        prompt: str = "",
        max_tokens: int = 256,
        reasoning_effort: str = "low",
        system: str = "",
        skip_unchanged: bool = True,
    ) -> EncodedFrame | None:
        if bgra.dtype != np.uint8 or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError(f"Expected HxWx4 uint8 BGRA, got {bgra.shape} {bgra.dtype}")
        if not bgra.flags.c_contiguous:
            bgra = np.ascontiguousarray(bgra)
        h, w = bgra.shape[:2]
        t0 = time.perf_counter_ns()

        is_key = (
            force_key
            or self.ref is None
            or self.ref.shape != bgra.shape
            or (self.key_interval > 0 and self.seq % self.key_interval == 0)
        )
        n_rects = 0
        raw_payload = b""
        if not is_key:
            rects = self._find_rects(bgra)
            if rects is None:
                is_key = True
            elif len(rects) == 0:
                if skip_unchanged:
                    return None
                raw_payload = struct.pack("!H", 0)
            else:
                area = int((rects[:, 2] * rects[:, 3]).sum())
                if area > 0.60 * h * w:
                    is_key = True
                else:
                    n_rects = len(rects)
                    parts = [struct.pack("!H", n_rects), rects.astype(">u2").tobytes()]
                    for x, y, rw, rh in rects.tolist():
                        parts.append(np.ascontiguousarray(bgra[y : y + rh, x : x + rw]).tobytes())
                    raw_payload = b"".join(parts)

        t1 = time.perf_counter_ns()
        if is_key:
            raw_payload = bgra.tobytes()
            base_seq = 0
        else:
            base_seq = self.seq

        digest = frame_digest(bgra)
        flags = FLAG_IS_KEY if is_key else 0
        if raw_payload:
            comp = lz4.block.compress(raw_payload, mode="fast", acceleration=1, store_size=True)
            if len(comp) < len(raw_payload):
                payload = comp
                flags |= FLAG_LZ4
            else:
                payload = raw_payload
        else:
            payload = b""

        if infer_after:
            op = OP_FRAME_AND_INFER
            meta_bytes = json.dumps(
                {
                    "prompt": prompt,
                    "max_tokens": int(max_tokens),
                    "reasoning_effort": reasoning_effort,
                    "system": system,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            meta_blob = META_LEN.pack(len(meta_bytes)) + meta_bytes
        else:
            op = OP_FRAME_KEY if is_key else OP_FRAME_DELTA
            meta_blob = b""

        self.seq += 1
        if self.ref is None or self.ref.shape != bgra.shape:
            self.ref = bgra.copy()
        else:
            np.copyto(self.ref, bgra)

        t2 = time.perf_counter_ns()
        head = HEADER.pack(op, flags, w, h, self.seq, base_seq, t_capture_ns or t0, t2)
        pkt = head + digest + meta_blob + payload
        return EncodedFrame(
            seq=self.seq,
            op=op,
            packet=pkt,
            raw_bytes=len(raw_payload),
            wire_bytes=len(pkt),
            n_rects=n_rects,
            diff_ms=(t1 - t0) / 1e6,
            compress_ms=(t2 - t1) / 1e6,
        )


@dataclass
class DecodedPacket:
    op: int
    flags: int
    width: int
    height: int
    seq: int
    base_seq: int
    t_capture_ns: int
    t_send_ns: int
    frame: np.ndarray | None = None
    jpeg_bytes: bytes | None = None
    crop_box: tuple[int, int, int, int] | None = None  # (x, y, cw, ch) in frame coords
    clusters: list[tuple[tuple[int, int, int, int], bytes]] | None = None  # [(box, jpeg_bytes), ...]
    is_full_image: bool = True
    changed: bool = False
    n_rects: int = 0
    meta: dict[str, Any] | None = None
    decode_ms: float = 0.0


class JpegEncoder:
    """Fast Mac-side change detection (XXH3) + direct JPEG encoding (~23-60 KB vs 1000 KB BGRA)."""

    def __init__(self, quality: int = 82):
        self.quality = quality
        self.last_digest: bytes | None = None
        self.seq = 0

    def reset(self) -> None:
        self.last_digest = None

    def encode(
        self,
        bgra: np.ndarray,
        t_capture_ns: int | None = None,
        infer_after: bool = False,
        prompt: str = "",
        max_tokens: int = 384,
        reasoning_effort: str = "low",
        system: str = "",
        skip_unchanged: bool = True,
    ) -> EncodedFrame | None:
        import io
        from PIL import Image

        if bgra.dtype != np.uint8 or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError(f"Expected HxWx4 uint8 BGRA, got {bgra.shape} {bgra.dtype}")
        if not bgra.flags.c_contiguous:
            bgra = np.ascontiguousarray(bgra)
        h, w = bgra.shape[:2]
        t0 = time.perf_counter_ns()
        dig = frame_digest(bgra)
        if skip_unchanged and self.last_digest == dig:
            return None
        t1 = time.perf_counter_ns()
        rgb = bgra[:, :, 2::-1]
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=self.quality, subsampling=0)
        jpg = buf.getvalue()
        self.last_digest = dig
        self.seq += 1
        if infer_after:
            op = OP_JPEG_AND_INFER
            meta_bytes = json.dumps(
                {
                    "prompt": prompt,
                    "max_tokens": int(max_tokens),
                    "reasoning_effort": reasoning_effort,
                    "system": system,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            meta_blob = META_LEN.pack(len(meta_bytes)) + meta_bytes
        else:
            op = OP_JPEG_FRAME
            meta_blob = b""
        t2 = time.perf_counter_ns()
        head = HEADER.pack(op, 0, w, h, self.seq, 0, t_capture_ns or t0, t2)
        pkt = head + meta_blob + jpg
        return EncodedFrame(
            seq=self.seq,
            op=op,
            packet=pkt,
            raw_bytes=h * w * 4,
            wire_bytes=len(pkt),
            n_rects=0,
            diff_ms=(t1 - t0) / 1e6,
            compress_ms=(t2 - t1) / 1e6,
        )


class HybridDeltaEncoder:
    """Optimized visual comms: NEON 32x32 tile diff -> JPEG dirty-region crop (<=45% area) or full JPEG.

    - Unchanged screen: returns None (0 bytes sent)
    - Small/medium edit (typing, toast, highlight, scrolling chunk): ~1.5-15 KB JPEG crop
    - Full window switch (>45% changed): ~25-65 KB full JPEG
    """

    def __init__(
        self,
        quality: int = 82,
        tile: int = 32,
        pad: int = 24,
        full_threshold: float = 0.45,
        key_interval: int = 120,
        use_native_diff: bool = True,
    ):
        self.quality = quality
        self.tile = tile
        self.pad = pad
        self.full_threshold = full_threshold
        self.key_interval = key_interval
        self.diff_fn = load_diff_dylib() if use_native_diff else False
        self.ref: np.ndarray | None = None
        self.seq = 0
        self._zero_blit = np.zeros(6, dtype=np.int32)
        self._pool: np.ndarray | None = None

    def reset(self) -> None:
        self.ref = None

    def _changed_bbox(self, frame: np.ndarray) -> tuple[int, int, int, int] | None | str:
        """Returns 'UNCHANGED', None (full), or (x, y, cw, ch) padded bounding box."""
        h, w = frame.shape[:2]
        t = self.tile
        if self.diff_fn:
            cap = ((w + t - 1) // t) * ((h + t - 1) // t)
            if self._pool is None or len(self._pool) < cap:
                self._pool = np.empty((cap, 4), dtype=np.int32)
            n = self.diff_fn(
                frame.ctypes.data,
                self.ref.ctypes.data,
                w,
                h,
                t,
                self._zero_blit.ctypes.data,
                self._pool.ctypes.data,
            )
            if n == 0:
                return "UNCHANGED"
            rects = self._pool[:n]
            x0 = int(rects[:, 0].min())
            y0 = int(rects[:, 1].min())
            x1 = int((rects[:, 0] + rects[:, 2]).max())
            y1 = int((rects[:, 1] + rects[:, 3]).max())
        else:
            cur32 = frame.view(np.uint32).reshape(h, w)
            ref32 = self.ref.view(np.uint32).reshape(h, w)
            diff = cur32 != ref32
            if not diff.any():
                return "UNCHANGED"
            ys = np.flatnonzero(diff.any(axis=1))
            xs = np.flatnonzero(diff.any(axis=0))
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
            y0, y1 = int(ys[0]), int(ys[-1]) + 1

        # Pad slightly so text/UI borders near the change remain readable
        x0 = max(0, x0 - self.pad)
        y0 = max(0, y0 - self.pad)
        x1 = min(w, x1 + self.pad)
        y1 = min(h, y1 + self.pad)
        cw, ch = x1 - x0, y1 - y0
        # Ensure minimum dimensions for the vision encoder (at least 56x56)
        if cw < 56:
            cx = (x0 + x1) // 2
            x0 = max(0, min(w - 56, cx - 28))
            cw = min(w - x0, 56)
        if ch < 56:
            cy = (y0 + y1) // 2
            y0 = max(0, min(h - 56, cy - 28))
            ch = min(h - y0, 56)
        if (cw * ch) > self.full_threshold * (w * h):
            return None
        return (x0, y0, cw, ch)

    def encode(
        self,
        bgra: np.ndarray,
        t_capture_ns: int | None = None,
        force_key: bool = False,
        infer_after: bool = False,
        prompt: str = "",
        max_tokens: int = 384,
        reasoning_effort: str = "low",
        system: str = "",
        pipeline: str = "delta",
        skip_unchanged: bool = True,
    ) -> EncodedFrame | None:
        import io
        from PIL import Image

        if bgra.dtype != np.uint8 or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError(f"Expected HxWx4 uint8 BGRA, got {bgra.shape} {bgra.dtype}")
        if not bgra.flags.c_contiguous:
            bgra = np.ascontiguousarray(bgra)
        h, w = bgra.shape[:2]
        t0 = time.perf_counter_ns()

        is_full = (
            force_key
            or self.ref is None
            or self.ref.shape != bgra.shape
            or (self.key_interval > 0 and self.seq > 0 and self.seq % self.key_interval == 0)
        )
        bbox: tuple[int, int, int, int] = (0, 0, w, h)
        if not is_full:
            res = self._changed_bbox(bgra)
            if res == "UNCHANGED":
                if skip_unchanged:
                    return None
                # Send minimal 56x56 unchanged notice or full? Keep last ref; treat as tiny unchanged crop
                is_full = False
                bbox = (0, 0, 0, 0)
            elif res is None:
                is_full = True
            else:
                bbox = res

        t1 = time.perf_counter_ns()
        if bbox[2] == 0 or bbox[3] == 0:
            jpg = b""
        else:
            x, y, cw, ch = bbox
            crop_rgb = bgra[y : y + ch, x : x + cw, 2::-1]
            buf = io.BytesIO()
            Image.fromarray(crop_rgb, mode="RGB").save(buf, format="JPEG", quality=self.quality, subsampling=0)
            jpg = buf.getvalue()

        base_seq = 0 if is_full else self.seq
        self.seq += 1
        if self.ref is None or self.ref.shape != bgra.shape:
            self.ref = bgra.copy()
        else:
            np.copyto(self.ref, bgra)

        if infer_after:
            op = OP_HYBRID_AND_INFER
            meta_bytes = json.dumps(
                {
                    "prompt": prompt,
                    "max_tokens": int(max_tokens),
                    "reasoning_effort": reasoning_effort,
                    "system": system,
                    "pipeline": pipeline,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            meta_blob = META_LEN.pack(len(meta_bytes)) + meta_bytes
        else:
            op = OP_HYBRID_FRAME
            meta_blob = b""

        t2 = time.perf_counter_ns()
        crop_hdr = CROP_BOX.pack(1 if is_full else 0, 0, bbox[0], bbox[1], bbox[2], bbox[3])
        head = HEADER.pack(op, FLAG_IS_KEY if is_full else 0, w, h, self.seq, base_seq, t_capture_ns or t0, t2)
        pkt = head + crop_hdr + meta_blob + jpg
        return EncodedFrame(
            seq=self.seq,
            op=op,
            packet=pkt,
            raw_bytes=bbox[2] * bbox[3] * 4,
            wire_bytes=len(pkt),
            n_rects=0 if is_full else 1,
            diff_ms=(t1 - t0) / 1e6,
            compress_ms=(t2 - t1) / 1e6,
        )


def _cluster_dirty_rects(
    rects: np.ndarray, w: int, h: int, tile: int, pad: int, max_clusters: int = 3
) -> list[tuple[int, int, int, int]] | None:
    """8-connected component clustering of dirty 32x32 tiles -> up to max_clusters tight padded boxes."""
    if len(rects) == 0:
        return []
    # Map tile rects to grid cells
    cells: set[tuple[int, int]] = set()
    for x, y, rw, rh in rects.tolist():
        gx0, gy0 = x // tile, y // tile
        gx1, gy1 = (x + rw - 1) // tile, (y + rh - 1) // tile
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                cells.add((gx, gy))

    visited: set[tuple[int, int]] = set()
    boxes: list[list[int]] = []
    for cell in cells:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        min_gx = max_gx = cell[0]
        min_gy = max_gy = cell[1]
        while stack:
            cx, cy = stack.pop()
            if cx < min_gx: min_gx = cx
            if cx > max_gx: max_gx = cx
            if cy < min_gy: min_gy = cy
            if cy > max_gy: max_gy = cy
            # 8-connected + 1-tile bridge so adjacent text lines merge cleanly
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in cells and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        x0 = max(0, min_gx * tile - pad)
        y0 = max(0, min_gy * tile - pad)
        x1 = min(w, (max_gx + 1) * tile + pad)
        y1 = min(h, (max_gy + 1) * tile + pad)
        # Ensure min 56x56 for vision encoder readability
        if x1 - x0 < 56:
            mid = (x0 + x1) // 2
            x0 = max(0, min(w - 56, mid - 28))
            x1 = min(w, x0 + 56)
        if y1 - y0 < 56:
            mid = (y0 + y1) // 2
            y0 = max(0, min(h - 56, mid - 28))
            y1 = min(h, y0 + 56)
        boxes.append([x0, y0, x1, y1])

    # Merge any overlapping or nearly touching padded boxes
    merged = True
    while merged:
        merged = False
        out: list[list[int]] = []
        while boxes:
            cur = boxes.pop(0)
            i = 0
            while i < len(boxes):
                o = boxes[i]
                if not (cur[2] < o[0] or o[2] < cur[0] or cur[3] < o[1] or o[3] < cur[1]):
                    cur = [min(cur[0], o[0]), min(cur[1], o[1]), max(cur[2], o[2]), max(cur[3], o[3])]
                    boxes.pop(i)
                    merged = True
                else:
                    i += 1
            out.append(cur)
        boxes = out

    # If still more than max_clusters, greedily merge the closest pair with smallest union overhead
    while len(boxes) > max_clusters:
        best_pair = (0, 1)
        best_cost = 1 << 60
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ux0, uy0, ux1, uy1 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
                cost = (ux1 - ux0) * (uy1 - uy0) - ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
        i, j = best_pair
        a, b = boxes[i], boxes[j]
        boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        boxes.pop(j)

    # Sort top-to-bottom, left-to-right for deterministic spatial order
    boxes.sort(key=lambda b: (b[1], b[0]))
    return [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in boxes]


class MultiClusterDeltaEncoder:
    """M1 multi-cluster dirty-crop encoder: groups changed 32x32 tiles into 1..3 tight JPEG crops.

    Solves the single-bbox fallback when two separate regions change at once
    (e.g., row 2 un-highlighting + row 7 highlighting -> 2 tight crops <15 KB instead of 66 KB full frame!).
    """

    def __init__(
        self,
        quality: int = 82,
        tile: int = 32,
        pad: int = 16,
        max_clusters: int = 3,
        full_threshold: float = 0.45,
        key_interval: int = 120,
        use_native_diff: bool = True,
    ):
        self.quality = quality
        self.tile = tile
        self.pad = pad
        self.max_clusters = max_clusters
        self.full_threshold = full_threshold
        self.key_interval = key_interval
        self.diff_fn = load_diff_dylib() if use_native_diff else False
        self.ref: np.ndarray | None = None
        self.seq = 0
        self._zero_blit = np.zeros(6, dtype=np.int32)
        self._pool: np.ndarray | None = None

    def reset(self) -> None:
        self.ref = None

    def _dirty_rects(self, frame: np.ndarray) -> np.ndarray | None:
        h, w = frame.shape[:2]
        t = self.tile
        if self.diff_fn:
            cap = ((w + t - 1) // t) * ((h + t - 1) // t)
            if self._pool is None or len(self._pool) < cap:
                self._pool = np.empty((cap, 4), dtype=np.int32)
            n = self.diff_fn(
                frame.ctypes.data,
                self.ref.ctypes.data,
                w,
                h,
                t,
                self._zero_blit.ctypes.data,
                self._pool.ctypes.data,
            )
            if n == 0:
                return np.empty((0, 4), dtype=np.int32)
            if n > 4096:
                return None
            return self._pool[:n]

        cur32 = frame.view(np.uint32).reshape(h, w)
        ref32 = self.ref.view(np.uint32).reshape(h, w)
        diff = cur32 != ref32
        if not diff.any():
            return np.empty((0, 4), dtype=np.int32)
        gh, gw = (h + t - 1) // t, (w + t - 1) // t
        ph, pw = gh * t, gw * t
        if ph != h or pw != w:
            padded = np.zeros((ph, pw), dtype=bool)
            padded[:h, :w] = diff
        else:
            padded = diff
        ys, xs = np.nonzero(padded.reshape(gh, t, gw, t).any(axis=(1, 3)))
        rects = np.empty((len(xs), 4), dtype=np.int32)
        rects[:, 0] = xs * t
        rects[:, 1] = ys * t
        rects[:, 2] = np.minimum(t, w - rects[:, 0])
        rects[:, 3] = np.minimum(t, h - rects[:, 1])
        return rects

    def encode(
        self,
        bgra: np.ndarray,
        t_capture_ns: int | None = None,
        force_key: bool = False,
        infer_after: bool = False,
        prompt: str = "",
        max_tokens: int = 384,
        reasoning_effort: str = "low",
        system: str = "",
        pipeline: str = "delta",
        telemetry: str = "",
        skip_unchanged: bool = True,
    ) -> EncodedFrame | None:
        import io
        from PIL import Image

        if bgra.dtype != np.uint8 or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError(f"Expected HxWx4 uint8 BGRA, got {bgra.shape} {bgra.dtype}")
        if not bgra.flags.c_contiguous:
            bgra = np.ascontiguousarray(bgra)
        h, w = bgra.shape[:2]
        t0 = time.perf_counter_ns()

        is_full = (
            force_key
            or self.ref is None
            or self.ref.shape != bgra.shape
            or (self.key_interval > 0 and self.seq > 0 and self.seq % self.key_interval == 0)
        )
        boxes: list[tuple[int, int, int, int]] = [(0, 0, w, h)]
        if not is_full:
            rects = self._dirty_rects(bgra)
            if rects is None:
                is_full = True
            elif len(rects) == 0:
                if skip_unchanged:
                    return None
                is_full = False
                boxes = []
            else:
                clustered = _cluster_dirty_rects(rects, w, h, self.tile, self.pad, self.max_clusters)
                area = sum(cw * ch for _, _, cw, ch in clustered) if clustered else (w * h)
                if not clustered or area > self.full_threshold * (w * h):
                    is_full = True
                    boxes = [(0, 0, w, h)]
                else:
                    boxes = clustered

        t1 = time.perf_counter_ns()
        encoded_entries: list[tuple[tuple[int, int, int, int], bytes]] = []
        raw_area_bytes = 0
        for cx, cy, cw, ch in boxes:
            crop_rgb = bgra[cy : cy + ch, cx : cx + cw, 2::-1]
            buf = io.BytesIO()
            Image.fromarray(crop_rgb, mode="RGB").save(buf, format="JPEG", quality=self.quality, subsampling=0)
            encoded_entries.append(((cx, cy, cw, ch), buf.getvalue()))
            raw_area_bytes += cw * ch * 4

        base_seq = 0 if is_full else self.seq
        self.seq += 1
        if self.ref is None or self.ref.shape != bgra.shape:
            self.ref = bgra.copy()
        else:
            np.copyto(self.ref, bgra)

        if infer_after:
            op = OP_CLUSTER_AND_INFER
            meta_obj: dict[str, Any] = {
                "prompt": prompt,
                "max_tokens": int(max_tokens),
                "reasoning_effort": reasoning_effort,
                "system": system,
                "pipeline": pipeline,
            }
            if telemetry:
                meta_obj["telemetry"] = telemetry
            meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
            meta_blob = META_LEN.pack(len(meta_bytes)) + meta_bytes
        else:
            op = OP_CLUSTER_FRAME
            meta_blob = b""

        t2 = time.perf_counter_ns()
        parts = [
            HEADER.pack(op, FLAG_IS_KEY if is_full else 0, w, h, self.seq, base_seq, t_capture_ns or t0, t2),
            CLUSTER_HDR.pack(1 if is_full else 0, len(encoded_entries)),
            meta_blob,
        ]
        for (cx, cy, cw, ch), jpg in encoded_entries:
            parts.append(CLUSTER_ENTRY.pack(cx, cy, cw, ch, len(jpg)))
            parts.append(jpg)
        pkt = b"".join(parts)
        return EncodedFrame(
            seq=self.seq,
            op=op,
            packet=pkt,
            raw_bytes=raw_area_bytes,
            wire_bytes=len(pkt),
            n_rects=0 if is_full else len(encoded_entries),
            diff_ms=(t1 - t0) / 1e6,
            compress_ms=(t2 - t1) / 1e6,
        )


class DeltaDecoder:
    """Lossless server-side BGRA framebuffer reconstructor."""

    def __init__(self) -> None:
        self.frame: np.ndarray | None = None
        self.seq = 0

    def reset(self) -> None:
        self.frame = None
        self.seq = 0

    def decode(self, packet: bytes) -> DecodedPacket:
        t0 = time.perf_counter_ns()
        if len(packet) < HEADER.size:
            raise ValueError("packet shorter than header")
        op, flags, w, h, seq, base_seq, t_cap, t_send = HEADER.unpack_from(packet, 0)
        body = memoryview(packet)[HEADER.size :]

        if op == OP_PING:
            return DecodedPacket(op, flags, w, h, seq, base_seq, t_cap, t_send, decode_ms=0.0)

        if op == OP_INFER:
            if len(body) < META_LEN.size:
                raise ValueError("short infer packet")
            (mlen,) = META_LEN.unpack_from(body, 0)
            meta = json.loads(bytes(body[META_LEN.size : META_LEN.size + mlen]).decode("utf-8"))
            return DecodedPacket(
                op, flags, w, h, seq, base_seq, t_cap, t_send,
                meta=meta,
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op in (OP_CLUSTER_FRAME, OP_CLUSTER_AND_INFER):
            if len(body) < CLUSTER_HDR.size:
                raise ValueError("short cluster packet")
            is_full_flag, count = CLUSTER_HDR.unpack_from(body, 0)
            pos = CLUSTER_HDR.size
            meta = None
            if op == OP_CLUSTER_AND_INFER:
                (mlen,) = META_LEN.unpack_from(body, pos)
                pos += META_LEN.size
                meta = json.loads(bytes(body[pos : pos + mlen]).decode("utf-8"))
                pos += mlen
            clusters: list[tuple[tuple[int, int, int, int], bytes]] = []
            for _ in range(count):
                cx, cy, cw, ch, jlen = CLUSTER_ENTRY.unpack_from(body, pos)
                pos += CLUSTER_ENTRY.size
                jpg = bytes(body[pos : pos + jlen])
                pos += jlen
                clusters.append(((cx, cy, cw, ch), jpg))
            self.seq = seq
            first_box = clusters[0][0] if clusters else (0, 0, 0, 0)
            first_jpg = clusters[0][1] if clusters else b""
            return DecodedPacket(
                op=op,
                flags=flags,
                width=w,
                height=h,
                seq=seq,
                base_seq=base_seq,
                t_capture_ns=t_cap,
                t_send_ns=t_send,
                jpeg_bytes=first_jpg,
                crop_box=first_box,
                clusters=clusters,
                is_full_image=bool(is_full_flag),
                changed=(count > 0),
                n_rects=0 if is_full_flag else count,
                meta=meta,
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op in (OP_HYBRID_FRAME, OP_HYBRID_AND_INFER):
            if len(body) < CROP_BOX.size:
                raise ValueError("short hybrid packet")
            is_full_flag, _, cx, cy, cw, ch = CROP_BOX.unpack_from(body, 0)
            pos = CROP_BOX.size
            meta = None
            if op == OP_HYBRID_AND_INFER:
                (mlen,) = META_LEN.unpack_from(body, pos)
                pos += META_LEN.size
                meta = json.loads(bytes(body[pos : pos + mlen]).decode("utf-8"))
                pos += mlen
            jpg = bytes(body[pos:])
            self.seq = seq
            return DecodedPacket(
                op=op,
                flags=flags,
                width=w,
                height=h,
                seq=seq,
                base_seq=base_seq,
                t_capture_ns=t_cap,
                t_send_ns=t_send,
                jpeg_bytes=jpg,
                crop_box=(cx, cy, cw, ch),
                is_full_image=bool(is_full_flag),
                changed=(cw > 0 and ch > 0),
                n_rects=0 if is_full_flag else 1,
                meta=meta,
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op in (OP_JPEG_FRAME, OP_JPEG_AND_INFER):
            pos = 0
            meta = None
            if op == OP_JPEG_AND_INFER:
                (mlen,) = META_LEN.unpack_from(body, 0)
                pos = META_LEN.size
                meta = json.loads(bytes(body[pos : pos + mlen]).decode("utf-8"))
                pos += mlen
            jpg = bytes(body[pos:])
            self.seq = seq
            return DecodedPacket(
                op=op,
                flags=flags,
                width=w,
                height=h,
                seq=seq,
                base_seq=base_seq,
                t_capture_ns=t_cap,
                t_send_ns=t_send,
                jpeg_bytes=jpg,
                changed=True,
                meta=meta,
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op not in (OP_FRAME_KEY, OP_FRAME_DELTA, OP_FRAME_AND_INFER):
            raise ValueError(f"unknown op {op}")

        if len(body) < DIGEST_LEN:
            raise ValueError("missing digest")
        expected_digest = bytes(body[:DIGEST_LEN])
        pos = DIGEST_LEN
        meta = None
        if op == OP_FRAME_AND_INFER:
            (mlen,) = META_LEN.unpack_from(body, pos)
            pos += META_LEN.size
            meta = json.loads(bytes(body[pos : pos + mlen]).decode("utf-8"))
            pos += mlen
            is_key = bool(flags & FLAG_IS_KEY)
        else:
            is_key = (op == OP_FRAME_KEY) or bool(flags & FLAG_IS_KEY)

        payload = body[pos:]
        raw = lz4.block.decompress(bytes(payload)) if (flags & FLAG_LZ4) else bytes(payload)

        n_rects = 0
        changed = False
        if is_key:
            expected_len = h * w * 4
            if len(raw) != expected_len:
                raise ValueError(f"keyframe size mismatch: {len(raw)} != {expected_len}")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
            if self.frame is None or self.frame.shape != (h, w, 4):
                self.frame = arr.copy()
            else:
                np.copyto(self.frame, arr)
            changed = True
        else:
            if self.frame is None or self.frame.shape != (h, w, 4) or base_seq != self.seq:
                raise ValueError(f"delta base mismatch: base={base_seq}, server={self.seq}")
            n_rects = struct.unpack_from("!H", raw, 0)[0]
            offset = 2
            if n_rects > 0:
                rects = np.frombuffer(raw, dtype=">u2", count=n_rects * 4, offset=offset).reshape(n_rects, 4)
                offset += n_rects * 8
                buf = memoryview(raw)
                for x, y, rw, rh in rects.tolist():
                    nbytes = rw * rh * 4
                    patch = np.frombuffer(buf[offset : offset + nbytes], dtype=np.uint8).reshape(rh, rw, 4)
                    self.frame[y : y + rh, x : x + rw] = patch
                    offset += nbytes
                if offset != len(raw):
                    raise ValueError(f"trailing delta bytes: {offset} != {len(raw)}")
                changed = True

        if frame_digest(self.frame) != expected_digest:
            self.frame = None
            self.seq = 0
            raise ValueError("reconstructed frame digest mismatch")
        self.seq = seq
        return DecodedPacket(
            op=op,
            flags=flags,
            width=w,
            height=h,
            seq=seq,
            base_seq=base_seq,
            t_capture_ns=t_cap,
            t_send_ns=t_send,
            frame=self.frame,
            changed=changed,
            n_rects=n_rects,
            meta=meta,
            decode_ms=(time.perf_counter_ns() - t0) / 1e6,
        )
