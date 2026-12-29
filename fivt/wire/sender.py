"""Native conservative sender. A speculative move is only a predictor, never ground truth."""

import ctypes as C
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import lz4.block
import numpy as np
import zstandard as zstd

from .codec import (
    ABSTAIN,
    ACK,
    ACT,
    CLICK,
    DELTA,
    HEADER,
    KEY,
    LZ4,
    MAX_RECTS,
    RAW,
    REPEAT,
    RESYNC,
    VERIFY,
    ZERO,
    ZSTD,
    Invalid,
    Result,
    check_move,
    dimensions,
    fingerprint,
    require,
)

ROOT = Path(__file__).resolve().parent
_lib = C.CDLL(str(ROOT / "diff.dylib"))
_scroll = _lib.fv_scroll
_scroll.argtypes = [C.c_void_p, C.c_void_p] + [C.c_int] * 6
_scroll.restype = C.c_int
_diff = _lib.fv_diff
_diff.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
_diff.restype = C.c_int


def translation(region, dx, dy):
    """Translate the still-visible part of a viewport. +x right, +y down, all in backing pixels."""
    x, y, w, h = map(int, region)
    dx = int(dx)
    dy = int(dy)
    if not (dx or dy) or abs(dx) >= w or abs(dy) >= h:
        return ZERO
    return x + max(dx, 0), y + max(dy, 0), w - abs(dx), h - abs(dy), dx, dy


def infer_vertical(old, frame, box, limit=800):
    """Estimate from row signatures, reject weak support. Sender still compares every pixel."""
    x, y, w, h = box
    if x < 0 or y < 0 or w < 64 or h < 96 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return ZERO
    limit = min(int(limit), h * 2 // 3)
    if limit < 1:
        return ZERO
    if old.shape != frame.shape or not old.flags.c_contiguous or not frame.flags.c_contiguous:
        return ZERO
    dy = _scroll(frame.ctypes.data, old.ctypes.data, frame.shape[1], x, y, w, h, limit)
    return translation(box, 0, dy)


@dataclass
class Pending:
    number: int
    digest: bytes
    image: np.ndarray
    op: int
    kind: int
    rects: int
    move: tuple
    data: bytes
    start: float


class Sender:
    def __init__(self, mode="delta", tile=64, interval=600):
        require(mode in ("raw", "zstd", "lz4", "delta", "move", "delta-lz4", "delta-zstd"), "mode")
        require(tile in (16, 32, 64, 128, 256), "tile")
        self.mode = mode
        self.tile = tile
        self.interval = interval
        self.sid = secrets.randbits(63) or 1
        self.ref = None
        self.base = 0
        self.seq = 0
        self.pending = None
        self.z = zstd.ZstdCompressor(level=1)
        self.pool = None

    def reset(self):
        self.ref = None
        self.base = 0
        self.pending = None

    def diff(self, image, move):
        h, w = image.shape[:2]
        t = self.tile
        capacity = ((w + t - 1) // t) * ((h + t - 1) // t)
        if self.pool is None or len(self.pool) < capacity:
            self.pool = np.empty((capacity, 4), np.int32)
        blit = np.array(move, np.int32)
        n = _diff(
            image.ctypes.data,
            self.ref.ctypes.data,
            w,
            h,
            t,
            blit.ctypes.data,
            self.pool.ctypes.data,
        )
        if n > min(4096, MAX_RECTS):
            return None
        if n == 0:
            return 0, b""
        rects = self.pool[:n]
        area = int(rects[:, 2] @ rects[:, 3])
        if area > 0.65 * h * w:
            return None
        # One descriptor table, then concatenated row-major BGRA rectangles.
        payload = [rects.astype(">u2").tobytes()]
        for x, y, rw, rh in rects.tolist():
            payload.append(np.ascontiguousarray(image[y : y + rh, x : x + rw]).tobytes())
        return n, b"".join(payload)

    def prepare(self, image, op=VERIFY, move=ZERO, viewport=None, owned=False):
        start = time.monotonic()
        require(self.pending is None, "unacknowledged reference")
        require(op in (ACT, VERIFY), "bad op")
        require(
            image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 4, "BGRA8 expected"
        )
        h, w = image.shape[:2]
        dimensions(h, w)
        # Freeze capture lifetime before a surface can be reused by the compositor.
        if owned:
            require(
                image.flags.owndata and image.flags.c_contiguous and image.flags.aligned,
                "owned contiguous frame required",
            )
        else:
            image = image.copy(order="C")
        image.flags.writeable = False
        self.seq += 1
        seq = self.seq
        digest = fingerprint(image)
        full = (
            self.mode in ("raw", "zstd", "lz4")
            or self.ref is None
            or self.ref.shape != image.shape
            or seq != self.base + 1
            or (self.interval and seq % self.interval == 0)
        )
        if not full:
            if self.mode == "move" and viewport is not None and move == ZERO:
                move = infer_vertical(self.ref, image, viewport)
            if self.mode != "move":
                move = ZERO
            move = tuple(map(int, move))
            check_move(move, w, h)
            delta = self.diff(image, move)
            if delta is None:
                full = True
        if full:
            move = ZERO
            kind = KEY
            n = 0
            raw = memoryview(image).cast("B")
            base = 0
        else:
            n, raw = delta
            kind = DELTA if n or move != ZERO else REPEAT
            base = self.base
        codec = RAW
        data = raw
        if self.mode != "raw" and len(raw) > 48:
            if self.mode in ("lz4", "delta-lz4"):
                compressed = lz4.block.compress(raw, store_size=False)
                candidate = LZ4
            else:
                compressed = self.z.compress(raw)
                candidate = ZSTD
            if len(compressed) < len(raw):
                codec = candidate
                data = compressed
        header = HEADER.pack(
            b"FVT1",
            kind,
            codec,
            op,
            0,
            self.sid,
            seq,
            base,
            w,
            h,
            n,
            len(raw),
            len(data),
            *move,
            digest,
        )
        self.pending = Pending(
            seq, digest, image, op, kind, n, move, b"".join([header, data]), start
        )
        return self.pending

    def acknowledge(self, data):
        p = self.pending
        require(p is not None, "no pending packet")
        self.pending = None
        try:
            r = Result.parse(data)
            require(r.stream == self.sid and r.seq == p.number, "stale or cross-stream reply")
            if r.code == RESYNC:
                self.reset()
                return r
            require(r.digest == p.digest, "wrong receiver digest")
            require(
                (p.op == VERIFY and r.code == ACK) or (p.op == ACT and r.code in (CLICK, ABSTAIN)),
                "unexpected response",
            )
            if r.code == CLICK:
                require(0 <= r.x < p.image.shape[1] and 0 <= r.y < p.image.shape[0], "out of range")
            else:
                require((r.x, r.y) == (-1, -1), "unexpected coordinates")
        except Invalid:
            self.reset()
            raise
        self.ref = p.image
        self.base = p.number
        return r
