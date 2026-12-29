"""FVT1 lossless BGRA8. No model assumptions. Reliable ordered byte stream, per-session ACKs."""

import struct
from dataclasses import dataclass

import lz4.block
import numpy as np
import xxhash
import zstandard as zstd

# magic, kind, codec, request, reserved, stream, seq, base, W,H,rect count,raw length,wire length, move dest, delta, expected image hash
HEADER = struct.Struct("!4sBBBBQQQHHIIIHHHHhh16s")
RECT = struct.Struct("!HHHH")
REPLY = struct.Struct("!4sQQBii16sII")  # kind: ACK, CLICK, RESYNC, ABSTAIN; microseconds
LENGTH = struct.Struct("!I")
KEY, DELTA, REPEAT = 1, 2, 3
RAW, LZ4, ZSTD = 0, 1, 2
VERIFY, ACT = 0, 1
ACK, CLICK, RESYNC, ABSTAIN = 0, 1, 2, 3
MAX_PIXELS = 24_000_000
MAX_RECTS = 32768
MAX_DATA = 4 * MAX_PIXELS + MAX_RECTS * RECT.size
MAX_FRAME = MAX_DATA + HEADER.size + 64
ZERO = (0, 0, 0, 0, 0, 0)


class Invalid(ValueError):
    pass


def require(test, msg):
    if not test:
        raise Invalid(msg)


def fingerprint(data):
    return xxhash.xxh3_128_digest(data)


def dimensions(h, w):
    require(0 < h <= 16384 and 0 < w <= 16384 and h * w <= MAX_PIXELS, "invalid image dimensions")


def inside(x, y, w, h, W, H):
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= W and y + h <= H


def check_move(move, W, H):
    if move == ZERO:
        return
    x, y, w, h, dx, dy = move
    require(
        inside(x, y, w, h, W, H) and inside(x - dx, y - dy, w, h, W, H) and (dx or dy),
        "invalid copy",
    )


@dataclass(frozen=True)
class Observation:
    stream: int
    seq: int
    op: int
    pixels: np.ndarray  # read-only, borrowed until next packet
    damage: tuple
    digest: bytes
    kind: int


class Decoder:
    def __init__(self):
        self.stream = None
        self.seq = 0
        self.canvas = None
        self.z = zstd.ZstdDecompressor(max_window_size=131072)

    def apply(self, packet):
        require(HEADER.size <= len(packet) <= MAX_FRAME, "short or oversized packet")
        magic, kind, codec, op, flags, sid, seq, base, w, h, n, rawlen, data_len, *tail = (
            HEADER.unpack_from(packet)
        )
        move = tuple(tail[:6])
        digest = tail[6]
        require(
            magic == b"FVT1" and not flags and op in (VERIFY, ACT) and sid and seq,
            "bad version or request",
        )
        require(self.stream in (None, sid) and seq > self.seq, "wrong stream or old packet")
        dimensions(h, w)
        check_move(move, w, h)
        require(
            n <= MAX_RECTS
            and n * 8 <= rawlen <= w * h * 4 + n * 8
            and data_len == len(packet) - HEADER.size,
            "bad length",
        )
        if kind == KEY:
            require(base == 0 and n == 0 and rawlen == w * h * 4 and move == ZERO, "bad keyframe")
        else:
            require(
                kind in (DELTA, REPEAT)
                and self.canvas is not None
                and self.canvas.shape == (h, w, 4)
                and base == self.seq
                and seq == base + 1,
                "missing base",
            )
            require((kind == REPEAT) == (n == 0 and move == ZERO), "bad repeat")
        buf = memoryview(packet)[HEADER.size :]
        try:
            if codec == ZSTD:
                require(zstd.frame_content_size(buf) == rawlen, "unexpected Zstd size")
                buf = memoryview(
                    self.z.decompress(buf, max_output_size=rawlen, allow_extra_data=False)
                )
            elif codec == LZ4:
                buf = memoryview(lz4.block.decompress(buf, uncompressed_size=rawlen))
            else:
                require(codec == RAW, "bad codec")
        except (zstd.ZstdError, lz4.block.LZ4BlockError, OverflowError) as err:
            raise Invalid("decompression failed") from err
        require(len(buf) == rawlen, "unpacked size")
        damage = []
        if kind == KEY:
            canvas = np.frombuffer(buf, np.uint8).reshape(h, w, 4).copy()
            damage = [(0, 0, w, h)]
        else:
            canvas = self.canvas
            offset = n * 8
            patches = []
            for i in range(n):
                x, y, rw, rh = RECT.unpack_from(buf, i * 8)
                end = offset + 4 * rw * rh
                require(inside(x, y, rw, rh, w, h) and end <= rawlen, "invalid patch")
                patches.append((x, y, rw, rh, offset, end))
                offset = end
            require(offset == rawlen, "unclaimed bytes")
            # Once writes start, no model may observe this cache until its final hash passes.
            self.canvas = None
            if move != ZERO:
                x, y, rw, rh, dx, dy = move
                canvas[y : y + rh, x : x + rw] = canvas[
                    y - dy : y - dy + rh, x - dx : x - dx + rw
                ].copy()
                damage.append((x, y, rw, rh))
            for x, y, rw, rh, off, end in patches:
                canvas[y : y + rh, x : x + rw] = np.frombuffer(buf[off:end], np.uint8).reshape(
                    rh, rw, 4
                )
                damage.append((x, y, rw, rh))
        require(fingerprint(canvas) == digest, "reconstruction mismatch")
        self.stream = sid
        self.seq = seq
        self.canvas = canvas
        view = canvas.view()
        view.setflags(write=False)
        return Observation(sid, seq, op, view, tuple(damage), digest, kind)


@dataclass(frozen=True)
class Result:
    stream: int
    seq: int
    code: int
    x: int
    y: int
    digest: bytes
    decode_us: int
    model_us: int

    def pack(self):
        return REPLY.pack(
            b"ACK1",
            self.stream,
            self.seq,
            self.code,
            self.x,
            self.y,
            self.digest,
            self.decode_us,
            self.model_us,
        )

    @staticmethod
    def parse(data):
        require(len(data) == REPLY.size, "bad response size")
        magic, *fields = REPLY.unpack(data)
        require(magic == b"ACK1", "bad response version")
        return Result(*fields)


class Receiver:
    def __init__(self, model):
        self.cache = Decoder()
        self.model = model

    def handle(self, packet):
        from time import perf_counter_ns as clock

        t = clock()
        try:
            obs = self.cache.apply(packet)
        except Invalid:
            sid, seq = HEADER.unpack_from(packet)[5:7] if len(packet) >= HEADER.size else (0, 0)
            return Result(sid, seq, RESYNC, -1, -1, bytes(16), (clock() - t) // 1000, 0)
        m = clock()
        code = ACK
        xy = (-1, -1)
        if obs.op == ACT:
            ans = self.model(obs)
            if ans is None:
                code = ABSTAIN
            else:
                x, y = ans
                require(
                    type(x) is int
                    and type(y) is int
                    and 0 <= x < obs.pixels.shape[1]
                    and 0 <= y < obs.pixels.shape[0],
                    "bad model coordinates",
                )
                code = CLICK
                xy = x, y
        return Result(
            obs.stream, obs.seq, code, *xy, obs.digest, (m - t) // 1000, (clock() - m) // 1000
        )
