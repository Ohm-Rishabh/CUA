"""Ultra-fast binary wire protocol and incremental BGRA tile delta codec.

Zero JSON on the upload hot path. Designed for hardware-scaled ScreenCaptureKit
frames (e.g. 560x364 BGRA = 815 KB raw -> 1-15 KB LZ4 deltas) + 16 kHz PCM audio.
"""
from __future__ import annotations

import ctypes as C
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import lz4.block
import numpy as np
import xxhash

# Packet ops
OP_PING = 1
OP_FRAME_KEY = 2
OP_FRAME_DELTA = 3
OP_AUDIO = 4
OP_INFER = 5
OP_FRAME_AND_INFER = 6

# Flags
FLAG_LZ4 = 1 << 0
FLAG_USE_AUDIO = 1 << 1
FLAG_AUTO_INFER = 1 << 2

# Header: op(u8), flags(u8), width(u16), height(u16), seq(u32), base_seq(u32),
#         t_capture_ns(u64), t_send_ns(u64)  => 30 bytes
HEADER = struct.Struct("!BBHHIIQQ")
DIGEST_LEN = 16
RECT_STRUCT = struct.Struct("!HHHH")
INFER_REQ = struct.Struct("!BBH")  # max_tokens(u8), use_audio(u8), prompt_len(u16)
MAX_PACKET = 16 * 1024 * 1024

_DIFF_FN = None


def _load_diff_dylib():
    global _DIFF_FN
    if _DIFF_FN is not None:
        return _DIFF_FN
    candidates = [
        Path(__file__).resolve().parent / "diff.dylib",
        Path(__file__).resolve().parent.parent / "fivt" / "wire" / "diff.dylib",
    ]
    for p in candidates:
        if p.is_file():
            try:
                lib = C.CDLL(str(p))
                fn = lib.fv_diff
                fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
                fn.restype = C.c_int
                _DIFF_FN = fn
                return fn
            except OSError:
                continue
    _DIFF_FN = False
    return False


def frame_digest(bgra: np.ndarray) -> bytes:
    return xxhash.xxh3_128_digest(memoryview(bgra).cast("B"))


def pack_ping(seq: int, t_send_ns: int | None = None) -> bytes:
    if t_send_ns is None:
        t_send_ns = time.perf_counter_ns()
    return HEADER.pack(OP_PING, 0, 0, 0, seq, 0, t_send_ns, t_send_ns)


def pack_audio(seq: int, pcm_int16: bytes, t_capture_ns: int | None = None) -> bytes:
    now = time.perf_counter_ns()
    return HEADER.pack(OP_AUDIO, 0, 0, 0, seq, 0, t_capture_ns or now, now) + pcm_int16


def pack_infer(
    seq: int,
    max_tokens: int = 8,
    use_audio: bool = False,
    prompt: str = "",
    t_capture_ns: int | None = None,
) -> bytes:
    now = time.perf_counter_ns()
    pbytes = prompt.encode("utf-8")
    body = INFER_REQ.pack(max_tokens, 1 if use_audio else 0, len(pbytes)) + pbytes
    flags = FLAG_USE_AUDIO if use_audio else 0
    return HEADER.pack(OP_INFER, flags, 0, 0, seq, 0, t_capture_ns or now, now) + body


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
    """Lossless BGRA tile delta encoder with C++ NEON diff + LZ4 block compression."""

    def __init__(self, tile: int = 32, key_interval: int = 120, use_native_diff: bool = True):
        self.tile = tile
        self.key_interval = key_interval
        self.diff_fn = _load_diff_dylib() if use_native_diff else False
        self.ref: np.ndarray | None = None
        self.seq = 0
        self._zero_blit = np.zeros(6, dtype=np.int32)
        self._pool: np.ndarray | None = None

    def reset(self):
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
            if n > 2048:
                return None
            return self._pool[:n]

        # Fast vectorized NumPy fallback on 32-bit pixels
        cur32 = frame.view(np.uint32).reshape(h, w)
        ref32 = self.ref.view(np.uint32).reshape(h, w)
        diff = cur32 != ref32
        if not diff.any():
            return np.empty((0, 4), dtype=np.int32)
        # Pad to tile multiples for fast block reduction
        gh = (h + t - 1) // t
        gw = (w + t - 1) // t
        ph, pw = gh * t, gw * t
        if ph != h or pw != w:
            padded = np.zeros((ph, pw), dtype=bool)
            padded[:h, :w] = diff
        else:
            padded = diff
        blocks = padded.reshape(gh, t, gw, t).any(axis=(1, 3))
        ys, xs = np.nonzero(blocks)
        if len(xs) > 2048:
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
        use_audio: bool = False,
        max_tokens: int = 8,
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
                n_rects = 0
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
        flags = 0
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
            flags |= FLAG_AUTO_INFER
            if use_audio:
                flags |= FLAG_USE_AUDIO
            op = OP_FRAME_AND_INFER
            # Prepend 4-byte infer suffix after digest: is_key(u8), max_tokens(u8), reserved(u16)
            meta = struct.pack("!BBH", 1 if is_key else 0, max_tokens, 0)
        else:
            op = OP_FRAME_KEY if is_key else OP_FRAME_DELTA
            meta = b""

        self.seq += 1
        if self.ref is None or self.ref.shape != bgra.shape:
            self.ref = bgra.copy()
        else:
            np.copyto(self.ref, bgra)

        t2 = time.perf_counter_ns()
        head = HEADER.pack(op, flags, w, h, self.seq, base_seq, t_capture_ns or t0, t2)
        pkt = head + digest + meta + payload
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
    changed: bool = False
    n_rects: int = 0
    audio_pcm: bytes | None = None
    max_tokens: int = 8
    use_audio: bool = False
    prompt: str = ""
    decode_ms: float = 0.0


class DeltaDecoder:
    """Lossless server-side BGRA framebuffer reconstructor."""

    def __init__(self):
        self.frame: np.ndarray | None = None
        self.seq = 0

    def reset(self):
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

        if op == OP_AUDIO:
            return DecodedPacket(
                op, flags, w, h, seq, base_seq, t_cap, t_send,
                audio_pcm=bytes(body),
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op == OP_INFER:
            if len(body) < INFER_REQ.size:
                raise ValueError("short infer request")
            max_tok, use_aud, plen = INFER_REQ.unpack_from(body, 0)
            prompt = bytes(body[INFER_REQ.size : INFER_REQ.size + plen]).decode("utf-8")
            return DecodedPacket(
                op, flags, w, h, seq, base_seq, t_cap, t_send,
                max_tokens=max_tok,
                use_audio=bool(use_aud),
                prompt=prompt,
                decode_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        if op not in (OP_FRAME_KEY, OP_FRAME_DELTA, OP_FRAME_AND_INFER):
            raise ValueError(f"unknown op {op}")

        if len(body) < DIGEST_LEN:
            raise ValueError("missing digest")
        expected_digest = bytes(body[:DIGEST_LEN])
        pos = DIGEST_LEN
        max_tok = 8
        use_aud = bool(flags & FLAG_USE_AUDIO)
        if op == OP_FRAME_AND_INFER:
            is_key_flag, max_tok, _ = struct.unpack_from("!BBH", body, pos)
            pos += 4
            is_key = bool(is_key_flag)
        else:
            is_key = op == OP_FRAME_KEY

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
                raise ValueError(f"delta base mismatch: got base={base_seq}, server seq={self.seq}")
            n_rects = struct.unpack_from("!H", raw, 0)[0]
            offset = 2
            if n_rects > 0:
                table_bytes = n_rects * 8
                rects = np.frombuffer(raw, dtype=">u2", count=n_rects * 4, offset=offset).reshape(n_rects, 4)
                offset += table_bytes
                buf = memoryview(raw)
                for x, y, rw, rh in rects.tolist():
                    nbytes = rw * rh * 4
                    patch = np.frombuffer(buf[offset : offset + nbytes], dtype=np.uint8).reshape(rh, rw, 4)
                    self.frame[y : y + rh, x : x + rw] = patch
                    offset += nbytes
                if offset != len(raw):
                    raise ValueError(f"delta trailing bytes: {offset} != {len(raw)}")
                changed = True

        actual_digest = frame_digest(self.frame)
        if actual_digest != expected_digest:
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
            max_tokens=max_tok,
            use_audio=use_aud,
            decode_ms=(time.perf_counter_ns() - t0) / 1e6,
        )
