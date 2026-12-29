import unittest
from dataclasses import replace

import numpy as np

from .codec import (
    ABSTAIN,
    ACK,
    ACT,
    CLICK,
    HEADER,
    KEY,
    REPEAT,
    RESYNC,
    Invalid,
    Receiver,
)
from .policy import decide
from .receiver import Sessions
from .sender import Sender, infer_vertical, translation
from .test_policy import GREEN, board, button


def image():
    a = board()
    button(a, 80, 40, 100, 90, GREEN)
    return a


class Cache(unittest.TestCase):
    def check(self, s, r, a, **kw):
        p = s.prepare(a, **kw)
        reply = s.acknowledge(r.handle(p.data).pack())
        self.assertNotEqual(reply.code, RESYNC)
        self.assertTrue(np.array_equal(a, r.cache.canvas))
        self.assertEqual(a.tobytes(), r.cache.canvas.tobytes())
        return p

    def test_tiny_edits_and_wrong_hints(self):
        rng = np.random.default_rng(570)
        for tile in [16, 32, 64, 128, 256]:
            for w, h in [(1, 1), (11, 30), (127, 65), (384, 217), (777, 521)]:
                s = Sender("move", tile, interval=13)
                r = Receiver(None)
                base = rng.integers(256, size=(h, w + 3, 4), dtype=np.uint8)[:, :w]
                self.assertEqual(self.check(s, r, base).kind, KEY)
                self.assertEqual(self.check(s, r, base).kind, REPEAT)
                for i in range(24):
                    if i % 3 == 0:
                        base[rng.integers(h), rng.integers(w), rng.integers(4)] ^= 1
                        base[-1, -1, 3] ^= 1
                    elif i % 3 == 1:
                        base[: min(20, h), : min(12, w)] = rng.integers(256, size=4, dtype=np.uint8)
                    else:
                        base[:] = np.roll(base, (-2, 3), axis=(0, 1))
                    # Many intentionally false moves, including simultaneous changes outside the predicted area.
                    dx, dy = map(int, rng.integers(-8, 9, size=2))
                    move = translation((0, 0, w, h), dx, dy)
                    p = self.check(s, r, base, move=move)
                    if p.number % 13 == 0:
                        self.assertEqual(p.kind, KEY)

    def test_overlap_copy(self):
        rng = np.random.default_rng(991)
        a = rng.integers(256, size=(480, 720, 4), dtype=np.uint8)
        for dx, dy in [(0, 21), (0, -111), (-23, 0), (43, -26)]:
            s = Sender("move")
            r = Receiver(None)
            self.check(s, r, a)
            b = a.copy()
            b[35:430, 60:612] = np.roll(a[35:430, 60:612], (dy, dx), axis=(0, 1))
            b[20:31, 50:107] = 0
            b[155, 372] = 121
            hint = translation((60, 35, 552, 395), dx, dy)
            if not dx:
                self.assertEqual(infer_vertical(a, b, (60, 35, 552, 395)), hint)
            p = self.check(s, r, b, move=hint)
            self.assertEqual(p.move, hint)

    def test_missed_region_not_lost(self):
        a = image()
        s = Sender("move")
        r = Receiver(None)
        self.check(s, r, a)
        a[-1, -1, 0] ^= 2
        a[0, 0, 1] ^= 1
        self.check(s, r, a, move=translation((100, 90, 112, 99), 0, -5))
        self.assertEqual(self.check(s, r, a[:14, :14]).kind, KEY)

    def test_loss_and_restart(self):
        a = image()
        s = Sender()
        r = Receiver(None)
        self.check(s, r, a)
        a[1, 1] ^= 1
        p = s.prepare(a)
        with self.assertRaises(Invalid):
            s.prepare(a)
        s.reset()
        self.assertEqual(self.check(s, r, a).kind, KEY)
        self.assertEqual(r.handle(p.data).code, RESYNC)
        r = Receiver(None)
        a[-1, -1] = 42
        p = s.prepare(a)
        self.assertEqual(s.acknowledge(r.handle(p.data).pack()).code, RESYNC)
        self.assertEqual(self.check(s, r, a).kind, KEY)

    def test_duplicate_request_no_action(self):
        calls = []

        def model(o):
            calls.append(o.seq)
            self.assertFalse(o.pixels.flags.writeable)
            return decide(o.pixels)

        a = image()
        s = Sender()
        r = Receiver(model)
        p = s.prepare(a, ACT)
        ok = r.handle(p.data)
        self.assertEqual((ok.code, ok.x, ok.y), (CLICK, 130, 85))
        self.assertEqual(r.handle(p.data).code, RESYNC)
        s.acknowledge(ok.pack())
        self.assertEqual(calls, [1])
        with self.assertRaises(Invalid):
            s.acknowledge(ok.pack())

    def test_bad_cache_and_payload(self):
        a = image()
        s = Sender()
        calls = []
        r = Receiver(lambda o: calls.append(o.seq))
        self.check(s, r, a)
        r.cache.canvas[2, 1, 0] ^= 8
        for what in [
            "cache",
            "payload",
            "incomplete",
            "bad_base",
            "bad_move",
            "oversized",
            "bad_codec",
        ]:
            a[4, 2, 0] ^= 1
            p = s.prepare(a, ACT)
            b = bytearray(p.data)
            fields = list(HEADER.unpack_from(b))
            if what == "payload":
                b[-1] ^= 42
            if what == "incomplete":
                b.pop()
            if what == "bad_base":
                fields[7] += 1
            if what == "bad_move":
                fields[13:19] = [0, 0, 3, 4, 5, 0]
            if what == "oversized":
                fields[11] = 2**31
            if what == "bad_codec":
                fields[2] = 42
            HEADER.pack_into(b, 0, *fields)
            self.assertEqual(s.acknowledge(r.handle(b).pack()).code, RESYNC, what)
            self.assertEqual(self.check(s, r, a).kind, KEY)
        self.assertEqual(calls, [])

    def test_bad_replies_and_source_ownership(self):
        for fields in [
            {"seq": 5},
            {"stream": 0},
            {"digest": b"x" * 16},
            {"y": 33099},
            {"x": -1},
            {"code": ACK},
        ]:
            s = Sender()
            r = Receiver(lambda o: decide(o.pixels))
            a = image()
            p = s.prepare(a, ACT)
            a[:] = 100
            ok = r.handle(p.data)
            self.assertEqual(ok.code, CLICK)
            with self.assertRaises(Invalid):
                s.acknowledge(replace(ok, **fields).pack())
            self.assertIsNone(s.ref)
            self.assertEqual(self.check(s, r, a).kind, KEY)

    def test_session_isolation(self):
        service = Sessions()
        a = Sender()
        b = Sender()
        im = image()
        for s, img in [(a, im), (b, im[:25]), (a, im), (b, im[:25])]:
            reply = service.reply(s.prepare(img, ACT).data)
            self.assertEqual(s.acknowledge(reply).code, CLICK if s is a else ABSTAIN)

    def test_codecs_and_corruption(self):
        for mode in ["raw", "zstd", "lz4", "delta", "move", "delta-lz4"]:
            a = image()
            s = Sender(mode)
            r = Receiver(None)
            p = s.prepare(a)
            bad = bytearray(p.data)
            bad[-2] ^= 1
            # Corruption that changes only codec padding may decode to the identical image.
            reply = r.handle(bad)
            if reply.code != RESYNC:
                self.assertTrue(np.array_equal(a, r.cache.canvas))
            s.reset()
            self.check(s, r, a)
            a[3:5, 14:112] = 12
            self.check(s, r, a)


if __name__ == "__main__":
    unittest.main()
