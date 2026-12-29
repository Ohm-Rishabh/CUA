"""Warm codec and ordered-stream replay. Timings exclude fixture generation. No desktop input."""

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from replay import sequence

from .codec import ACK, Receiver
from .link import ROOT, Link
from .loop import stats
from .pipeline import Upload
from .sender import Sender


def viewport(im, d):
    if len(d) == 1 and d[0][2] * d[0][3] > im.shape[0] * im.shape[1] // 4:
        return d[0]
    return None


def bench(frames, mode, tile, borrow):
    # Direct comparison is deliberately outside codec timers and uses all channels.
    s = Sender(mode, tile)
    r = Receiver(None)
    rows = []
    for name, im, d, _ in frames:
        start = time.perf_counter()
        p = s.prepare(im, owned=borrow, viewport=viewport(im, d))
        mid = time.perf_counter()
        res = s.acknowledge(r.handle(p.data).pack())
        done = time.perf_counter()
        assert res.code == ACK and np.array_equal(im, r.cache.canvas), name
        rows.append(
            {
                "name": name,
                "bytes": len(p.data) + 4,
                "kind": p.kind,
                "move": p.move,
                "patches": p.rects,
                "encode": (mid - start) * 1000,
                "decode": (done - mid) * 1000,
                "ms": (done - start) * 1000,
            }
        )
    return {
        "mode": mode,
        "tile": tile,
        "owned": borrow,
        "size": sum(i["bytes"] for i in rows),
        "stats": {
            key: stats([r[key] for r in rows]) for key in ["encode", "decode", "bytes", "ms"]
        },
        "rows": rows,
    }


class Delay:
    """Local-only sensitivity test: delay ACK availability until at least one configured RTT.
    Not a network emulator: no loss, bandwidth shaping or competition, time is a floor."""

    def __init__(self, link, ms):
        self.link = link
        self.dt = ms / 1000
        self.queue = deque()

    def send(self, packet):
        self.queue.append(time.monotonic() + self.dt)
        self.link.send(packet)

    def receive(self):
        data = self.link.receive()
        due = self.queue.popleft()
        while time.monotonic() < due:
            os.sched_yield()
        return data


def stream(frames, link, window=4, delay=0, mux=False, tile=64):
    s = Upload(Delay(link, delay) if delay else link, window, mode="move", tile=tile)
    surface = 0
    start = time.monotonic()
    for name, image, d, _ in frames:
        if mux and name.startswith("switch_"):
            surface = 1 - surface
        s.put(surface, image, name, viewport=viewport(image, d), owned=True)
    s.drain()
    elapsed = time.monotonic() - start
    assert s.acked == len(frames)
    return {
        "window": window,
        "minimum_ack_ms": delay,
        "multi_surface": mux,
        "frames": s.acked,
        "seconds": round(elapsed, 5),
        "fps": round(s.acked / elapsed, 2),
        "bytes": sum(r["bytes"] for r in s.rows),
        "retries": s.recoveries,
        "encode_send": stats([r["encode_and_write_ms"] for r in s.rows if "ack_ms" in r]),
        "observed_ack": stats([r["ack_ms"] for r in s.rows if "ack_ms" in r]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "results/sweep.json")
    p.add_argument("--ssh", action="store_true")
    a = p.parse_args()
    frames = list(sequence())
    out = {"codec": [], "stream": []}
    if a.smoke:
        frames = frames[:5] + frames[30:32]
    if not a.ssh:
        variants = [("move", 64, False), ("move", 64, True)]
        if not a.smoke:
            variants += [("move", k, True) for k in (16, 32, 128, 256)] + [
                (m, 64, True) for m in ("delta", "delta-lz4", "lz4", "zstd", "raw")
            ]
        for m, k, owned in variants:
            r = bench(frames, m, k, owned)
            out["codec"].append(r)
            print(m, k, owned, r["size"], r["stats"]["ms"], flush=True)
    vm = (ROOT / "vm-id").read_text().strip() if a.ssh else None
    with Link("ssh" if a.ssh else "child", vm) as link:
        link.ping()
        for delay in [0] if a.ssh or a.smoke else [0, 40]:
            for window, mux in [(1, False), (2, False), (4, False), (8, False), (4, True)]:
                r = stream(frames, link, window, delay, mux)
                out["stream"].append(r)
                print("window", window, delay, mux, r["fps"], r["bytes"], flush=True)
    a.out.write_text(json.dumps(out, indent=2))
