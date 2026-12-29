"""End-to-end: synthetic frames or own native app -> verified remote pixels -> action -> feedback."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .codec import ACT, CLICK, RESYNC, VERIFY, Invalid, require
from .link import ROOT, Link
from .sender import Sender


def stats(values):
    if not len(values):
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(float(np.mean(values)), 4),
        **{f"p{k}": round(float(np.percentile(values, k)), 4) for k in [50, 95, 99]},
    }


class RoundTrip:
    def __init__(self, link, mode="move", tile=64):
        self.multi = None
        if mode == 'multi':
            from .reuse import References
            self.multi = References(link, tile=tile)
        else:
            self.sender = Sender(mode, tile)
        self.link = link
        self.rows = []
        self.recoveries = 0

    def send(self, bgra, op=VERIFY, **kwargs):
        if self.multi is not None:
            ack = self.multi.send('default', bgra, op, **kwargs)
            self.recoveries = self.multi.recoveries
            self.rows = self.multi.rows
            return ack
        start = monotonic()
        for i in range(2):
            p = self.sender.prepare(bgra, op, **kwargs)
            t = monotonic()
            try:
                reply = self.link.call(p.data)
                ack = self.sender.acknowledge(reply)
            except Exception:
                self.sender.reset()
                raise
            end = monotonic()
            self.rows.append(
                {
                    "seq": p.number,
                    "kind": p.kind,
                    "rects": p.rects,
                    "move": p.move,
                    "code": ack.code,
                    "bytes": len(p.data) + 4,
                    "encode_ms": (t - p.start) * 1000,
                    "rpc_ms": (end - t) * 1000,
                    "decode_ms": ack.decode_us / 1000,
                    "model_ms": ack.model_us / 1000,
                    "total_ms": (end - start) * 1000,
                    "other_ms": (end - t) * 1000 - (ack.decode_us + ack.model_us) / 1000,
                }
            )
            if ack.code != RESYNC:
                return ack
            self.recoveries += 1
        raise Invalid("resync failed twice")

    def report(self):
        out = {
            k: stats([r[k] for r in self.rows])
            for k in (
                "bytes",
                "encode_ms",
                "rpc_ms",
                "decode_ms",
                "model_ms",
                "other_ms",
                "total_ms",
            )
        }
        out.update(
            total_bytes=sum(r["bytes"] for r in self.rows),
            recoveries=self.recoveries,
            rows=self.rows,
        )
        return out


def panel(link, rounds, mode):
    from .panel.source import run

    transport = RoundTrip(link, mode)
    last = 0

    def decide(bgra, revision, age_ms):
        nonlocal last
        require(revision == last + 1 and age_ms < 1000, "old frame")
        last = revision
        t = monotonic()
        r = transport.send(bgra, ACT, owned=True)
        require(
            r.code == CLICK and age_ms + (monotonic() - t) * 1000 < 1000, "expired or abstained"
        )
        return r.x, r.y

    result = run(rounds, decide)
    result["transport"] = transport.report()
    for field in ["capture_ms", "frame_to_action_ms", "action_to_feedback_ms", "cycle_ms"]:
        result[field] = stats([r[field] for r in result["rows"] if field in r])
    print(
        "panel",
        result["status"],
        result["verified"],
        "/",
        rounds,
        "frame to click ms",
        result["frame_to_action_ms"],
        "cycle",
        result["cycle_ms"],
        flush=True,
    )
    return result


def traces(link, mode, short):
    from replay import sequence

    t = RoundTrip(link, mode)
    names = []
    for name, im, dirty, target in sequence():
        if short and name not in (
            "initial",
            "1px_0",
            "1px_1",
            "hover_save",
            "type_06",
            "popup_far",
            "popup_remove",
            "scroll_00",
            "scroll_01",
            "switch_terminal",
        ):
            continue
        # No oracle coordinates are needed. A scroll's viewport may be given by an app; this trace
        # uses the reported broad damage as a candidate region, not its actual displacement.
        hint = (
            dirty[0]
            if len(dirty) == 1 and dirty[0][2] * dirty[0][3] > im.shape[0] * im.shape[1] // 4
            else None
        )
        r = t.send(im, viewport=hint, owned=True)
        require(r.code == 0, "verifier failed")
        names.append(name)
        t.rows[-1]["name"] = name
    result = t.report()
    result["frames"] = len(names)
    print(
        "replay",
        mode,
        len(names),
        "frames",
        result["total_bytes"],
        "bytes",
        "median/p95 ms",
        result["total_ms"],
        flush=True,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--link", choices=["child", "ssh", "exec"], default="child")
    ap.add_argument("--vm")
    ap.add_argument("--panel-mode", choices=("move","multi","zstd"),default="move")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--replay", choices=["none", "short", "full"], default="none")
    ap.add_argument("--modes", nargs="+", default=["zstd", "delta", "move"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pings", type=int, default=10)
    a = ap.parse_args()
    vm = a.vm or ((ROOT / "vm-id").read_text().strip() if a.link != "child" else None)
    out = a.out or ROOT / "results" / (a.link + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {"link": a.link, "vm": vm}

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(out)

    with Link(a.link, vm) as connection:
        cold = connection.ping()
        ping = [connection.ping() for _ in range(a.pings)]
        results.update(cold_ms=cold, warm_ping_ms=stats(ping))
        save()
        print("transport", a.link, "ping", stats(ping), flush=True)
        if a.rounds:
            results["panel"] = panel(connection, a.rounds, a.panel_mode)
            save()
        if a.replay != "none":
            for mode in a.modes:
                results[mode] = traces(connection, mode, a.replay == "short")
                save()
    print("Results:", out)
    if a.rounds and not results["panel"]["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
