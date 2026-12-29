"""Offline byte-level integration audit. No VM, no GUI and no direct desktop access."""

import hashlib
import io
import json
from pathlib import Path

from replay import sequence

from .audit import process
from .bench import viewport
from .codec import ABSTAIN, ACT, CLICK, DELTA, KEY, LENGTH, REPEAT, Receiver
from .receiver import infer
from .sender import Sender

ROOT = Path(__file__).parent


def check():
    hashes = []
    wire = io.BytesIO()
    enc = Sender("move")
    server = Receiver(infer)
    scroll = []
    sizes = []
    for name, im, dirty, _ in sequence():
        expected = hashlib.sha256(im).hexdigest()
        hashes.append(expected)
        p = enc.prepare(im, ACT, viewport=viewport(im, dirty), owned=True)
        wire.write(LENGTH.pack(len(p.data)))
        wire.write(p.data)
        sizes.append(len(p.data) + 4)
        r = enc.acknowledge(server.handle(p.data).pack())
        assert r.code in (ABSTAIN, CLICK)
        assert im.tobytes() == server.cache.canvas.tobytes(), name
        if name.startswith("scroll"):
            scroll.append(p.move[-1])
        if name.startswith("idle"):
            assert p.kind == REPEAT
        if name.startswith("1px"):
            assert p.kind == DELTA and len(p.data) + 4 == 92
        if name.startswith("switch_"):
            assert p.kind == KEY
    wire.seek(0)
    audit = process(wire)
    assert len(hashes) == 47 and audit["sha256"] == hashes
    assert scroll == [-24, -77, -172, -252, -209, 89, 185]
    return {
        "frames": len(hashes),
        "bytes": sum(sizes),
        "direct_equality": True,
        "independent_sha256": True,
        "scroll_pixels": scroll,
    }


def check_saved():
    def load(key):
        return json.loads((ROOT / "results" / (key + ".json")).read_text())

    replay = load("vm-live")
    vm = replay["move"]
    assert vm["frames"] == 47 and not vm["recoveries"]
    assert all(row["code"] == 0 for row in vm["rows"])
    clicks = 0
    for run in (load("exec-smoke"), replay):
        p = run["panel"]
        assert p["ok"] and p["rounds"] == p["clicks"] == p["verified"] and p["rejected"] == 0
        assert all(r["code"] == CLICK for r in p["transport"]["rows"])
        clicks += p["verified"]
    assert clicks == 17
    b = load("sweep")
    assert all(row["frames"] == 47 and not row["retries"] for row in b["stream"])
    return {
        "verified_vm_clicks": clicks,
        "matched_vm_frame_digests": 47,
        "vm_replay_bytes": vm["total_bytes"],
    }


if __name__ == "__main__":
    summary = {**check(), **check_saved()}
    assert summary["vm_replay_bytes"] == summary["bytes"]
    print(summary)
    (ROOT / "results" / "checks.json").write_text(json.dumps(summary, indent=2))
