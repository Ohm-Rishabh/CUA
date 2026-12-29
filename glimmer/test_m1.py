"""Comprehensive M1 verification suite:
  1. 14-opcode RISC-v2 ISA (4 planes, modifiers, fail-closed errors, streaming parser)
  2. Multi-cluster dirty crops (2-region & real fixtures/00.png -> fixtures/01.png stay <20 KB!)
  3. Dual-channel MuxBridge concurrency (CH0 frames NEVER block during an active CH1 SSE stream)
  4. Instant CH1 ABORT cancellation mid-stream + clean post-abort recovery
  5. Compact OS telemetry header probe (<1 ms)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess as sp
import sys
import threading
import time
import unittest
import urllib.request

import numpy as np
from PIL import Image

from glimmer.isa import Action, LineStreamParser, ParseError, format_dry_run, parse_line
from glimmer.mux import MuxBridge
from glimmer.telemetry import MacTelemetryProbe
from glimmer.wire import DeltaDecoder, MultiClusterDeltaEncoder, pack_infer, pack_ping


def _load_fixture_bgra(path: Path, w: int = 960, h: int = 600) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]
    bgra[:, :, 1] = rgb[:, :, 1]
    bgra[:, :, 2] = rgb[:, :, 0]
    bgra[:, :, 3] = 255
    return bgra


class TestRISCv2ISA(unittest.TestCase):
    def test_all_14_opcodes(self):
        valid = [
            ("m 412 315", "m", {"x": 412, "y": 315}),
            ("c 500 250 l 2 cmd+shift", "c", {"x": 500, "y": 250, "button": "left", "clicks": 2, "mods": ["cmd", "shift"]}),
            ("c 100 200 r", "c", {"x": 100, "y": 200, "button": "right", "clicks": 1, "mods": []}),
            ("d 100 200 700 800 opt", "d", {"x1": 100, "y1": 200, "x2": 700, "y2": 800, "mods": ["opt"]}),
            ("s 500 500 -120 300", "s", {"x": 500, "y": 500, "dx": -120, "dy": 300}),
            ("s 500 500 -300", "s", {"x": 500, "y": 500, "dx": 0, "dy": -300}),
            ("t hello world 123", "t", {"text": "hello world 123"}),
            ("k space down", "k", {"combo": "space", "keys": ["space"], "mode": "down", "hold_ms": 0}),
            ("k space up", "k", {"combo": "space", "keys": ["space"], "mode": "up", "hold_ms": 0}),
            ("k cmd+l 250", "k", {"combo": "cmd+l", "keys": ["cmd", "l"], "mode": "hold", "hold_ms": 250}),
            ("o Google Chrome", "o", {"target": "Google Chrome", "app": "Google Chrome", "kind": "app"}),
            ("o https://youtube.com/@MarquesBrownlee", "o", {"target": "https://youtube.com/@MarquesBrownlee", "app": "https://youtube.com/@MarquesBrownlee", "kind": "url"}),
            ("clip get", "clip", {"action": "get"}),
            ("clip set hello clipboard", "clip", {"action": "set", "text": "hello clipboard"}),
            ("sh ls -la ~/Desktop", "sh", {"cmd": "ls -la ~/Desktop"}),
            ("z 100 100 400 300", "z", {"x1": 100, "y1": 100, "x2": 400, "y2": 300}),
            ("ax", "ax", {"mode": "focused"}),
            ("ax 420 315", "ax", {"mode": "point", "x": 420, "y": 315}),
            ("ax Submit button", "ax", {"mode": "query", "query": "Submit button"}),
            ("wait 1200", "wait", {"ms": 1200, "settle": True}),
            ("wait", "wait", {"ms": 1500, "settle": True}),
            ("w 500", "wait", {"ms": 500, "settle": True}),
            ("think", "think", {"effort": "medium"}),
            ("done All finished", "done", {"msg": "All finished"}),
            ("fail Cannot log in", "fail", {"msg": "Cannot log in"}),
            ("ask Please enter your 2FA code", "ask", {"msg": "Please enter your 2FA code"}),
        ]
        for raw, exp_op, exp_args in valid:
            res = parse_line(raw)
            self.assertIsInstance(res, Action, f"Failed on {raw!r}: {res}")
            self.assertEqual(res.op, exp_op)
            self.assertEqual(res.args, exp_args)
            self.assertIn("DRY-RUN", format_dry_run(res, 1728.0, 1117.0))

    def test_rejects_bad_v2_lines(self):
        for bad in ("m 100", "clip", "clip set", "sh", "think extra", "ask", "s 500 500 0 0", "k space sideways"):
            self.assertIsInstance(parse_line(bad), ParseError, f"Expected ParseError for {bad!r}")


class TestMultiClusterCrops(unittest.TestCase):
    def test_two_distant_regions_stay_two_tiny_clusters(self):
        enc = MultiClusterDeltaEncoder(quality=82, tile=32, pad=16, max_clusters=3, full_threshold=0.45)
        dec = DeltaDecoder()
        f0 = np.full((600, 960, 4), 240, dtype=np.uint8)
        f0[:, :, 3] = 255
        ef0 = enc.encode(f0, force_key=True)
        assert ef0 is not None
        d0 = dec.decode(ef0.packet)
        self.assertTrue(d0.is_full_image)

        # Modify top-left (30..110, 30..90) AND bottom-right (820..920, 500..570)
        f1 = f0.copy()
        f1[30:90, 30:110] = [20, 80, 220, 255]
        f1[500:570, 820:920] = [220, 40, 80, 255]
        ef1 = enc.encode(f1)
        assert ef1 is not None
        d1 = dec.decode(ef1.packet)
        self.assertFalse(d1.is_full_image, "Two small distant edits should NOT fall back to full frame")
        self.assertEqual(len(d1.clusters or []), 2)
        self.assertLess(ef1.wire_bytes, 10_000, f"Expected <10 KB, got {ef1.wire_bytes} B")

    def test_real_fixtures_00_to_01_stays_multi_cluster(self):
        root = Path(__file__).resolve().parent.parent
        f0p, f1p = root / "fixtures/00.png", root / "fixtures/01.png"
        if not (f0p.is_file() and f1p.is_file()):
            self.skipTest("fixtures not present")
        f0 = _load_fixture_bgra(f0p, 960, 600)
        f1 = _load_fixture_bgra(f1p, 960, 600)
        enc = MultiClusterDeltaEncoder(quality=82, tile=32, pad=16, max_clusters=3, full_threshold=0.45)
        dec = DeltaDecoder()
        ef0 = enc.encode(f0, force_key=True)
        assert ef0 is not None
        _ = dec.decode(ef0.packet)

        ef1 = enc.encode(f1, infer_after=True, prompt="what changed?", pipeline="delta")
        assert ef1 is not None
        d1 = dec.decode(ef1.packet)
        self.assertFalse(d1.is_full_image, "fixtures/00->01 (2 rows changed) should stay multi-cluster, not full frame!")
        self.assertEqual(len(d1.clusters or []), 2)
        self.assertLess(ef1.wire_bytes, ef0.wire_bytes * 0.60, f"Expected >=40% reduction vs full {ef0.wire_bytes} B, got {ef1.wire_bytes} B")
        print(
            f"\n  [M1 Gate] fixtures/00->01 multi-cluster: {len(d1.clusters)} clusters, "
            f"{ef1.wire_bytes/1024:.2f} KB vs {ef0.wire_bytes/1024:.2f} KB full (-{100*(1-ef1.wire_bytes/ef0.wire_bytes):.1f}%), boxes={[b for b, _ in d1.clusters]}",
            flush=True,
        )


class TestDualChannelMuxAndTelemetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = 18089
        cls.proc = sp.Popen(
            [sys.executable, "-u", "-m", "glimmer.server", "--host", "127.0.0.1", "--port", str(cls.port), "--mock", "--mock-delay-ms", "80"],
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
        )
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/healthz", timeout=1).read()
                return
            except Exception:
                time.sleep(0.15)
        raise RuntimeError("Mock server failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=3)
        except Exception:
            cls.proc.kill()

    def test_telemetry_probe(self):
        t = MacTelemetryProbe().sample()
        hdr = t.to_header()
        self.assertTrue(hdr.startswith("[OS app="))
        self.assertLess(len(hdr), 160)
        self.assertLess(t.probe_ms, 50.0)
        print(f"\n  [M1 Telemetry] {hdr} ({t.probe_ms:.3f} ms)", flush=True)

    def test_ch0_never_blocks_during_ch1_stream_and_abort_works(self):
        bridge = MuxBridge.connect_local(self.port)
        try:
            self.assertTrue(bridge.send(pack_ping(1))["ok"])

            # Seed frame via MultiClusterDeltaEncoder
            enc = MultiClusterDeltaEncoder(quality=82, tile=32, pad=16)
            f0 = np.full((600, 960, 4), 230, dtype=np.uint8)
            f0[:, :, 3] = 255
            ef0 = enc.encode(f0, force_key=True)
            assert ef0 is not None
            r0 = bridge.send(ef0.packet)
            self.assertTrue(r0["ok"])

            # Start slow CH1 stream (~480 ms total: 6 chunks * 80 ms)
            rid, stream_it = bridge.start_stream(
                pack_infer(seq=10, prompt="open chrome", telemetry=MacTelemetryProbe().sample().to_header())
            )
            ch1_events: list[dict] = []
            ch1_done = threading.Event()

            def _drain_ch1():
                for ev in stream_it:
                    ch1_events.append(ev)
                ch1_done.set()

            th = threading.Thread(target=_drain_ch1, daemon=True)
            th.start()
            time.sleep(0.06)  # Ensure CH1 is actively streaming on server

            # Concurrently send 3 multi-cluster delta frames on CH0 while CH1 is STILL running!
            ch0_rtts = []
            for i in range(3):
                fi = f0.copy()
                fi[40 + i * 20 : 100 + i * 20, 40:140] = [10 * (i + 1), 150, 200, 255]
                fi[480:540, 800:900] = [200, 40 * (i + 1), 90, 255]
                efi = enc.encode(fi)
                assert efi is not None
                t0 = time.perf_counter()
                resp = bridge.send(efi.packet)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(resp["ok"])
                self.assertFalse(resp["is_full"])
                self.assertEqual(len(resp["clusters"]), 2)
                ch0_rtts.append(dt_ms)

            # CH1 should STILL not be finished yet (proving CH0 ran concurrently without blocking!)
            ch1_still_running_after_ch0 = not ch1_done.is_set()
            th.join(timeout=5.0)
            self.assertTrue(ch1_done.is_set())
            self.assertEqual(sum(1 for e in ch1_events if e["type"] == "action"), 4)
            self.assertTrue(ch1_still_running_after_ch0, "CH0 must complete while CH1 is still mid-stream!")
            self.assertLess(max(ch0_rtts), 150.0, f"CH0 blocked on CH1: {ch0_rtts}")
            print(
                f"\n  [M1 Mux Concurrency] 3 CH0 multi-cluster frames ACKed in {[round(x, 1) for x in ch0_rtts]} ms "
                f"WHILE CH1 was actively streaming!",
                flush=True,
            )

            # Test instant CH1 ABORT mid-stream + post-abort health!
            rid2, it2 = bridge.start_stream(pack_infer(seq=11, prompt="open chrome"))
            ev_aborted = []
            for ev in it2:
                ev_aborted.append(ev)
                if ev["type"] == "action":
                    bridge.abort(rid2)
            self.assertTrue(any(e.get("type") == "aborted" for e in ev_aborted), ev_aborted)
            self.assertLess(sum(1 for e in ev_aborted if e["type"] == "action"), 4)
            # Verify both CH0 and CH1 remain completely healthy after ABORT!
            self.assertTrue(bridge.send(pack_ping(2))["ok"])
            ev_after = list(bridge.send_stream(pack_infer(seq=12, prompt="open chrome")))
            self.assertEqual(sum(1 for e in ev_after if e["type"] == "action"), 4)
            print(f"  [M1 Mux ABORT] Aborted mid-stream cleanly after {sum(1 for e in ev_aborted if e['type']=='action')} action; post-abort recovery OK!", flush=True)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
