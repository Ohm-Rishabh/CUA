"""Unit tests for the 4 mouse-smoothness & coordinate-precision harness upgrades:
  1. Aspect-exact capture calibration (eliminating ~29 pt ScreenCaptureKit pillarbox error)
  2. Unified 0..1000 normalized cursor telemetry header
  3. Relative micro-nudge (`n DX DY`) opcode parsing & execution
  4. Magnetic AX target snapping (<1 ms) + safety invariant (NEVER snap onto destructive controls!)
"""
from __future__ import annotations

import unittest

from glimmer.executor import ActionExecutor, MockActuator
from glimmer.isa import Action, ParseError, parse_line
from glimmer.telemetry import OSTelemetry, compute_aspect_exact_size


class TestMousePrecisionHarness(unittest.TestCase):
    def test_aspect_exact_capture_eliminates_pillarbox(self):
        # 16" MacBook Pro logical display: 1728 x 1117 (aspect 1.5470)
        for h, exp_w in ((500, 774), (600, 928), (800, 1238)):
            w, eh = compute_aspect_exact_size(h, 1728.0, 1117.0)
            self.assertEqual((w, eh), (exp_w, h))
            self.assertEqual(w % 2, 0)
            err = abs((w / eh) - (1728.0 / 1117.0)) / (1728.0 / 1117.0)
            self.assertLess(err, 0.002, f"Aspect error too high for {w}x{eh}: {err}")

    def test_telemetry_cursor_uses_unified_0_to_1000_grid(self):
        t = OSTelemetry(
            app="Google Chrome",
            bundle_id="com.google.Chrome",
            pid=42,
            cursor_x=863.5,
            cursor_y=558.0,
            display_w=1728.0,
            display_h=1117.0,
            probe_ms=0.2,
        )
        self.assertEqual(t.cursor_norm, (500, 500))
        hdr = t.to_header()
        self.assertIn("cursor=(500,500)", hdr)
        self.assertIn("grid=0..1000", hdr)
        self.assertNotIn("1728x1117", hdr)

    def test_relative_nudge_opcode_and_execution(self):
        a = parse_line("n +12 -8")
        self.assertIsInstance(a, Action)
        assert isinstance(a, Action)
        self.assertEqual(a.op, "n")
        self.assertEqual(a.args, {"dx": 12, "dy": -8})
        self.assertIsInstance(parse_line("n 0 0"), ParseError)
        self.assertIsInstance(parse_line("n 999 10"), ParseError)

        class FixedTelemetry:
            def sample(self):
                return OSTelemetry("Chrome", "", 1, 500.0, 500.0, 1728.0, 1117.0, 0.1)

        act = MockActuator()
        ex = ActionExecutor(act, 1728.0, 1117.0, telemetry_probe=FixedTelemetry())  # type: ignore[arg-type]
        res = ex.execute(a)
        self.assertTrue(res.ok)
        self.assertEqual(act.events[0][0], "move")
        self.assertAlmostEqual(act.events[0][1], 500.0 + 12 * 1.727, places=1)
        self.assertAlmostEqual(act.events[0][2], 500.0 - 8 * 1.116, places=1)

    def test_magnetic_ax_snap_rescues_small_miss_and_never_snaps_destructive(self):
        # 1. Small safe button 'Reply' at (400, 600); model clicks 14 pt off at (414, 600)
        act = MockActuator(
            ax_labels={
                (400, 600): {"trusted": True, "found": True, "role": "AXButton", "title": "Reply", "rect": [360, 584, 80, 32]},
            }
        )
        ex = ActionExecutor(act, 1728.0, 1117.0)
        # norm for (414, 600) on 1728x1117: x=240, y=538
        a = parse_line("c 240 538")
        assert isinstance(a, Action)
        res = ex.execute(a)
        self.assertTrue(res.ok)
        self.assertIn("snap", res.detail)
        self.assertEqual(act.events[0][0], "click")
        self.assertEqual((act.events[0][1], act.events[0][2]), (400.0, 600.0))

        # 2. Destructive button 'Delete' at (400, 600): MUST NOT snap onto it when clicking 16 pt away!
        act_d = MockActuator(
            ax_labels={
                (400, 600): {"trusted": True, "found": True, "role": "AXButton", "title": "Delete", "rect": [360, 584, 80, 32]},
            }
        )
        ex_d = ActionExecutor(act_d, 1728.0, 1117.0, confirm_cb=lambda _m: False)
        # Click 16 pt away -> ax_snap returns Delete, executor refuses to snap, and safety gate checks!
        res_d = ex_d.execute(a)
        # Because MockActuator.ax_at_point also sees Delete within 60pt, safety gate blocks cleanly
        self.assertFalse(res_d.ok)
        self.assertEqual(res_d.status, "blocked")
        self.assertEqual(act_d.events, [])


if __name__ == "__main__":
    unittest.main()
