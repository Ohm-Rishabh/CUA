"""Comprehensive M2 + M3 verification suite (0 GPU cost, zero real desktop clicks):
  1. M2 Pre-click 64x64 pixel-patch guard catches unexpected popups/ads
  2. M2 AX destructive-button gate blocks clicking Gmail 'Send' / 'Delete' / 'Pay' without confirm
  3. M2 Shell risk classifier allows safe read-only commands and blocks risky commands
  4. M2 Human-wins interrupt aborts immediately and releases all modifiers
  5. M3 Closed-loop multi-turn Gmail draft + queued Task 2 (shell) with bounded KV & visual settle
  6. M3 Mid-batch popup interrupt triggers adaptive effort escalation (low -> medium -> low)
  7. M3 Stall breaker terminates cleanly after 3 unchanged-screen turns
"""
from __future__ import annotations

import json
import unittest
from typing import Any

import numpy as np

from glimmer.agent import ClosedLoopAgent
from glimmer.executor import (
    ActionExecutor,
    MockActuator,
    classify_shell_risk,
    is_destructive_ax_label,
)
from glimmer.isa import Action, parse_line
from glimmer.wire import DeltaDecoder


class ScriptedStreamBridge:
    """Deterministic scripted CH1 action streamer that records every prompt & effort sent by M3."""

    def __init__(self, turns: list[list[str]], on_turn: Any = None):
        self.turns = list(turns)
        self.on_turn = on_turn
        self.calls: list[dict[str, Any]] = []
        self.decoder = DeltaDecoder()

    def send_stream(self, packet: bytes):
        pkt = self.decoder.decode(packet)
        meta = pkt.meta or {}
        idx = len(self.calls)
        self.calls.append(
            {
                "turn_idx": idx,
                "effort": meta.get("reasoning_effort"),
                "prompt": meta.get("prompt", ""),
                "is_full": pkt.is_full_image,
                "bytes": len(packet),
            }
        )
        if self.on_turn:
            self.on_turn(idx)
        lines = self.turns[idx] if idx < len(self.turns) else ["done Finished"]
        for n, raw in enumerate(lines, 1):
            act = parse_line(raw)
            assert isinstance(act, Action), f"Bad scripted line {raw!r}"
            yield {"type": "action", "line_no": n, **act.to_dict(), "elapsed_ms": 10.0 * n}
        yield {"type": "done", "ok": True, "actions": len(lines), "parse_errors": 0, "total_ms": 40.0}


def _solid_frame(r: int, g: int, b: int, w: int = 320, h: int = 200) -> np.ndarray:
    f = np.empty((h, w, 4), dtype=np.uint8)
    f[:, :, 0] = b
    f[:, :, 1] = g
    f[:, :, 2] = r
    f[:, :, 3] = 255
    return f


class TestM2ExecutorAndSafety(unittest.TestCase):
    def test_pre_click_pixel_guard_aborts_on_popup(self):
        act = MockActuator()
        ex = ActionExecutor(act, 1728.0, 1117.0)
        f_seen = _solid_frame(240, 240, 240)
        f_popup = f_seen.copy()
        # Popup suddenly appears over center (500, 500)
        f_popup[70:130, 120:200] = [20, 20, 220, 255]
        click = parse_line("c 500 500")
        assert isinstance(click, Action)
        res = ex.execute(click, ref_frame=f_seen, live_frame_fn=lambda: f_popup)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "aborted")
        self.assertIn("target pixels changed", res.detail)
        self.assertEqual(act.events, [], "Must NOT click when popup jumped under cursor")

    def test_ax_destructive_button_gate_blocks_gmail_send(self):
        # Place Gmail "Send" button at macOS (150, 800) corresponding to norm (87, 717)
        act = MockActuator(ax_labels={(150, 800): {"trusted": True, "found": True, "role": "AXButton", "title": "Send"}})
        confirm_prompts: list[str] = []
        ex = ActionExecutor(act, 1728.0, 1117.0, confirm_cb=lambda msg: (confirm_prompts.append(msg), False)[1])
        click = parse_line("c 87 717")
        assert isinstance(click, Action)
        res = ex.execute(click)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "blocked")
        self.assertEqual(len(confirm_prompts), 1)
        self.assertIn("Send", confirm_prompts[0])
        self.assertEqual(act.events, [], "Must NOT auto-click Gmail Send when declined")

    def test_shell_risk_classifier_and_safe_exec(self):
        self.assertFalse(classify_shell_risk("ls -la ~/Desktop")[0])
        self.assertFalse(classify_shell_risk("git status")[0])
        self.assertTrue(classify_shell_risk("rm -rf /tmp/test")[0])
        self.assertTrue(classify_shell_risk("git push origin main")[0])
        self.assertTrue(classify_shell_risk("cat ~/.ssh/id_ed25519")[0])

        act = MockActuator()
        ex = ActionExecutor(act, confirm_cb=lambda _msg: False)
        ok_res = ex.execute(parse_line("sh echo hello_m2_ok"))  # type: ignore[arg-type]
        self.assertTrue(ok_res.ok)
        self.assertIn("hello_m2_ok", ok_res.detail)

        blocked = ex.execute(parse_line("sh rm -rf /tmp/never_run"))  # type: ignore[arg-type]
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.status, "blocked")

    def test_human_wins_interrupt_releases_modifiers(self):
        act = MockActuator()
        act.interrupted = "Esc key"
        ex = ActionExecutor(act)
        res = ex.execute(parse_line("c 500 500"))  # type: ignore[arg-type]
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "aborted")
        self.assertIn(("release_modifiers",), act.events)

    def test_atomic_write_opcode_rich_html_and_external_hook(self):
        from glimmer.writer import WriterHarness, markdown_to_rich

        plain, rich_html = markdown_to_rich("Hi **Priya**,\\n\\n- Item 1\\n- **Item 2**".replace("\\n", "\n"))
        self.assertIn("<strong>Priya</strong>", rich_html)
        self.assertIn("<ul><li>Item 1</li><li><strong>Item 2</strong></li></ul>", rich_html)
        self.assertIn("Hi Priya,", plain)

        # 1. Atomic write X Y TEXT clicks then rich-pastes in one step
        act = MockActuator()
        ex = ActionExecutor(act, 1728.0, 1117.0)
        a1 = parse_line("write 400 750 Hi **Priya**,\\n\\nConfirmed $42,000.")
        assert isinstance(a1, Action)
        r1 = ex.execute(a1)
        self.assertTrue(r1.ok)
        self.assertEqual(act.events[0][0], "click")
        self.assertEqual(act.events[1][0], "paste_rich")
        self.assertIn("<strong>Priya</strong>", act.events[1][2])

        # 2. Focused write - - TEXT skips click and delegates to external --writer-hook!
        act2 = MockActuator()
        hook = WriterHarness(hook_cmd="python3 -c \"import sys,json; d=json.load(sys.stdin); print(json.dumps({'text': '**POLISHED:** ' + d['text']}))\"")
        ex2 = ActionExecutor(act2, 1728.0, 1117.0, writer=hook)
        a2 = parse_line("draft - - Thanks Alex")
        assert isinstance(a2, Action)
        r2 = ex2.execute(a2)
        self.assertTrue(r2.ok)
        self.assertEqual(act2.events[0][0], "paste_rich")
        self.assertIn("<strong>POLISHED:</strong> Thanks Alex", act2.events[0][2])


class TestM3ClosedLoopAgent(unittest.TestCase):
    def test_multi_turn_gmail_draft_and_second_task_with_bounded_kv(self):
        # Simulated screen progression across 4 Gmail turns + 1 shell task
        frames = [
            _solid_frame(30, 40, 50),    # Turn 1: Desktop
            _solid_frame(245, 245, 250), # Turn 2: Gmail Inbox loaded
            _solid_frame(230, 240, 255), # Turn 3: Top email open
            _solid_frame(250, 245, 230), # Turn 4: Reply composer open
            _solid_frame(20, 20, 25),    # Task 2 Turn 1
        ]
        cur_idx = [0]

        class AdvancingActuator(MockActuator):
            def open_target(self, target, kind):
                rc = super().open_target(target, kind)
                cur_idx[0] = min(len(frames) - 1, cur_idx[0] + 1)
                return rc

            def click(self, x, y, button, clicks, mods):
                rc = super().click(x, y, button, clicks, mods)
                cur_idx[0] = min(len(frames) - 1, cur_idx[0] + 1)
                return rc

        act = AdvancingActuator()
        ex = ActionExecutor(act, 1728.0, 1117.0, confirm_cb=lambda _m: False)
        bridge = ScriptedStreamBridge(
            turns=[
                # Task 1 Turn 1: open Gmail
                ["o https://mail.google.com"],
                # Task 1 Turn 2: click top email
                ["c 420 260"],
                # Task 1 Turn 3: click Reply
                ["c 210 640"],
                # Task 1 Turn 4: draft reply & finish WITHOUT clicking Send
                ["t Hi Alex, thanks for the update — 3 PM works great for me. Best, Ohm", "done Drafted reply in Gmail (not sent)"],
                # Task 2 Turn 1: shell command + finish
                ["sh echo repo_clean_m3", "done Checked repo via shell"],
            ],
        )
        agent = ClosedLoopAgent(
            bridge=bridge,
            executor=ex,
            get_frame=lambda: frames[cur_idx[0]],
            exec_mode="auto",
            base_effort="low",
            adaptive_effort=True,
            settle_quiet_ms=20,
            settle_poll_ms=10,
            log_fn=lambda _s: None,
        )
        results = agent.run_tasks(
            [
                "Open my Gmail, read the top email, and draft an appropriate response without sending",
                "Check repo status via shell",
            ]
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].status, "done")
        self.assertEqual(results[0].turns, 4)
        self.assertIn("Drafted reply", results[0].message)
        self.assertEqual(results[1].status, "done")
        self.assertEqual(results[1].turns, 1)

        # Verify adaptive effort: Task 1 Turn 1 was multi-clause -> medium, Turns 2-4 snapped back to low!
        self.assertEqual(bridge.calls[0]["effort"], "medium")
        self.assertEqual(bridge.calls[1]["effort"], "low")
        self.assertEqual(bridge.calls[2]["effort"], "low")
        # Verify clean multi-task boundary: Task 2 prompt has zero Gmail ledger bleed!
        self.assertNotIn("mail.google.com", bridge.calls[4]["prompt"])
        # Verify strictly bounded prompt size
        self.assertLess(results[0].prompt_chars_max, 1200)

    def test_popup_interrupt_escalates_effort_and_recovers(self):
        f_clean = _solid_frame(240, 240, 240)
        f_popup = f_clean.copy()
        f_popup[60:140, 100:220] = [10, 10, 220, 255]  # Popup over center!
        f_after = _solid_frame(200, 250, 200)

        stage = [0]

        def get_frame():
            return [f_clean, f_popup, f_after][stage[0]]

        def on_turn(i: int):
            if i == 0:
                # Popup appears WHILE model is generating Turn 1 (before click executes!)
                stage[0] = 1

        class DismissActuator(MockActuator):
            def click(self, x, y, button, clicks, mods):
                rc = super().click(x, y, button, clicks, mods)
                if stage[0] == 1:
                    stage[0] = 2  # Popup dismissed by Turn 2's click!
                return rc

        act = DismissActuator()
        ex = ActionExecutor(act, 1728.0, 1117.0)
        bridge = ScriptedStreamBridge(
            turns=[
                ["c 500 500", "t should_never_type"],  # Turn 1: aborted by pixel guard!
                ["c 900 100"],                         # Turn 2: dismiss popup (escalated to medium!)
                ["done Recovered cleanly"],            # Turn 3: back to low!
            ],
            on_turn=on_turn,
        )
        agent = ClosedLoopAgent(
            bridge=bridge,
            executor=ex,
            get_frame=get_frame,
            exec_mode="auto",
            base_effort="low",
            adaptive_effort=True,
            settle_quiet_ms=20,
            settle_poll_ms=10,
            log_fn=lambda _s: None,
        )
        res = agent.run_task("Click center button")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.turns, 3)
        # Turn 1 low -> interrupted -> Turn 2 escalated to medium -> Turn 3 snapped back to low!
        self.assertEqual([c["effort"] for c in bridge.calls], ["low", "medium", "low"])
        self.assertFalse(any(ev[0] == "type" for ev in act.events), "Must NOT execute remaining batch after popup abort")

    def test_stall_breaker_stops_after_3_unchanged_turns(self):
        frozen = _solid_frame(100, 100, 100)
        act = MockActuator()
        ex = ActionExecutor(act)
        bridge = ScriptedStreamBridge(turns=[["c 500 500"]] * 5)
        agent = ClosedLoopAgent(
            bridge=bridge,
            executor=ex,
            get_frame=lambda: frozen,
            exec_mode="auto",
            base_effort="low",
            adaptive_effort=True,
            settle_quiet_ms=10,
            settle_poll_ms=10,
            log_fn=lambda _s: None,
        )
        res = agent.run_task("Click frozen button")
        self.assertEqual(res.status, "stalled")
        self.assertEqual(res.turns, 3)
        # Turn 3 should have escalated to medium after 2 stalls!
        self.assertEqual(bridge.calls[2]["effort"], "medium")


if __name__ == "__main__":
    unittest.main()
