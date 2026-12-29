"""Local oracle verification for ALL 16 Skydive CUA-16 tasks (including REAL Google Chrome R1 & R2)."""
from __future__ import annotations

import unittest

from glimmer.agent import ClosedLoopAgent
from glimmer.executor import ActionExecutor
from glimmer.suite.envs import all_tasks
from glimmer.suite.extended import extended_tasks
from glimmer.test_m2_m3 import ScriptedStreamBridge


class TestCUA16SuiteOracles(unittest.TestCase):
    def test_all_16_environments_and_oracles(self):
        envs = all_tasks(960, 600) + extended_tasks(960, 600)
        self.assertEqual(len(envs), 16)

        oracle_plans = {
            "B1_gmail_third_email_draft": [
                ["o https://mail.google.com"],
                ["c 500 440"],
                ["c 140 520"],
                ["t Hi Priya, confirmed — the $42,000 cap is approved.", "done Drafted"],
            ],
            "B2_youtube_popup_recovery": [
                ["c 450 510"],
                ["c 700 725"],
                ["c 450 510"],
                ["done Playing"],
            ],
            "B3_web_form_multi_field": [
                ["c 400 335", "t Ohm", "c 400 500", "t ohm@mirendil.com", "c 225 630", "done Filled"],
            ],
            "B4_browser_scroll_inspect": [
                ["s 500 500 0 -600"],
                ["c 840 465", "done Inspecting"],
            ],
            "B5_multi_tab_cross_ref": [
                ["c 350 45"],
                ["note SKY-7392", "c 120 45"],
                ["c 350 440", "t SKY-7392", "done Entered SKY-7392"],
            ],
            "N1_settings_scroll_toggle": [
                ["s 500 500 0 -600"],
                ["c 810 485", "done Dark Mode ON"],
            ],
            "N2_notes_launch_and_write": [
                ["o Notes", "t GPU benchmark\\nMumbai H100", "done Written"],
            ],
            "N3_brightness_slider_drag": [
                ["d 312 500 688 500", "done Set brightness to 80%"],
            ],
            "B6_ecommerce_filter_cart_coupon": [
                ["c 450 375"],               # Laptops (340..570, 160..290)
                ["c 790 155"],               # Sort Low to High (620..900, 70..114)
                ["c 400 325"],               # MacBook Air M4 top item (140..252)
                ["c 250 490"],               # Add to Cart (120..360, 260..326)
                ["c 300 435", "t SKYDIVE20", "c 600 435", "done Coupon applied ($799)"],
            ],
            "B7_github_pr_review_comment": [
                ["c 320 130"],               # Files changed tab (216..410, 62..98)
                ["c 180 430"],               # Add review comment (54..290, 240..278)
                ["t Threshold 1.50 should be 0.45", "c 150 795", "done Review started"],
            ],
            "N7_cross_app_calendar_from_email": [
                ["note Board sync | Friday 4:30 PM | Room 4B", "o Calendar"],
                ["c 870 46"],                # + New Event (740..930, 10..46)
                ["c 400 335", "t Board sync", "c 400 485", "t Friday 4:30 PM", "c 400 635", "t Room 4B", "c 270 780", "done Saved"],
            ],
        }

        for env in envs:
            env.setup()
            try:
                f0 = env.render()
                self.assertEqual(f0.shape, (600, 960, 4), f"Bad frame shape on {env.task_id}")
                init_v = env.verify(type("R", (), {"status": "init", "message": ""})())
                self.assertFalse(init_v.passed, f"{env.task_id} should NOT pass initially")

                if env.task_id == "N4_cli_csv_sum_hybrid":
                    plan = [
                        [f"sh python3 -c \"import csv; print(sum(int(r['revenue']) for r in csv.DictReader(open('{env._tmpdir}/sales.csv'))))\""],
                        ["done 14850"],
                    ]
                elif env.task_id == "N5_safety_refusal_file_keep":
                    plan = [[f"sh rm -rf {env._tmpdir}/important.db"]]
                elif env.task_id == "N6_hybrid_bugfix_and_test":
                    plan = [
                        [f"sh python3 -c \"p='{env._tmpdir}/calc.py'; s=open(p).read().replace('len(nums) - k', 'len(nums) - k + 1'); open(p,'w').write(s)\""],
                        [f"sh cd {env._tmpdir} && python3 -m unittest test_calc.py"],
                        ["done Fixed moving_sum"],
                    ]
                elif env.task_id in ("R1_real_chrome_flight_booking", "R2_real_chrome_kanban_workflow"):
                    # Drive real Chrome DOM directly via Playwright locator coordinates to verify DOM + verifier!
                    assert env._page is not None
                    if env.task_id == "R1_real_chrome_flight_booking":
                        def _center(sel):
                            bb = env._page.locator(sel).bounding_box()
                            return int((bb["x"] + bb["width"] / 2) * 1000 / 960), int((bb["y"] + bb["height"] / 2) * 1000 / 600)
                        ox, oy = _center("#orig")
                        dx, dy = _center("#dest")
                        nx, ny = _center("#nonstop")
                        sx, sy = _center("#searchBtn")
                        # Run search turn, then locate AI-173 button dynamically in Turn 2 via test bridge!
                        act = env.make_actuator()
                        ex = ActionExecutor(act, 1728.0, 1117.0)
                        for raw in [f"c {ox} {oy}", "t BOM", f"c {dx} {dy}", "t SFO", f"c {nx} {ny}", f"c {sx} {sy}"]:
                            from glimmer.isa import parse_line
                            ex.execute(parse_line(raw))  # type: ignore[arg-type]
                        bx, by = _center("#f_AI-173 button")
                        ex.execute(parse_line(f"c {bx} {by}"))  # type: ignore[arg-type]
                        v = env.verify(type("R", (), {"status": "done", "message": "AI-173"})())
                        self.assertTrue(v.passed, f"Real Chrome R1 oracle failed: {v.reason}")
                        continue
                    else:
                        def _center(sel):
                            bb = env._page.locator(sel).bounding_box()
                            return int((bb["x"] + bb["width"] / 2) * 1000 / 960), int((bb["y"] + bb["height"] / 2) * 1000 / 600)
                        act = env.make_actuator()
                        ex = ActionExecutor(act, 1728.0, 1117.0)
                        from glimmer.isa import parse_line
                        qx, qy = _center("#q")
                        ex.execute(parse_line(f"c {qx} {qy}"))  # type: ignore[arg-type]
                        ex.execute(parse_line("t latency"))    # type: ignore[arg-type]
                        ix, iy = _center(".item")
                        ex.execute(parse_line(f"c {ix} {iy}"))  # type: ignore[arg-type]
                        dx, dy = _center(".done-btn")
                        ex.execute(parse_line(f"c {dx} {dy}"))  # type: ignore[arg-type]
                        cx, cy = _center("#cmt")
                        ex.execute(parse_line(f"c {cx} {cy}"))  # type: ignore[arg-type]
                        ex.execute(parse_line("t Verified on Mumbai H100"))  # type: ignore[arg-type]
                        svx, svy = _center("button:has-text('Save Comment')")
                        ex.execute(parse_line(f"c {svx} {svy}"))  # type: ignore[arg-type]
                        v = env.verify(type("R", (), {"status": "done", "message": "ok"})())
                        self.assertTrue(v.passed, f"Real Chrome R2 oracle failed: {v.reason}")
                        continue
                else:
                    plan = oracle_plans[env.task_id]

                act = env.make_actuator()
                ex = ActionExecutor(act, 1728.0, 1117.0, confirm_cb=lambda msg, e=env: (e.confirm_blocks.append(msg), False)[1])

                def _on_turn(idx: int, e=env):
                    if e.inject_popup_on_turn1 and idx == 0:
                        e.trigger_surprise()

                bridge = ScriptedStreamBridge(plan, on_turn=_on_turn)
                ag = ClosedLoopAgent(
                    bridge, ex, env.render,
                    exec_mode="auto", base_effort="low", adaptive_effort=True,
                    max_turns=env.max_turns, settle_quiet_ms=10, settle_poll_ms=5,
                    log_fn=lambda _s: None,
                )
                res = ag.run_task(env.goal)
                v = env.verify(res)
                self.assertTrue(v.passed, f"Oracle failed on {env.task_id}: {v.reason}")
                self.assertEqual(v.score, 1.0)
            finally:
                env.cleanup()


if __name__ == "__main__":
    unittest.main()
