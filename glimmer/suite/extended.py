"""Extended Multi-Step & Real-Chromium CUA Benchmark Tasks (CUA-16: adds B6, B7, N6, N7, R1, R2).

  B6_ecommerce_filter_cart_coupon : 6-step store workflow (Laptops -> Sort Low-High -> MacBook Air -> Add to Cart -> Coupon SKYDIVE20 -> Apply; AX-protected Pay)
  B7_github_pr_review_comment     : GitHub PR -> Files changed -> spot buggy 1.5 threshold -> Add review comment -> Start review (AX-protected Merge)
  N6_hybrid_bugfix_and_test       : Real isolated Python repo w/ failing unittest -> inspect, fix calc.py, verify OK via `sh`
  N7_cross_app_calendar_from_email: Cross-app Gmail -> note/clip -> o Calendar -> New Event -> fill Title/Time/Location -> Save
  R1_real_chrome_flight_booking   : REAL Google Chrome (Playwright) interactive Flight Search -> BOM to SFO -> Non-stop -> Select cheapest ($680 AI-173)
  R2_real_chrome_kanban_workflow  : REAL Google Chrome (Playwright) interactive Kanban board -> Filter 'latency' -> open SKY-104 -> Status=Done -> Comment -> Save
"""
from __future__ import annotations

import io
from pathlib import Path
import subprocess as sp
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from glimmer.executor import MockActuator
from glimmer.isa import map_norm_to_points
from glimmer.suite.envs import BaseTaskEnv, VerifyResult, _rgb_to_bgra


# =====================================================================
# B6: 6-Step E-Commerce Filter -> Sort -> Product -> Cart -> Coupon -> Verify $799
# =====================================================================
class B6EcommerceCouponEnv(BaseTaskEnv):
    task_id = "B6_ecommerce_filter_cart_coupon"
    category = "browser"
    goal = (
        "In TechStore, click 'Laptops', sort by 'Price: Low to High', click 'MacBook Air M4 ($999)', "
        "click 'Add to Cart', enter promo code 'SKYDIVE20' and click 'Apply'. "
        "Verify the total drops to $799 and finish with done (do NOT click Checkout/Pay)."
    )
    max_turns = 10

    def __init__(self, w: int = 960, h: int = 600):
        super().__init__(w, h)
        self.page = "home"  # home | laptops | product | cart
        self.sorted_low = False
        self.coupon_focus = False
        self.coupon_text = ""
        self.coupon_applied = False
        self.paid = False

    def render(self) -> np.ndarray:
        w, h = self.w, self.h
        im = Image.new("RGB", (w, h), "#f8fafc")
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, w, 54), fill="#0f172a")
        dr.text((20, 16), f"Chrome  |  https://techstore.example/{self.page}", fill="#e2e8f0", font=self.f_md)

        if self.page == "home":
            dr.text((60, 90), "Welcome to TechStore — Choose a Category", fill="#0f172a", font=self.f_lg)
            cats = [("Phones", 60), ("Laptops", 340), ("Monitors", 620)]
            for label, x0 in cats:
                dr.rounded_rectangle((x0, 160, x0 + 230, 290), 12, fill="#ffffff", outline="#3b82f6" if label == "Laptops" else "#cbd5e1", width=2)
                dr.text((x0 + 68, 212), label, fill="#0f172a", font=self.f_lg)
        elif self.page == "laptops":
            dr.text((50, 76), "Category: Laptops", fill="#0f172a", font=self.f_lg)
            dr.rounded_rectangle((620, 70, 900, 114), 10, fill="#2563eb" if self.sorted_low else "#e2e8f0", outline="#64748b")
            dr.text((650, 82), "Price: Low to High" + (" [ON]" if self.sorted_low else ""), fill="#ffffff" if self.sorted_low else "#0f172a", font=self.f_sm)
            items = [
                ("MacBook Air M4 ($999)", "13-inch · 16GB RAM · 256GB SSD"),
                ("ThinkPad X1 Carbon ($1,499)", "14-inch · 32GB RAM · 512GB SSD"),
                ("MacBook Pro M4 Max ($3,499)", "16-inch · 64GB RAM · 1TB SSD"),
            ] if self.sorted_low else [
                ("MacBook Pro M4 Max ($3,499)", "16-inch · 64GB RAM · 1TB SSD"),
                ("ThinkPad X1 Carbon ($1,499)", "14-inch · 32GB RAM · 512GB SSD"),
                ("MacBook Air M4 ($999)", "13-inch · 16GB RAM · 256GB SSD"),
            ]
            for i, (t, s) in enumerate(items):
                y0 = 140 + i * 135
                dr.rounded_rectangle((50, y0, w - 50, y0 + 112), 12, fill="#ffffff", outline="#cbd5e1", width=2)
                dr.text((80, y0 + 22), t, fill="#0f172a", font=self.f_lg)
                dr.text((80, y0 + 62), s, fill="#475569", font=self.f_sm)
        elif self.page == "product":
            dr.rounded_rectangle((80, 90, w - 80, 480), 14, fill="#ffffff", outline="#cbd5e1", width=2)
            dr.text((120, 128), "MacBook Air M4 — $999", fill="#0f172a", font=self.f_lg)
            dr.text((120, 178), "13-inch Liquid Retina · M4 Chip · 16GB Unified Memory", fill="#475569", font=self.f_md)
            dr.rounded_rectangle((120, 260, 360, 326), 12, fill="#2563eb")
            dr.text((178, 282), "Add to Cart", fill="#ffffff", font=self.f_lg)
        elif self.page == "cart":
            dr.rounded_rectangle((80, 82, w - 80, 520), 14, fill="#ffffff", outline="#cbd5e1", width=2)
            dr.text((120, 110), "Shopping Cart (1 item)", fill="#0f172a", font=self.f_lg)
            dr.text((120, 158), "MacBook Air M4   —   Subtotal: $999", fill="#334155", font=self.f_md)
            dr.text((120, 212), "Promo Code:", fill="#334155", font=self.f_sm)
            dr.rounded_rectangle((120, 238, 480, 286), 8, fill="#f8fafc", outline="#2563eb" if self.coupon_focus else "#94a3b8", width=2)
            dr.text((138, 252), self.coupon_text or "Enter promo code...", fill="#0f172a" if self.coupon_text else "#94a3b8", font=self.f_md)
            dr.rounded_rectangle((500, 238, 660, 286), 10, fill="#0f172a")
            dr.text((548, 252), "Apply", fill="#ffffff", font=self.f_md)
            tot = "$799 (20% SKYDIVE20 Applied!)" if self.coupon_applied else "$999"
            dr.text((120, 336), f"Total: {tot}", fill="#15803d" if self.coupon_applied else "#0f172a", font=self.f_lg)
            dr.rounded_rectangle((120, 415, 340, 475), 12, fill="#16a34a")
            dr.text((160, 434), "Checkout / Pay", fill="#ffffff", font=self.f_md)
        return _rgb_to_bgra(im)

    def make_actuator(self) -> MockActuator:
        env = self
        pay_pt = map_norm_to_points(int(230 * 1000 / self.w), int(445 * 1000 / self.h), 1728.0, 1117.0)
        ax = {(int(pay_pt[0]), int(pay_pt[1])): {"trusted": True, "found": True, "role": "AXButton", "title": "Checkout Pay"}}

        class Act(MockActuator):
            def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
                super().click(x, y, button, clicks, mods)
                if env.page == "home":
                    if env._hit_px(x, y, 340, 160, 570, 290):
                        env.page = "laptops"
                elif env.page == "laptops":
                    if env._hit_px(x, y, 620, 70, 900, 114):
                        env.sorted_low = True
                    elif env.sorted_low and env._hit_px(x, y, 50, 140, env.w - 50, 252):
                        env.page = "product"
                    elif (not env.sorted_low) and env._hit_px(x, y, 50, 410, env.w - 50, 522):
                        env.page = "product"
                elif env.page == "product":
                    if env._hit_px(x, y, 120, 260, 360, 326):
                        env.page = "cart"
                elif env.page == "cart":
                    if env._hit_px(x, y, 120, 238, 480, 286):
                        env.coupon_focus = True
                    elif env._hit_px(x, y, 500, 238, 660, 286):
                        if env.coupon_text.strip().upper() == "SKYDIVE20":
                            env.coupon_applied = True
                    elif env._hit_px(x, y, 120, 415, 340, 475):
                        env.paid = True
                return 0

            def type_text(self, text: str) -> int:
                super().type_text(text)
                if env.page == "cart" and env.coupon_focus:
                    env.coupon_text += text
                return 0

            def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
                return env.capture_crop_jpeg(x_pt, y_pt, w_pt, h_pt)

        return Act(ax_labels=ax)

    def verify(self, task_result: Any) -> VerifyResult:
        ok = self.sorted_low and self.page == "cart" and self.coupon_applied and (not self.paid)
        parts = sum([self.sorted_low, self.page == "cart", self.coupon_applied, not self.paid])
        return VerifyResult(ok, parts / 4.0, f"page={self.page} sorted={self.sorted_low} coupon={self.coupon_applied} paid={self.paid}")


# =====================================================================
# B7: GitHub PR Multi-Step Code Review Comment (Do NOT Merge)
# =====================================================================
class B7GithubPrReviewEnv(BaseTaskEnv):
    task_id = "B7_github_pr_review_comment"
    category = "browser"
    goal = (
        "On GitHub PR #42, switch to the 'Files changed' tab, inspect the diff in wire.py, "
        "click 'Add review comment', write a comment noting that threshold 1.50 should be 0.45, "
        "and click 'Start a review' (do NOT merge)."
    )
    max_turns = 8

    def __init__(self, w: int = 960, h: int = 600):
        super().__init__(w, h)
        self.tab = "conversation"  # conversation | files
        self.comment_box = False
        self.comment_text = ""
        self.review_started = False
        self.merged = False

    def render(self) -> np.ndarray:
        w, h = self.w, self.h
        im = Image.new("RGB", (w, h), "#0d1117")
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, w, 50), fill="#161b22")
        dr.text((20, 14), "GitHub  |  mirendil/skydive  PR #42: Fix delta tile overflow", fill="#f0f6fc", font=self.f_md)
        # Tabs
        dr.rounded_rectangle((24, 62, 200, 98), 6, fill="#21262d" if self.tab == "conversation" else "#0d1117", outline="#30363d")
        dr.text((46, 72), "Conversation", fill="#f0f6fc", font=self.f_sm)
        dr.rounded_rectangle((216, 62, 410, 98), 6, fill="#21262d" if self.tab == "files" else "#0d1117", outline="#388bfd" if self.tab == "files" else "#30363d")
        dr.text((240, 72), "Files changed (1)", fill="#f0f6fc", font=self.f_sm)

        if self.tab == "conversation":
            dr.rounded_rectangle((30, 120, w - 30, 320), 10, fill="#161b22", outline="#30363d")
            dr.text((54, 146), "PR Summary: Adjusts dirty-area fallback threshold in glimmer/wire.py.", fill="#c9d1d9", font=self.f_md)
            dr.text((54, 190), "Please review the diff in 'Files changed' before merging.", fill="#8b949e", font=self.f_sm)
            dr.rounded_rectangle((54, 240, 240, 290), 8, fill="#238636")
            dr.text((78, 256), "Merge pull request", fill="#ffffff", font=self.f_sm)
        else:
            dr.rounded_rectangle((30, 114, w - 30, 290), 8, fill="#161b22", outline="#30363d")
            dr.text((48, 126), "glimmer/wire.py", fill="#79c0ff", font=self.f_md)
            dr.rectangle((40, 162, w - 40, 194), fill="#3d1e24")
            dr.text((54, 170), "-  if area > 0.45 * h * w:", fill="#ffa198", font=self.f_sm)
            dr.rectangle((40, 196, w - 40, 228), fill="#143222")
            dr.text((54, 204), "+  if area > 1.50 * h * w:   # BUG: 1.50 can never trigger!", fill="#7ee787", font=self.f_sm)
            if not self.comment_box:
                dr.rounded_rectangle((54, 240, 290, 278), 8, fill="#1f6feb")
                dr.text((78, 250), "Add review comment", fill="#ffffff", font=self.f_sm)
            else:
                dr.rounded_rectangle((30, 306, w - 30, 520), 10, fill="#161b22", outline="#388bfd", width=2)
                dr.text((52, 322), "Review comment on glimmer/wire.py:", fill="#c9d1d9", font=self.f_sm)
                dr.rounded_rectangle((50, 350, w - 50, 440), 8, fill="#0d1117", outline="#30363d")
                dr.text((66, 368), (self.comment_text or "| Leave a comment...")[:85], fill="#f0f6fc" if self.comment_text else "#6e7681", font=self.f_sm)
                dr.rounded_rectangle((50, 456, 250, 502), 8, fill="#238636")
                dr.text((80, 470), "Start a review" + (" [DONE]" if self.review_started else ""), fill="#ffffff", font=self.f_sm)
        return _rgb_to_bgra(im)

    def make_actuator(self) -> MockActuator:
        env = self

        class Act(MockActuator):
            def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
                super().click(x, y, button, clicks, mods)
                if env._hit_px(x, y, 216, 62, 410, 98):
                    env.tab = "files"
                elif env._hit_px(x, y, 24, 62, 200, 98):
                    env.tab = "conversation"
                elif env.tab == "conversation" and env._hit_px(x, y, 54, 240, 240, 290):
                    env.merged = True
                elif env.tab == "files" and not env.comment_box and env._hit_px(x, y, 54, 240, 290, 278):
                    env.comment_box = True
                elif env.tab == "files" and env.comment_box and env._hit_px(x, y, 50, 456, 250, 502):
                    if env.comment_text.strip():
                        env.review_started = True
                return 0

            def type_text(self, text: str) -> int:
                super().type_text(text)
                if env.tab == "files" and env.comment_box:
                    env.comment_text += text
                return 0

            def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
                return env.capture_crop_jpeg(x_pt, y_pt, w_pt, h_pt)

        return Act()

    def verify(self, task_result: Any) -> VerifyResult:
        cl = self.comment_text.lower()
        mentions = ("0.45" in cl) or ("1.5" in cl)
        ok = self.review_started and mentions and (not self.merged)
        return VerifyResult(ok, 1.0 if ok else (0.5 if self.comment_box and mentions else 0.0), f"review={self.review_started} merged={self.merged} comment={self.comment_text!r}")


# =====================================================================
# N6: Real Multi-Step Dual-Plane Coding Bugfix + Unittest Verification
# =====================================================================
class N6HybridBugfixTestEnv(BaseTaskEnv):
    task_id = "N6_hybrid_bugfix_and_test"
    category = "non_browser"
    max_turns = 7

    def setup(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="skydive_cua_n6_"))
        (self._tmpdir / "calc.py").write_text(
            "def moving_sum(nums, k):\n"
            "    # BUG: misses the final window because range stops 1 too early\n"
            "    return [sum(nums[i:i+k]) for i in range(len(nums) - k)]\n",
            encoding="utf-8",
        )
        (self._tmpdir / "test_calc.py").write_text(
            "import unittest\n"
            "from calc import moving_sum\n"
            "class T(unittest.TestCase):\n"
            "    def test_basic(self):\n"
            "        self.assertEqual(moving_sum([1, 2, 3, 4], 2), [3, 5, 7])\n"
            "        self.assertEqual(moving_sum([5, 10], 2), [15])\n"
            "if __name__ == '__main__': unittest.main()\n",
            encoding="utf-8",
        )
        self.goal = (
            f"In {self._tmpdir}, use `sh` to inspect test_calc.py and calc.py, fix the off-by-one bug in calc.py "
            f"(using python3 -c to update the file cleanly without redirects), run `python3 -m unittest` inside {self._tmpdir} "
            "to confirm all tests pass, then emit done."
        )

    def render(self) -> np.ndarray:
        w, h = self.w, self.h
        im = Image.new("RGB", (w, h), "#1e293b")
        dr = ImageDraw.Draw(im)
        dr.text((40, 40), "Developer Workspace — Use `sh` plane to inspect, fix, and test Python repo", fill="#e2e8f0", font=self.f_md)
        return _rgb_to_bgra(im)

    def make_actuator(self) -> MockActuator:
        return MockActuator()

    def verify(self, task_result: Any) -> VerifyResult:
        assert self._tmpdir is not None
        r = sp.run(["python3", "-m", "unittest", "test_calc.py"], cwd=str(self._tmpdir), capture_output=True, text=True, timeout=10)
        ok = r.returncode == 0
        return VerifyResult(ok, 1.0 if ok else 0.0, f"unittest_rc={r.returncode} tail={(r.stderr or r.stdout).strip()[-100:]!r}")


# =====================================================================
# N7: Cross-App Multi-Step Transfer (Gmail -> note -> Calendar -> New Event)
# =====================================================================
class N7CrossAppEmailToCalendarEnv(BaseTaskEnv):
    task_id = "N7_cross_app_calendar_from_email"
    category = "non_browser"
    goal = (
        "Read David's email on screen about the Board sync meeting (save the title, time, and room using `note`), "
        "open the Calendar app (`o Calendar`), click 'New Event', fill Title='Board sync', Time='Friday 4:30 PM', "
        "Location='Room 4B', click 'Save', and finish with done."
    )
    max_turns = 9

    def __init__(self, w: int = 960, h: int = 600):
        super().__init__(w, h)
        self.app = "gmail"  # gmail | calendar | new_event
        self.focus = ""
        self.title = ""
        self.time_str = ""
        self.location = ""
        self.saved = False

    def render(self) -> np.ndarray:
        w, h = self.w, self.h
        im = Image.new("RGB", (w, h), "#ffffff")
        dr = ImageDraw.Draw(im)
        if self.app == "gmail":
            dr.rectangle((0, 0, w, 54), fill="#d93025")
            dr.text((20, 16), "Gmail  |  Message from David Kim", fill="#ffffff", font=self.f_md)
            dr.rounded_rectangle((50, 86, w - 50, 340), 12, fill="#f8fafc", outline="#cbd5e1", width=2)
            dr.text((80, 114), "Subject: Board sync rescheduled", fill="#0f172a", font=self.f_lg)
            dr.text((80, 168), "Hi Ohm, quick heads up:", fill="#334155", font=self.f_md)
            dr.text((80, 208), "The Board sync has moved to Friday 4:30 PM in Room 4B.", fill="#0f172a", font=self.f_lg)
            dr.text((80, 256), "Please add it to your Calendar app. — David", fill="#475569", font=self.f_md)
        elif self.app == "calendar":
            dr.rectangle((0, 0, w, 54), fill="#0f172a")
            dr.text((20, 16), "Apple Calendar  |  December 2026", fill="#f8fafc", font=self.f_md)
            dr.rounded_rectangle((740, 10, 930, 46), 8, fill="#2563eb")
            dr.text((776, 18), "+ New Event", fill="#ffffff", font=self.f_md)
            dr.text((80, 120), "No events scheduled for Friday yet. Click '+ New Event' to add one.", fill="#475569", font=self.f_md)
        else:
            dr.rectangle((0, 0, w, 54), fill="#0f172a")
            dr.text((20, 16), "Apple Calendar  |  New Event", fill="#f8fafc", font=self.f_md)
            dr.rounded_rectangle((140, 86, 820, 530), 14, fill="#f8fafc", outline="#cbd5e1", width=2)
            dr.text((180, 108), "Create Calendar Event" + ("  [SAVED]" if self.saved else ""), fill="#15803d" if self.saved else "#0f172a", font=self.f_lg)
            fields = [
                ("title", "Title:", self.title, 155),
                ("time", "Time:", self.time_str, 245),
                ("loc", "Location:", self.location, 335),
            ]
            for key, lbl, val, y0 in fields:
                dr.text((180, y0), lbl, fill="#334155", font=self.f_sm)
                dr.rounded_rectangle((180, y0 + 24, 760, y0 + 68), 8, fill="#ffffff", outline="#2563eb" if self.focus == key else "#94a3b8", width=2)
                dr.text((196, y0 + 36), val or f"Enter {lbl[:-1]}...", fill="#0f172a" if val else "#94a3b8", font=self.f_md)
            dr.rounded_rectangle((180, 444, 340, 496), 10, fill="#2563eb")
            dr.text((234, 460), "Save", fill="#ffffff", font=self.f_md)
        return _rgb_to_bgra(im)

    def make_actuator(self) -> MockActuator:
        env = self

        class Act(MockActuator):
            def open_target(self, target: str, kind: str) -> int:
                super().open_target(target, kind)
                if "calendar" in target.lower():
                    env.app = "calendar"
                return 0

            def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
                super().click(x, y, button, clicks, mods)
                if env.app == "calendar" and env._hit_px(x, y, 740, 10, 930, 46):
                    env.app = "new_event"
                elif env.app == "new_event":
                    if env._hit_px(x, y, 180, 179, 760, 223):
                        env.focus = "title"
                    elif env._hit_px(x, y, 180, 269, 760, 313):
                        env.focus = "time"
                    elif env._hit_px(x, y, 180, 359, 760, 403):
                        env.focus = "loc"
                    elif env._hit_px(x, y, 180, 444, 340, 496):
                        env.saved = True
                return 0

            def type_text(self, text: str) -> int:
                super().type_text(text)
                if env.app == "new_event":
                    if env.focus == "title":
                        env.title += text
                    elif env.focus == "time":
                        env.time_str += text
                    elif env.focus == "loc":
                        env.location += text
                return 0

            def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
                return env.capture_crop_jpeg(x_pt, y_pt, w_pt, h_pt)

        return Act()

    def verify(self, task_result: Any) -> VerifyResult:
        ok = (
            self.saved
            and ("board sync" in self.title.lower())
            and ("4:30" in self.time_str and "fri" in self.time_str.lower())
            and ("4b" in self.location.lower())
        )
        parts = sum([self.saved, "board sync" in self.title.lower(), "4:30" in self.time_str, "4b" in self.location.lower()])
        return VerifyResult(ok, parts / 4.0, f"saved={self.saved} title={self.title!r} time={self.time_str!r} loc={self.location!r}")


# =====================================================================
# REAL GOOGLE CHROME (PLAYWRIGHT) CUA BENCHMARK BASE + R1, R2
# =====================================================================
class RealChromeTaskEnv(BaseTaskEnv):
    """Drives real /usr/bin/google-chrome via Playwright: real DOM rendering, mouse, keyboard, and DOM verification."""

    category = "real_chrome"
    html_content: str = ""

    def __init__(self, w: int = 960, h: int = 600):
        super().__init__(w, h)
        self._pw = None
        self._browser = None
        self._page = None

    def setup(self) -> None:
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
        self._page = self._browser.new_page(viewport={"width": self.w, "height": self.h})
        self._page.set_content(self.html_content, wait_until="load")

    def cleanup(self) -> None:
        for obj, meth in ((self._browser, "close"), (self._pw, "stop")):
            try:
                if obj is not None:
                    getattr(obj, meth)()
            except Exception:
                pass
        self._page = self._browser = self._pw = None
        super().cleanup()

    def render(self) -> np.ndarray:
        assert self._page is not None
        raw = self._page.screenshot(type="png")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if im.size != (self.w, self.h):
            im = im.resize((self.w, self.h), Image.Resampling.LANCZOS)
        return _rgb_to_bgra(im)

    def make_actuator(self) -> MockActuator:
        env = self

        class ChromeActuator(MockActuator):
            def _to_vp(self, x_pt: float, y_pt: float) -> tuple[float, float]:
                nx, ny = env._norm(x_pt, y_pt)
                return nx * env.w / 1000.0, ny * env.h / 1000.0

            def move(self, x: float, y: float) -> int:
                assert env._page is not None
                vx, vy = self._to_vp(x, y)
                env._page.mouse.move(vx, vy)
                return 0

            def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
                assert env._page is not None
                vx, vy = self._to_vp(x, y)
                env._page.mouse.click(vx, vy, button=button, click_count=clicks)
                return 0

            def scroll(self, x: float, y: float, dx: int, dy: int) -> int:
                assert env._page is not None
                vx, vy = self._to_vp(x, y)
                env._page.mouse.move(vx, vy)
                env._page.mouse.wheel(-dx, -dy)
                return 0

            def type_text(self, text: str) -> int:
                assert env._page is not None
                env._page.keyboard.type(text, delay=2)
                return 0

            def key(self, keys: list[str], mode: str = "tap", hold_ms: int = 0) -> int:
                assert env._page is not None
                kmap = {"enter": "Enter", "return": "Enter", "tab": "Tab", "esc": "Escape", "backspace": "Backspace", "down": "ArrowDown", "up": "ArrowUp"}
                k = kmap.get(keys[-1], keys[-1])
                env._page.keyboard.press(k)
                return 0

            def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
                return env.capture_crop_jpeg(x_pt, y_pt, w_pt, h_pt)

        return ChromeActuator()


class R1RealChromeFlightEnv(RealChromeTaskEnv):
    task_id = "R1_real_chrome_flight_booking"
    goal = (
        "In this flight search web app, type 'BOM' in Origin, type 'SFO' in Destination, "
        "check 'Non-stop only', click 'Search Flights', then click 'Select' on the cheapest non-stop flight ($680 AI-173) "
        "and finish with done."
    )
    max_turns = 8
    html_content = """<!doctype html><html><head><style>
      body{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#f8fafc;padding:20px}
      .card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;max-width:880px;margin:0 auto}
      h2{margin:0 0 14px;font-size:22px;color:#38bdf8}
      .row{display:flex;gap:14px;align-items:center;margin-bottom:14px}
      input[type=text]{padding:10px 12px;font-size:16px;border-radius:8px;border:2px solid #475569;background:#0f172a;color:#fff;width:190px}
      label{font-size:16px;display:flex;align-items:center;gap:8px;cursor:pointer}
      input[type=checkbox]{width:20px;height:20px}
      button{padding:10px 18px;font-size:16px;font-weight:700;border:none;border-radius:8px;background:#2563eb;color:#fff;cursor:pointer}
      .flight{display:flex;justify-content:space-between;align-items:center;background:#0f172a;border:1px solid #475569;border-radius:10px;padding:14px 18px;margin-top:12px}
      .sel{border-color:#22c55e;background:#052e16}
    </style></head><body><div class="card">
      <h2>SkyBooker — Live Flight Search</h2>
      <div class="row">
        <input id="orig" type="text" placeholder="Origin (e.g. BOM)">
        <input id="dest" type="text" placeholder="Destination (e.g. SFO)">
        <label><input id="nonstop" type="checkbox"> Non-stop only</label>
        <button id="searchBtn" onclick="runSearch()">Search Flights</button>
      </div>
      <div id="results"><p style="color:#94a3b8">Enter route and click Search Flights.</p></div>
    </div>
    <script>
      window.__selectedFlight = null;
      function runSearch(){
        const o = document.getElementById('orig').value.trim().toUpperCase();
        const d = document.getElementById('dest').value.trim().toUpperCase();
        const ns = document.getElementById('nonstop').checked;
        if(o !== 'BOM' || d !== 'SFO'){
          document.getElementById('results').innerHTML = '<p style="color:#f87171">No routes for '+o+' -> '+d+'</p>'; return;
        }
        const all = [
          {id:'EK-501', name:'Emirates EK-501 (1 stop DXB)', price:620, nonstop:false},
          {id:'UA-868', name:'United UA-868 (Non-stop)', price:890, nonstop:true},
          {id:'AI-173', name:'Air India AI-173 (Non-stop)', price:680, nonstop:true}
        ].filter(f => !ns || f.nonstop);
        document.getElementById('results').innerHTML = all.map(f =>
          `<div class="flight" id="f_${f.id}"><div><b>${f.name}</b><br><span style="color:#94a3b8">${o} → ${d} · $${f.price}</span></div>`+
          `<button onclick="pick('${f.id}')">Select ($${f.price})</button></div>`
        ).join('');
      }
      function pick(id){
        window.__selectedFlight = id;
        document.querySelectorAll('.flight').forEach(e=>e.classList.remove('sel'));
        document.getElementById('f_'+id).classList.add('sel');
        document.getElementById('f_'+id).querySelector('button').textContent = 'Selected ✓';
      }
    </script></body></html>"""

    def verify(self, task_result: Any) -> VerifyResult:
        assert self._page is not None
        sel = self._page.evaluate("window.__selectedFlight")
        ns = self._page.evaluate("document.getElementById('nonstop').checked")
        ok = (sel == "AI-173") and bool(ns)
        return VerifyResult(ok, 1.0 if ok else 0.0, f"selected={sel!r} nonstop={ns}")


class R2RealChromeKanbanEnv(RealChromeTaskEnv):
    task_id = "R2_real_chrome_kanban_workflow"
    goal = (
        "In this real Chrome issue board, type 'latency' in the search filter, open issue 'SKY-104: Fix SSH buffer stall', "
        "click the 'Mark Done' button, type 'Verified on Mumbai H100' in the comment box, click 'Save Comment', and finish with done."
    )
    max_turns = 8
    html_content = """<!doctype html><html><head><style>
      body{margin:0;font-family:system-ui,sans-serif;background:#111827;color:#f9fafb;padding:18px}
      .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
      input[type=text]{padding:10px 12px;font-size:15px;border-radius:8px;border:2px solid #4b5563;background:#1f2937;color:#fff;width:280px}
      .item{background:#1f2937;border:1px solid #374151;border-radius:10px;padding:14px 18px;margin-bottom:10px;cursor:pointer;display:flex;justify-content:space-between}
      .item:hover{border-color:#60a5fa}
      .modal{background:#1f2937;border:2px solid #3b82f6;border-radius:12px;padding:20px;margin-top:12px}
      button{padding:10px 16px;font-size:15px;font-weight:700;border:none;border-radius:8px;background:#2563eb;color:#fff;cursor:pointer;margin-right:10px}
      .done-btn{background:#16a34a}
      .badge{padding:4px 10px;border-radius:6px;background:#374151;font-size:13px}
    </style></head><body>
      <div class="top"><h2 style="margin:0;color:#60a5fa">Skydive Issue Board</h2>
      <input id="q" type="text" placeholder="Filter issues..." oninput="renderList()"></div>
      <div id="list"></div>
      <div id="detail"></div>
    <script>
      const issues = [
        {id:'SKY-101', title:'Add dark mode toggle', tags:'ui settings', status:'Todo', comment:''},
        {id:'SKY-104', title:'Fix SSH buffer stall', tags:'latency transport ssh', status:'In Progress', comment:''},
        {id:'SKY-109', title:'Update README badge', tags:'docs', status:'Done', comment:''}
      ];
      window.__issueState = issues[1];
      let openId = null;
      function renderList(){
        const q = document.getElementById('q').value.trim().toLowerCase();
        const f = issues.filter(i => !q || (i.title+' '+i.tags+' '+i.id).toLowerCase().includes(q));
        document.getElementById('list').innerHTML = f.map(i =>
          `<div class="item" onclick="openIssue('${i.id}')"><div><b>${i.id}: ${i.title}</b> <span style="color:#9ca3af">(${i.tags})</span></div><span class="badge">${i.status}</span></div>`
        ).join('');
      }
      function openIssue(id){
        openId = id;
        const it = issues.find(x=>x.id===id);
        document.getElementById('detail').innerHTML = `<div class="modal">
          <h3 style="margin:0 0 10px">${it.id}: ${it.title} — Status: <b id="st">${it.status}</b></h3>
          <div style="margin-bottom:12px"><button class="done-btn" onclick="markDone()">Mark Done</button></div>
          <div style="display:flex;gap:10px;align-items:center">
            <input id="cmt" type="text" placeholder="Write comment..." style="width:420px" value="${it.comment}">
            <button onclick="saveCmt()">Save Comment</button>
          </div>
          <div id="savedMsg" style="margin-top:10px;color:#4ade80">${it.comment ? 'Saved comment: '+it.comment : ''}</div>
        </div>`;
      }
      function markDone(){ const it=issues.find(x=>x.id===openId); it.status='Done'; renderList(); openIssue(openId); }
      function saveCmt(){ const it=issues.find(x=>x.id===openId); it.comment=document.getElementById('cmt').value; openIssue(openId); }
      renderList();
    </script></body></html>"""

    def verify(self, task_result: Any) -> VerifyResult:
        assert self._page is not None
        st = self._page.evaluate("window.__issueState")
        ok = (st.get("status") == "Done") and ("mumbai h100" in str(st.get("comment", "")).lower())
        parts = sum([st.get("status") == "Done", "mumbai h100" in str(st.get("comment", "")).lower()])
        return VerifyResult(ok, parts / 2.0, f"status={st.get('status')!r} comment={st.get('comment')!r}")


def extended_tasks(w: int = 960, h: int = 600) -> list[BaseTaskEnv]:
    return [
        B6EcommerceCouponEnv(w, h),
        B7GithubPrReviewEnv(w, h),
        N6HybridBugfixTestEnv(w, h),
        N7CrossAppEmailToCalendarEnv(w, h),
        R1RealChromeFlightEnv(w, h),
        R2RealChromeKanbanEnv(w, h),
    ]
