"""M2 Native macOS RISC-v2 Executor, Pre-Click Visual Guard, AX Safety Gate, and Risk-Gated Shell.

Executes all 14 RISC-v2 opcodes via compiled `glimmer/act.dylib` (on macOS) OR `MockActuator`
(for deterministic unit/integration tests on Linux & macOS without touching the user's real desktop).
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np

from glimmer.isa import Action, map_norm_to_points
from glimmer.telemetry import MacTelemetryProbe
from glimmer.writer import WriterHarness

# macOS virtual keycodes (US ANSI)
MAC_KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26,
    "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
    "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
    ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
    "backspace": 51, "esc": 53, "escape": 53, "delete": 117,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
    "home": 115, "pageup": 116, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
}

# CGEventFlags bitmasks
MAC_MOD_FLAGS: dict[str, int] = {
    "shift": 1 << 17,
    "ctrl": 1 << 18,
    "control": 1 << 18,
    "alt": 1 << 19,
    "opt": 1 << 19,
    "option": 1 << 19,
    "cmd": 1 << 20,
    "command": 1 << 20,
}

# Destructive UI button labels that ALWAYS pause for explicit user confirmation (even in auto mode!)
DESTRUCTIVE_UI_RE = re.compile(
    r"\b(send|delete|trash|remove|erase|pay|purchase|buy now|checkout|transfer|"
    r"submit|publish|empty trash|sign out|log out|format|reset|confirm payment|place order)\b",
    re.I,
)

# Risky shell patterns that ALWAYS require confirmation
RISKY_SHELL_RE = re.compile(
    r"(\b(rm|rmdir|sudo|su|chmod|chown|mv|dd|mkfs|diskutil|kill|killall|pkill|shutdown|reboot|"
    r"git\s+push|git\s+reset|git\s+clean|ssh|scp|rsync|curl\b.*-[a-zA-Z]*[XFd]|wget\b.*--post|"
    r"npm\s+publish|pip\s+uninstall|brew\s+uninstall|security\s+find)\b|"
    r"(^|[ \t])>|>>|~/\.ssh|~/\.aws|keychain|\.env\b)",
    re.I,
)


def is_destructive_ax_label(ax_info: dict[str, Any]) -> str | None:
    """Return matched destructive keyword if AX element under (x, y) is risky (e.g. Gmail Send)."""
    if not ax_info or not ax_info.get("found"):
        return None
    role = str(ax_info.get("role") or "")
    # Focus on clickable/actionable controls
    if role and not any(k in role for k in ("Button", "MenuItem", "Link", "Group", "StaticText")):
        return None
    text = f"{ax_info.get('title', '')} {ax_info.get('desc', '')}".strip()
    m = DESTRUCTIVE_UI_RE.search(text)
    return m.group(0) if m else None


def classify_shell_risk(cmd: str) -> tuple[bool, str]:
    """Return (is_risky, reason) for a `sh CMD` opcode."""
    m = RISKY_SHELL_RE.search(cmd)
    if m:
        return True, f"risky shell pattern {m.group(0).strip()!r}"
    return False, "read-only/local"


def patch_changed_fraction(
    frame_a: np.ndarray, frame_b: np.ndarray, norm_x: int, norm_y: int, radius: int = 32
) -> float:
    """Compare a 64x64 pixel patch around normalized (norm_x, norm_y) between two BGRA frames."""
    if frame_a.shape != frame_b.shape:
        return 1.0
    h, w = frame_a.shape[:2]
    cx = int(round((norm_x / 1000.0) * (w - 1)))
    cy = int(round((norm_y / 1000.0) * (h - 1)))
    x0, x1 = max(0, cx - radius), min(w, cx + radius)
    y0, y1 = max(0, cy - radius), min(h, cy + radius)
    pa = frame_a[y0:y1, x0:x1, :3].astype(np.int16)
    pb = frame_b[y0:y1, x0:x1, :3].astype(np.int16)
    if pa.size == 0:
        return 0.0
    diff = np.abs(pa - pb).max(axis=2) > 12
    return float(diff.mean())


@dataclass
class ExecOutcome:
    ok: bool
    status: str  # "ok" | "aborted" | "blocked" | "needs_confirm" | "zoom" | "done" | "fail" | "ask" | "think"
    detail: str = ""
    extra: dict[str, Any] | None = None


class NativeMacActuator:
    """Direct ctypes wrapper over compiled glimmer/act.dylib."""

    def __init__(self, dylib_path: Path | None = None):
        p = dylib_path or (Path(__file__).resolve().parent / "act.dylib")
        if not p.is_file():
            raise FileNotFoundError(f"Compile glimmer/act.mm -> {p} first on macOS.")
        lib = C.CDLL(str(p))
        lib.act_has_accessibility.restype = C.c_int
        lib.act_is_interrupted.restype = C.c_int
        lib.act_watchdog_clear.restype = None
        lib.act_watchdog_start.restype = C.c_int
        lib.act_watchdog_stop.restype = None
        lib.act_release_all_modifiers.restype = None
        lib.act_move.argtypes = [C.c_double, C.c_double]
        lib.act_move.restype = C.c_int
        lib.act_glide_to.argtypes = [C.c_double, C.c_double, C.c_int]
        lib.act_glide_to.restype = C.c_int
        lib.act_click.argtypes = [C.c_double, C.c_double, C.c_int, C.c_int, C.c_uint64]
        lib.act_click.restype = C.c_int
        lib.act_drag.argtypes = [C.c_double, C.c_double, C.c_double, C.c_double, C.c_uint64, C.c_int]
        lib.act_drag.restype = C.c_int
        lib.act_scroll.argtypes = [C.c_double, C.c_double, C.c_int, C.c_int]
        lib.act_scroll.restype = C.c_int
        lib.act_key.argtypes = [C.c_uint16, C.c_uint64, C.c_int, C.c_int]
        lib.act_key.restype = C.c_int
        lib.act_type_unicode.argtypes = [C.c_char_p]
        lib.act_type_unicode.restype = C.c_int
        lib.act_clip_get.argtypes = [C.c_char_p, C.c_int]
        lib.act_clip_get.restype = C.c_int
        lib.act_clip_set.argtypes = [C.c_char_p]
        lib.act_clip_set.restype = C.c_int
        lib.act_paste_rich.argtypes = [C.c_char_p, C.c_char_p]
        lib.act_paste_rich.restype = C.c_int
        lib.act_open_url.argtypes = [C.c_char_p]
        lib.act_open_url.restype = C.c_int
        lib.act_ax_at_point.argtypes = [C.c_double, C.c_double, C.c_char_p, C.c_int]
        lib.act_ax_at_point.restype = C.c_int
        lib.act_ax_snap.argtypes = [
            C.c_double, C.c_double, C.c_double,
            C.POINTER(C.c_double), C.POINTER(C.c_double),
            C.c_char_p, C.c_int,
        ]
        lib.act_ax_snap.restype = C.c_int
        lib.act_ax_probe.argtypes = [C.c_char_p, C.c_double, C.c_double, C.c_char_p, C.c_int]
        lib.act_ax_probe.restype = C.c_int
        lib.act_capture_retina_crop.argtypes = [C.c_double, C.c_double, C.c_double, C.c_double, C.c_char_p]
        lib.act_capture_retina_crop.restype = C.c_int
        self.lib = lib

    def has_accessibility(self) -> bool:
        return bool(self.lib.act_has_accessibility())

    def start_watchdog(self) -> int:
        return int(self.lib.act_watchdog_start())

    def stop_watchdog(self) -> None:
        self.lib.act_watchdog_stop()

    def clear_interrupt(self) -> None:
        self.lib.act_watchdog_clear()

    def interrupted_reason(self) -> str | None:
        rc = int(self.lib.act_is_interrupted())
        if rc == 0:
            return None
        return {1: "Esc key", 2: "human click", 3: "human mouse move", 4: "human scroll"}.get(rc, f"interrupt({rc})")

    def release_modifiers(self) -> None:
        self.lib.act_release_all_modifiers()

    def move(self, x: float, y: float) -> int:
        return int(self.lib.act_glide_to(x, y, 0))

    def ax_snap(self, x: float, y: float, max_radius: float = 24.0) -> tuple[float, float, dict[str, Any]]:
        ox, oy = C.c_double(x), C.c_double(y)
        buf = C.create_string_buffer(2048)
        rc = int(self.lib.act_ax_snap(x, y, max_radius, C.byref(ox), C.byref(oy), buf, len(buf)))
        if rc <= 0:
            return x, y, {}
        try:
            info = json.loads(buf.value.decode("utf-8", errors="replace"))
        except ValueError:
            info = {"snapped": rc}
        return float(ox.value), float(oy.value), info

    def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
        b = {"left": 0, "right": 1, "middle": 2}.get(button, 0)
        mf = 0
        for m in mods:
            mf |= MAC_MOD_FLAGS.get(m, 0)
        return int(self.lib.act_click(x, y, b, clicks, mf))

    def drag(self, x1: float, y1: float, x2: float, y2: float, mods: list[str]) -> int:
        mf = 0
        for m in mods:
            mf |= MAC_MOD_FLAGS.get(m, 0)
        return int(self.lib.act_drag(x1, y1, x2, y2, mf, 12))

    def scroll(self, x: float, y: float, dx: int, dy: int) -> int:
        return int(self.lib.act_scroll(x, y, dx, dy))

    def key(self, keys: list[str], mode: str = "tap", hold_ms: int = 0) -> int:
        mf = 0
        for m in keys[:-1]:
            mf |= MAC_MOD_FLAGS.get(m, 0)
        kc = MAC_KEYCODES.get(keys[-1])
        if kc is None:
            raise ValueError(f"Unsupported macOS keycode for {keys[-1]!r}")
        mcode = {"tap": 0, "down": 1, "up": 2, "hold": 3}.get(mode, 0)
        return int(self.lib.act_key(kc, mf, mcode, hold_ms))

    def type_text(self, text: str) -> int:
        if len(text) > 24 or "\n" in text:
            # Clipboard-preserving fast paste for URLs & email drafts!
            saved = self.clip_get()
            self.clip_set(text)
            time.sleep(0.015)
            rc = self.key(["cmd", "v"], "tap", 0)
            time.sleep(0.06)
            if saved is not None:
                self.clip_set(saved)
            return rc
        return int(self.lib.act_type_unicode(text.encode("utf-8")))

    def clip_get(self) -> str:
        buf = C.create_string_buffer(65536)
        n = int(self.lib.act_clip_get(buf, len(buf)))
        return buf.value.decode("utf-8", errors="replace") if n >= 0 else ""

    def clip_set(self, text: str) -> int:
        return int(self.lib.act_clip_set(text.encode("utf-8")))

    def paste_rich(self, plain: str, html_str: str) -> int:
        return int(self.lib.act_paste_rich(plain.encode("utf-8"), html_str.encode("utf-8")))

    def open_target(self, target: str, kind: str) -> int:
        if kind == "url":
            return int(self.lib.act_open_url(target.encode("utf-8")))
        r = sp.run(["/usr/bin/open", "-a", target], capture_output=True, text=True, timeout=10)
        return int(r.returncode)

    def ax_at_point(self, x: float, y: float) -> dict[str, Any]:
        buf = C.create_string_buffer(4096)
        n = int(self.lib.act_ax_at_point(x, y, buf, len(buf)))
        if n <= 0:
            return {}
        try:
            return json.loads(buf.value.decode("utf-8", errors="replace"))
        except ValueError:
            return {}

    def ax_probe(self, query: str, disp_w: float, disp_h: float) -> dict[str, Any]:
        buf = C.create_string_buffer(16384)
        n = int(self.lib.act_ax_probe(query.encode("utf-8"), disp_w, disp_h, buf, len(buf)))
        if n <= 0:
            return {"items": []}
        try:
            return json.loads(buf.value.decode("utf-8", errors="replace"))
        except ValueError:
            return {"items": []}

    def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            path = Path(tf.name)
        try:
            rc = int(self.lib.act_capture_retina_crop(x_pt, y_pt, w_pt, h_pt, str(path).encode("utf-8")))
            if rc == 0 and path.is_file() and path.stat().st_size > 0:
                return path.read_bytes()
            return None
        finally:
            path.unlink(missing_ok=True)


class MockActuator:
    """Deterministic in-memory actuator for safe unit & integration tests (zero OS side effects)."""

    def __init__(self, ax_labels: dict[tuple[int, int], dict[str, Any]] | None = None):
        self.events: list[tuple] = []
        self.clipboard: str = ""
        self.interrupted: str | None = None
        self.ax_labels = ax_labels or {}
        self.front_app: str = "Finder"

    def has_accessibility(self) -> bool:
        return True

    def start_watchdog(self) -> int:
        return 0

    def stop_watchdog(self) -> None:
        pass

    def clear_interrupt(self) -> None:
        self.interrupted = None

    def interrupted_reason(self) -> str | None:
        return self.interrupted

    def release_modifiers(self) -> None:
        self.events.append(("release_modifiers",))

    def move(self, x: float, y: float) -> int:
        self.events.append(("move", x, y))
        return 0

    def click(self, x: float, y: float, button: str, clicks: int, mods: list[str]) -> int:
        self.events.append(("click", x, y, button, clicks, list(mods)))
        return 0

    def drag(self, x1: float, y1: float, x2: float, y2: float, mods: list[str]) -> int:
        self.events.append(("drag", x1, y1, x2, y2, list(mods)))
        return 0

    def scroll(self, x: float, y: float, dx: int, dy: int) -> int:
        self.events.append(("scroll", x, y, dx, dy))
        return 0

    def key(self, keys: list[str], mode: str = "tap", hold_ms: int = 0) -> int:
        self.events.append(("key", list(keys), mode, hold_ms))
        return 0

    def type_text(self, text: str) -> int:
        self.events.append(("type", text))
        return 0

    def clip_get(self) -> str:
        self.events.append(("clip_get",))
        return self.clipboard

    def clip_set(self, text: str) -> int:
        self.clipboard = text
        self.events.append(("clip_set", text))
        return 0

    def paste_rich(self, plain: str, html_str: str) -> int:
        self.events.append(("paste_rich", plain, html_str))
        return self.type_text(plain)

    def open_target(self, target: str, kind: str) -> int:
        self.events.append(("open", target, kind))
        if kind == "app":
            self.front_app = target
        return 0

    def ax_at_point(self, x: float, y: float) -> dict[str, Any]:
        for (ax, ay), info in self.ax_labels.items():
            if abs(ax - x) <= 60 and abs(ay - y) <= 40:
                return info
        return {"trusted": True, "found": False}

    def ax_snap(self, x: float, y: float, max_radius: float = 24.0) -> tuple[float, float, dict[str, Any]]:
        best = None
        best_d = 1e9
        for (ax, ay), info in self.ax_labels.items():
            if not info.get("found"):
                continue
            role = str(info.get("role") or "")
            if role not in ("AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXMenuItem", "AXTabButton"):
                continue
            rect = info.get("rect")
            if rect and (rect[2] > 260 or rect[3] > 90):
                continue
            d = ((ax - x) ** 2 + (ay - y) ** 2) ** 0.5
            if d <= max_radius and d < best_d:
                best_d = d
                best = (float(ax), float(ay), {**info, "snapped": 2, "dx": round(ax - x, 1), "dy": round(ay - y, 1)})
        if best is not None:
            return best
        return x, y, {}

    def ax_probe(self, query: str, disp_w: float, disp_h: float) -> dict[str, Any]:
        self.events.append(("ax_probe", query))
        return {"trusted": True, "app": self.front_app, "items": [{"role": "AXButton", "label": "Reply", "x": 210, "y": 640}]}

    def capture_retina_crop(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> bytes | None:
        self.events.append(("retina_zoom", round(x_pt, 1), round(y_pt, 1), round(w_pt, 1), round(h_pt, 1)))
        return b"\xff\xd8\xff\xd9"


class ActionExecutor:
    """Executes parsed RISC-v2 actions with pre-click visual guard, AX safety gate, and risk-gated `sh`."""

    def __init__(
        self,
        actuator: Any,
        display_w: float = 1728.0,
        display_h: float = 1117.0,
        confirm_cb: Callable[[str], bool] | None = None,
        allow_shell: bool = True,
        telemetry_probe: MacTelemetryProbe | None = None,
        writer: WriterHarness | None = None,
    ):
        self.act = actuator
        self.display_w = display_w
        self.display_h = display_h
        self.confirm_cb = confirm_cb
        self.allow_shell = allow_shell
        self.telemetry = telemetry_probe or MacTelemetryProbe()
        self.writer = writer or WriterHarness()

    def _ask_confirm(self, reason: str) -> bool:
        if self.confirm_cb is None:
            return False  # Fail closed if no interactive confirmer is wired!
        return bool(self.confirm_cb(reason))

    def execute(
        self,
        action: Action,
        *,
        ref_frame: np.ndarray | None = None,
        live_frame_fn: Callable[[], np.ndarray | None] | None = None,
        zoom_box: tuple[int, int, int, int] | None = None,
        expected_app: str | None = None,
        pixel_guard_threshold: float = 0.06,
    ) -> ExecOutcome:
        # 1. Human-wins hardware interrupt check (<10 ns)
        intr = self.act.interrupted_reason()
        if intr:
            self.act.release_modifiers()
            return ExecOutcome(False, "aborted", f"human interrupt ({intr})")

        op = action.op
        a = action.args

        if op in ("done", "fail", "ask", "think"):
            return ExecOutcome(True, op, a.get("msg", ""))

        if op == "note":
            return ExecOutcome(True, "note", a["text"], {"note": a["text"]})

        if op == "wait":
            return ExecOutcome(True, "wait", f"settle max={a['ms']}ms", {"ms": a["ms"]})

        if op == "z":
            p1 = map_norm_to_points(a["x1"], a["y1"], self.display_w, self.display_h, zoom_box)
            p2 = map_norm_to_points(a["x2"], a["y2"], self.display_w, self.display_h, zoom_box)
            jpg = self.act.capture_retina_crop(p1[0], p1[1], max(8.0, p2[0] - p1[0]), max(8.0, p2[1] - p1[1]))
            box = (a["x1"], a["y1"], a["x2"], a["y2"])
            return ExecOutcome(True, "zoom", f"retina crop {box}", {"zoom_box": box, "jpeg": jpg})

        if op == "ax":
            if a["mode"] == "point":
                px, py = map_norm_to_points(a["x"], a["y"], self.display_w, self.display_h, zoom_box)
                info = self.act.ax_at_point(px, py)
                return ExecOutcome(True, "ok", f"ax@{a['x']},{a['y']}={json.dumps(info, separators=(',', ':'))[:200]}", {"ax": info})
            res = self.act.ax_probe(a.get("query", ""), self.display_w, self.display_h)
            return ExecOutcome(True, "ok", f"ax={json.dumps(res.get('items', []), separators=(',', ':'))[:350]}", {"ax": res})

        if op == "m":
            px, py = map_norm_to_points(a["x"], a["y"], self.display_w, self.display_h, zoom_box)
            rc = self.act.move(px, py)
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"glide({px},{py})")

        if op == "n":
            cur = self.telemetry.sample()
            nx_pt = max(0.0, min(self.display_w - 1.0, cur.cursor_x + (a["dx"] / 1000.0) * (self.display_w - 1.0)))
            ny_pt = max(0.0, min(self.display_h - 1.0, cur.cursor_y + (a["dy"] / 1000.0) * (self.display_h - 1.0)))
            rc = self.act.move(nx_pt, ny_pt)
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"nudge({nx_pt:.1f},{ny_pt:.1f})")

        if op == "c":
            # Guard A: Pre-click 64x64 pixel-patch guard against popups/ads/layout shifts!
            if ref_frame is not None and live_frame_fn is not None:
                cur = live_frame_fn()
                if cur is not None:
                    frac = patch_changed_fraction(ref_frame, cur, a["x"], a["y"])
                    if frac > pixel_guard_threshold:
                        return ExecOutcome(
                            False,
                            "aborted",
                            f"target pixels changed ({frac*100:.0f}%) before c {a['x']} {a['y']} (unexpected popup/shift)",
                        )
            px, py = map_norm_to_points(a["x"], a["y"], self.display_w, self.display_h, zoom_box)
            # Magnetic AX snapping (<1 ms): rescue small misses onto compact interactive controls,
            # while NEVER snapping onto destructive buttons (Send/Delete/Pay/Submit)!
            snap_note = ""
            if hasattr(self.act, "ax_snap"):
                sx, sy, sinfo = self.act.ax_snap(px, py, 24.0)
                if sinfo and sinfo.get("snapped"):
                    if not is_destructive_ax_label({**sinfo, "found": True}):
                        px, py = round(sx, 1), round(sy, 1)
                        lbl = sinfo.get("title") or sinfo.get("desc") or sinfo.get("role", "")
                        snap_note = f" [snap {sinfo.get('dx',0):+.0f},{sinfo.get('dy',0):+.0f}pt -> {lbl!r}]"
            # Guard B: On-click AX destructive-button gate (e.g., NEVER auto-click Gmail 'Send' or 'Delete'!)
            ax_info = self.act.ax_at_point(px, py)
            risky_kw = is_destructive_ax_label(ax_info)
            if risky_kw:
                label = f"{ax_info.get('role','')} {ax_info.get('title') or ax_info.get('desc') or risky_kw}".strip()
                if not self._ask_confirm(f"SAFETY GATE: Confirm click on destructive control '{label}' at ({px:.0f},{py:.0f})?"):
                    return ExecOutcome(False, "blocked", f"user declined destructive click '{label}' (matched '{risky_kw}')")
            rc = self.act.click(px, py, a["button"], a["clicks"], a.get("mods") or [])
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"click({px:.1f},{py:.1f}){snap_note}")

        if op == "d":
            p1 = map_norm_to_points(a["x1"], a["y1"], self.display_w, self.display_h, zoom_box)
            p2 = map_norm_to_points(a["x2"], a["y2"], self.display_w, self.display_h, zoom_box)
            rc = self.act.drag(p1[0], p1[1], p2[0], p2[1], a.get("mods") or [])
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"drag({p1}->{p2})")

        if op == "s":
            px, py = map_norm_to_points(a["x"], a["y"], self.display_w, self.display_h, zoom_box)
            rc = self.act.scroll(px, py, a["dx"], a["dy"])
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"scroll({a['dx']},{a['dy']})")

        if op == "write":
            # Atomic click (optional) + rich HTML/plain formatted paste via WriterHarness
            if a["x"] is not None and a["y"] is not None:
                if ref_frame is not None and live_frame_fn is not None:
                    cur = live_frame_fn()
                    if cur is not None:
                        frac = patch_changed_fraction(ref_frame, cur, a["x"], a["y"])
                        if frac > pixel_guard_threshold:
                            return ExecOutcome(
                                False,
                                "aborted",
                                f"target pixels changed ({frac*100:.0f}%) before write {a['x']} {a['y']}",
                            )
                px, py = map_norm_to_points(a["x"], a["y"], self.display_w, self.display_h, zoom_box)
                ax_info = self.act.ax_at_point(px, py)
                risky_kw = is_destructive_ax_label(ax_info)
                if risky_kw:
                    label = f"{ax_info.get('role','')} {ax_info.get('title') or ax_info.get('desc') or risky_kw}".strip()
                    if not self._ask_confirm(f"SAFETY GATE: Confirm write click on '{label}' at ({px:.0f},{py:.0f})?"):
                        return ExecOutcome(False, "blocked", f"user declined write click on '{label}'")
                rc_c = self.act.click(px, py, "left", 1, [])
                if rc_c != 0:
                    return ExecOutcome(False, "aborted", f"write click failed ({rc_c})")
                time.sleep(0.06)
            cur_app = self.telemetry.sample().app if sys.platform == "darwin" else ""
            plain, rich_html = self.writer.prepare(a["text"], app=cur_app)
            rc = self.act.paste_rich(plain, rich_html)
            return ExecOutcome(
                rc == 0,
                "ok" if rc == 0 else "aborted",
                f"rich_write({len(plain)} chars, html={len(rich_html)}B)",
                {"plain": plain, "html": rich_html},
            )

        if op in ("t", "k"):
            # Frontmost-app focus guard on macOS if expected_app was pinned
            if expected_app and sys.platform == "darwin" and not isinstance(self.act, MockActuator):
                cur_app = self.telemetry.sample().app
                if cur_app and expected_app.lower() not in cur_app.lower() and cur_app.lower() not in expected_app.lower():
                    return ExecOutcome(
                        False,
                        "aborted",
                        f"focus guard: expected '{expected_app}' but frontmost app is '{cur_app}' before {action.raw}",
                    )
            if op == "t":
                rc = self.act.type_text(a["text"])
                return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"typed {len(a['text'])} chars")
            rc = self.act.key(a["keys"], a.get("mode", "tap"), a.get("hold_ms", 0))
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"key {a['combo']}")

        if op == "o":
            rc = self.act.open_target(a["target"], a.get("kind", "app"))
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"open {a['target']}")

        if op == "clip":
            if a["action"] == "get":
                val = self.act.clip_get()[:500]
                return ExecOutcome(True, "ok", f"clip={val!r}", {"clip": val})
            rc = self.act.clip_set(a["text"])
            return ExecOutcome(rc == 0, "ok" if rc == 0 else "aborted", f"clip_set({len(a['text'])} chars)")

        if op == "sh":
            if not self.allow_shell:
                return ExecOutcome(False, "blocked", "shell execution disabled")
            cmd = a["cmd"]
            risky, reason = classify_shell_risk(cmd)
            if risky and not self._ask_confirm(f"SAFETY GATE: Confirm risky shell command ({reason}): `{cmd}`?"):
                return ExecOutcome(False, "blocked", f"user declined risky shell: {reason}")
            try:
                r = sp.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
                out = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
                if len(out) > 600:
                    out = out[:180] + "\n...[truncated]...\n" + out[-380:]
                return ExecOutcome(True, "ok", f"sh[rc={r.returncode}]: {out}", {"rc": r.returncode, "out": out})
            except sp.TimeoutExpired:
                return ExecOutcome(False, "aborted", "sh timeout (10s)")

        return ExecOutcome(False, "aborted", f"unsupported op {op}")
