"""Sub-millisecond macOS OS telemetry probe (30-token situational header for Muse Glimmer 1.5).

Uses direct ctypes calls to CoreGraphics + Objective-C runtime (libobjc + AppKit) on macOS:
  - Frontmost app name & bundle ID & PID (NSWorkspace.sharedWorkspace.frontmostApplication)
  - Logical display size (CGDisplayPixelsWide/High)
  - Current cursor logical coordinates (CGEventCreate -> CGEventGetLocation)

Zero subprocesses on the hot path (<0.3 ms on Apple Silicon). Clean Linux fallback for tests.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import sys
import time
from typing import Any


def compute_aspect_exact_size(target_h: int, disp_w: float, disp_h: float) -> tuple[int, int]:
    """Compute even (width, height) matching exact display aspect ratio to prevent SCK letterboxing."""
    h = max(64, int(target_h) & ~1)
    ratio = (disp_w / disp_h) if (disp_w > 0 and disp_h > 0) else (1728.0 / 1117.0)
    w = max(64, int(round(h * ratio / 2.0)) * 2)
    return w, h


@dataclass(frozen=True)
class OSTelemetry:
    app: str
    bundle_id: str
    pid: int
    cursor_x: float
    cursor_y: float
    display_w: float
    display_h: float
    probe_ms: float

    @property
    def cursor_norm(self) -> tuple[int, int]:
        nx = int(round(self.cursor_x * 1000.0 / max(1.0, self.display_w - 1.0)))
        ny = int(round(self.cursor_y * 1000.0 / max(1.0, self.display_h - 1.0)))
        return max(0, min(1000, nx)), max(0, min(1000, ny))

    def to_header(self) -> str:
        """Compact ~25-token situational header using the SAME 0..1000 normalized grid as opcodes."""
        bid = f" bundle={self.bundle_id}" if self.bundle_id else ""
        nx, ny = self.cursor_norm
        return (
            f'[OS app="{self.app}"{bid} pid={self.pid} '
            f'cursor=({nx},{ny}) grid=0..1000]'
        )

    def to_dict(self) -> dict[str, Any]:
        nx, ny = self.cursor_norm
        return {
            "app": self.app,
            "bundle_id": self.bundle_id,
            "pid": self.pid,
            "cursor_pt": [round(self.cursor_x, 1), round(self.cursor_y, 1)],
            "cursor_norm": [nx, ny],
            "display": [round(self.display_w, 1), round(self.display_h, 1)],
            "probe_ms": round(self.probe_ms, 3),
        }


class _CGPoint(C.Structure):
    _fields_ = [("x", C.c_double), ("y", C.c_double)]


class MacTelemetryProbe:
    """Reusable, zero-subprocess macOS telemetry probe."""

    def __init__(self) -> None:
        self._darwin = sys.platform == "darwin"
        self._cg = None
        self._objc = None
        self._appkit = None
        self._sels: dict[str, C.c_void_p] = {}
        self._ws_cls = None
        if self._darwin:
            self._init_darwin()

    def _init_darwin(self) -> None:
        try:
            cg = C.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGMainDisplayID.restype = C.c_uint32
            cg.CGDisplayPixelsWide.argtypes = [C.c_uint32]
            cg.CGDisplayPixelsWide.restype = C.c_size_t
            cg.CGDisplayPixelsHigh.argtypes = [C.c_uint32]
            cg.CGDisplayPixelsHigh.restype = C.c_size_t
            cg.CGEventCreate.argtypes = [C.c_void_p]
            cg.CGEventCreate.restype = C.c_void_p
            cg.CGEventGetLocation.argtypes = [C.c_void_p]
            cg.CGEventGetLocation.restype = _CGPoint
            cg.CFRelease.argtypes = [C.c_void_p]
            cg.CFRelease.restype = None
            self._cg = cg

            self._appkit = C.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
            objc = C.CDLL("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.argtypes = [C.c_char_p]
            objc.objc_getClass.restype = C.c_void_p
            objc.sel_registerName.argtypes = [C.c_char_p]
            objc.sel_registerName.restype = C.c_void_p

            self._msg_ptr = C.CFUNCTYPE(C.c_void_p, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._msg_int = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._msg_cstr = C.CFUNCTYPE(C.c_char_p, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
            self._objc = objc
            self._ws_cls = objc.objc_getClass(b"NSWorkspace")
            for name in (
                b"sharedWorkspace",
                b"frontmostApplication",
                b"localizedName",
                b"bundleIdentifier",
                b"processIdentifier",
                b"UTF8String",
            ):
                self._sels[name.decode()] = objc.sel_registerName(name)
        except Exception:
            self._cg = None
            self._objc = None

    def _nsstr_to_str(self, ns_ptr: int | None) -> str:
        if not ns_ptr or not self._objc:
            return ""
        raw = self._msg_cstr(ns_ptr, self._sels["UTF8String"])
        return raw.decode("utf-8", errors="replace") if raw else ""

    def sample(self) -> OSTelemetry:
        t0 = time.perf_counter_ns()
        if not self._darwin or self._cg is None:
            return OSTelemetry(
                app="LinuxTest",
                bundle_id="",
                pid=0,
                cursor_x=0.0,
                cursor_y=0.0,
                display_w=1728.0,
                display_h=1117.0,
                probe_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        did = self._cg.CGMainDisplayID()
        dw = float(self._cg.CGDisplayPixelsWide(did)) or 1728.0
        dh = float(self._cg.CGDisplayPixelsHigh(did)) or 1117.0
        cx, cy = 0.0, 0.0
        ev = self._cg.CGEventCreate(None)
        if ev:
            pt = self._cg.CGEventGetLocation(ev)
            cx, cy = float(pt.x), float(pt.y)
            self._cg.CFRelease(ev)

        app_name, bundle_id, pid = "Unknown", "", 0
        if self._objc and self._ws_cls:
            ws = self._msg_ptr(self._ws_cls, self._sels["sharedWorkspace"])
            if ws:
                front = self._msg_ptr(ws, self._sels["frontmostApplication"])
                if front:
                    app_name = self._nsstr_to_str(self._msg_ptr(front, self._sels["localizedName"])) or "Unknown"
                    bundle_id = self._nsstr_to_str(self._msg_ptr(front, self._sels["bundleIdentifier"]))
                    pid = int(self._msg_int(front, self._sels["processIdentifier"]))

        return OSTelemetry(
            app=app_name,
            bundle_id=bundle_id,
            pid=pid,
            cursor_x=cx,
            cursor_y=cy,
            display_w=dw,
            display_h=dh,
            probe_ms=(time.perf_counter_ns() - t0) / 1e6,
        )
