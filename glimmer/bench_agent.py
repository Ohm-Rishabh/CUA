"""End-to-end streaming RISC agent dry-run benchmark on realistic desktop tasks.

Verifies:
  1. True line-by-line SSE streaming from Muse Glimmer 1.5 -> glimmer.server -> Mac client
  2. Strict 9-opcode RISC grammar adherence (0 parse errors)
  3. Accurate 0..1000 grounding & coordinate mapping onto macOS logical points (1728x1117)
  4. Multi-step action batching (e.g. open Chrome -> YouTube -> search MKBHD in 1 turn)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from glimmer.client import LocalHTTPBridge, PersistentSSHBridge
from glimmer.isa import Action, format_dry_run, map_norm_to_points
from glimmer.wire import JpegEncoder, pack_ping


def _rgb_to_bgra(im: Image.Image) -> np.ndarray:
    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]
    bgra[:, :, 1] = rgb[:, :, 1]
    bgra[:, :, 2] = rgb[:, :, 0]
    bgra[:, :, 3] = 255
    return bgra


def _make_desktop_idle(w: int, h: int) -> np.ndarray:
    im = Image.new("RGB", (w, h), "#1e293b")
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, w, 26), fill="#0f172a")
    dr.text((14, 7), "Finder   File   Edit   View   Go   Window   Help", fill="#e2e8f0")
    dr.rounded_rectangle((w // 2 - 180, h - 54, w // 2 + 180, h - 8), 14, fill="#334155")
    dr.text((w // 2 - 150, h - 38), "Finder   Chrome   Terminal   Notes   Music", fill="#f8fafc")
    return _rgb_to_bgra(im)


def _make_youtube_results(w: int, h: int) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    im = Image.new("RGB", (w, h), "#181825")
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, w, 26), fill="#11111b")
    dr.text((12, 7), "Chrome   File   Edit   View   History   Bookmarks", fill="#cdd6f4")
    dr.rectangle((0, 26, w, 62), fill="#313244")
    dr.rounded_rectangle((110, 32, 740, 56), 6, fill="#1e1e2e")
    dr.text((122, 38), "https://www.youtube.com/results?search_query=mkbhd", fill="#a6e3a1")
    boxes: dict[str, tuple[int, int, int, int]] = {}
    cards = [
        ("m4_pro", "M4 Pro MacBook Review: Too Fast!", "Marques Brownlee · 2.1M views · 2 days ago"),
        ("vision_pro", "Apple Vision Pro 1 Year Later", "Marques Brownlee · 5.4M views · 1 month ago"),
        ("fast_charge", "The Truth About Fast Charging", "Marques Brownlee · 3.8M views · 2 months ago"),
    ]
    for i, (key, title, sub) in enumerate(cards):
        y0 = 96 + i * 155
        y1 = y0 + 130
        dr.rounded_rectangle((40, y0, 310, y1), 10, fill="#3b82f6" if i == 0 else "#45475a")
        dr.text((335, y0 + 18), title, fill="#ffffff")
        dr.text((335, y0 + 48), sub, fill="#bac2de")
        # Normalized 0..1000 bounding box covering thumbnail + title row
        boxes[key] = (
            int(40 * 1000 / w),
            int(y0 * 1000 / h),
            int(780 * 1000 / w),
            int(y1 * 1000 / h),
        )
    return _rgb_to_bgra(im), boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-instance-id", default="")
    ap.add_argument("--local-port", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    enc = JpegEncoder(quality=82)
    yt_bgra, yt_boxes = _make_youtube_results(args.width, args.height)

    tasks: list[dict[str, Any]] = [
        {
            "name": "task1_open_chrome_youtube_mkbhd",
            "bgra": _make_desktop_idle(args.width, args.height),
            "prompt": "Task: Open Google Chrome, go to YouTube, and search for mkbhd.\nEmit the RISC opcode lines:",
            "check_box": None,
        },
        {
            "name": "task2_click_youtube_video",
            "bgra": yt_bgra,
            "prompt": "Task: Click the video titled 'M4 Pro MacBook Review: Too Fast!' to play it.\nEmit the RISC opcode lines:",
            "check_box": yt_boxes["m4_pro"],
        },
    ]
    f0 = root / "fixtures/00.png"
    if f0.is_file():
        f0_im = Image.open(f0).convert("RGB").resize((args.width, args.height), Image.Resampling.LANCZOS)
        tasks.append(
            {
                "name": "task3_click_export_selected",
                "bgra": _rgb_to_bgra(f0_im),
                "prompt": "Task: Click the 'Export selected' button in the top-right corner.\nEmit the RISC opcode lines:",
                "check_box": (760, 60, 990, 210),  # Top-right Export selected button region in 0..1000
            }
        )

    bridge: Any = LocalHTTPBridge("127.0.0.1", args.local_port) if args.local_port else PersistentSSHBridge(args.gpu_instance_id)
    results = []
    try:
        assert bridge.send(pack_ping(0)).get("ok")
        for tc in tasks:
            ef = enc.encode(
                tc["bgra"],
                infer_after=True,
                prompt=tc["prompt"],
                max_tokens=args.max_tokens,
                reasoning_effort=args.effort,
                skip_unchanged=False,
            )
            assert ef is not None
            t0 = time.perf_counter_ns()
            actions = []
            parse_errors = []
            first_act_wall = 0.0
            done_ev: dict[str, Any] = {}
            for ev in bridge.send_stream(ef.packet):
                wall_ms = (time.perf_counter_ns() - t0) / 1e6
                et = ev.get("type")
                if et == "action":
                    if not first_act_wall:
                        first_act_wall = wall_ms
                    act = Action(ev["op"], ev["raw"], ev.get("args") or {})
                    actions.append(
                        {
                            "raw": ev["raw"],
                            "op": ev["op"],
                            "args": ev["args"],
                            "wall_ms": round(wall_ms, 1),
                            "gpu_elapsed_ms": ev.get("elapsed_ms"),
                            "dry_run": format_dry_run(act, 1728.0, 1117.0),
                        }
                    )
                elif et == "parse_error":
                    parse_errors.append(ev)
                elif et == "done":
                    done_ev = ev
                elif et == "error":
                    raise RuntimeError(f"Stream error on {tc['name']}: {ev}")

            box_hit = None
            if tc["check_box"] is not None:
                bx1, by1, bx2, by2 = tc["check_box"]
                clicks = [a for a in actions if a["op"] == "c"]
                box_hit = any(bx1 <= a["args"]["x"] <= bx2 and by1 <= a["args"]["y"] <= by2 for a in clicks)

            results.append(
                {
                    "task": tc["name"],
                    "upload_kb": round(ef.wire_bytes / 1024, 1),
                    "actions_count": len(actions),
                    "parse_errors": len(parse_errors),
                    "box_hit": box_hit,
                    "wall_first_action_ms": round(first_act_wall, 1),
                    "wall_total_ms": round((time.perf_counter_ns() - t0) / 1e6, 1),
                    "gpu_first_token_ms": done_ev.get("first_token_ms"),
                    "gpu_first_content_ms": done_ev.get("first_content_ms"),
                    "gpu_first_action_ms": done_ev.get("first_action_ms"),
                    "gpu_total_ms": done_ev.get("total_ms"),
                    "reasoning_chars": done_ev.get("reasoning_chars"),
                    "actions": actions,
                    "errors": parse_errors,
                }
            )
        print(json.dumps({"size": f"{args.width}x{args.height}", "effort": args.effort, "tasks": results}, indent=2), flush=True)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
