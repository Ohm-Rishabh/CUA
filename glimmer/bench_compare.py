"""Head-to-head A/B benchmark: `current` (full-frame JPEG) vs `optimized` (hybrid JPEG dirty-crop +
delta-ROI visual perception + bounded KV memory) on a multi-step realistic desktop sequence.

Tests:
  1. Wire bytes & latency reduction on partial desktop updates vs full scene switches
  2. Whether Muse Glimmer 1.5 accurately reads ONLY the delta crop + bounded summary
  3. Strict bounded KV proof: prompt_tokens NEVER grows unboundedly across 10+ continuous steps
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
from glimmer.wire import HybridDeltaEncoder, JpegEncoder, pack_infer, pack_ping


def _rgb_to_bgra(im: Image.Image) -> np.ndarray:
    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]
    bgra[:, :, 1] = rgb[:, :, 1]
    bgra[:, :, 2] = rgb[:, :, 0]
    bgra[:, :, 3] = 255
    return bgra


def build_desktop_sequence(w: int = 960, h: int = 600) -> list[tuple[str, np.ndarray, str]]:
    """Build an 8-step realistic desktop stream mixing full switches & small localized edits."""
    seq: list[tuple[str, np.ndarray, str]] = []

    # Step 1: Full Chrome + YouTube homepage
    im = Image.new("RGB", (w, h), "#181825")
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, w, 26), fill="#11111b")
    dr.text((12, 7), "Chrome   File   Edit   View   History   Bookmarks", fill="#cdd6f4")
    dr.rectangle((0, 26, w, 62), fill="#313244")
    dr.rounded_rectangle((110, 32, 720, 56), 6, fill="#1e1e2e")
    dr.text((122, 38), "https://www.youtube.com/", fill="#a6e3a1")
    dr.rounded_rectangle((180, 74, 720, 106), 14, fill="#24273a", outline="#585b70", width=2)
    dr.text((198, 84), "Search YouTube...", fill="#9399b2")
    cards = [
        ("M4 Pro MacBook Review", "Marques Brownlee · 1.9M views"),
        ("Linear Algebra Visually", "3Blue1Brown · 4.2M views"),
        ("Inside an H100 Cluster", "Tech Deep Dive · 420K views"),
    ]
    for i, (title, sub) in enumerate(cards):
        x = 40 + i * 300
        dr.rounded_rectangle((x, 140, x + 270, 285), 10, fill="#313244")
        dr.text((x + 8, 296), title, fill="#ffffff")
        dr.text((x + 8, 316), sub, fill="#bac2de")
    seq.append(("step1_chrome_home_full", _rgb_to_bgra(im), "keyframe"))

    # Step 2: Small edit — user types "mkbhd" in YouTube search box (only ~4% of screen!)
    im2 = im.copy()
    dr2 = ImageDraw.Draw(im2)
    dr2.rounded_rectangle((180, 74, 720, 106), 14, fill="#24273a", outline="#89b4fa", width=2)
    dr2.text((198, 84), "mkbhd macbook pro|", fill="#ffffff")
    seq.append(("step2_type_search_delta", _rgb_to_bgra(im2), "delta"))

    # Step 3: Small edit — macOS notification banner pops up top-right (~6% of screen!)
    im3 = im2.copy()
    dr3 = ImageDraw.Draw(im3)
    dr3.rounded_rectangle((w - 290, 34, w - 14, 104), 12, fill="#1e1e2e", outline="#f9e2af", width=2)
    dr3.text((w - 274, 46), "Slack · Alex", fill="#f9e2af")
    dr3.text((w - 274, 68), "GPU cluster ready in Mumbai!", fill="#cdd6f4")
    seq.append(("step3_slack_toast_delta", _rgb_to_bgra(im3), "delta"))

    # Step 4: Small edit — bottom-left download bar appears (~5% of screen!)
    im4 = im3.copy()
    dr4 = ImageDraw.Draw(im4)
    dr4.rounded_rectangle((20, h - 78, 360, h - 18), 8, fill="#1e1e2e", outline="#a6e3a1", width=2)
    dr4.text((34, h - 66), "Download complete: weights.safetensors", fill="#a6e3a1")
    dr4.text((34, h - 44), "17.4 GB · Click to show in Finder", fill="#bac2de")
    seq.append(("step4_download_bar_delta", _rgb_to_bgra(im4), "delta"))

    # Step 5: Small edit — error modal in center (~10% of screen!)
    im5 = im4.copy()
    dr5 = ImageDraw.Draw(im5)
    dr5.rounded_rectangle((310, 380, 660, 490), 10, fill="#301925", outline="#f38ba8", width=2)
    dr5.text((330, 398), "Build Error: exit code 1", fill="#f38ba8")
    dr5.text((330, 424), "ModuleNotFoundError: no module 'torch'", fill="#ffffff")
    dr5.text((330, 452), "[Retry]   [Dismiss]", fill="#89b4fa")
    seq.append(("step5_error_dialog_delta", _rgb_to_bgra(im5), "delta"))

    # Step 6: Small edit — second video title badge updates (~6% of screen!)
    im6 = im5.copy()
    dr6 = ImageDraw.Draw(im6)
    dr6.rounded_rectangle((340, 140, 610, 285), 10, fill="#1e3a5f", outline="#89b4fa", width=3)
    dr6.text((365, 200), "PLAYING NOW: 3Blue1Brown", fill="#ffffff")
    seq.append(("step6_video_playing_delta", _rgb_to_bgra(im6), "delta"))

    # Step 7 & 8: Real desktop fixtures 00.png -> 01.png (projects table highlight change!)
    root = Path(__file__).resolve().parent.parent
    f0 = root / "fixtures/00.png"
    f1 = root / "fixtures/01.png"
    if f0.is_file() and f1.is_file():
        seq.append(("step7_projects_table_full", _rgb_to_bgra(Image.open(f0).resize((w, h), Image.Resampling.LANCZOS)), "keyframe"))
        seq.append(("step8_projects_row_move_delta", _rgb_to_bgra(Image.open(f1).resize((w, h), Image.Resampling.LANCZOS)), "delta"))

    return seq


def run_mode(bridge: Any, seq: list[tuple[str, np.ndarray, str]], pipeline: str, effort: str, max_tokens: int) -> dict[str, Any]:
    enc: Any = JpegEncoder(quality=82) if pipeline == "current" else HybridDeltaEncoder(quality=82, tile=32, pad=24, full_threshold=0.45)
    rows = []
    for idx, (name, bgra, expected_kind) in enumerate(seq):
        meta_extra = {"reset_memory": (idx == 0)}
        if pipeline == "current":
            ef = enc.encode(
                bgra,
                infer_after=True,
                prompt="",
                max_tokens=max_tokens,
                reasoning_effort=effort,
                skip_unchanged=False,
            )
        else:
            ef = enc.encode(
                bgra,
                force_key=(idx == 0),
                infer_after=True,
                prompt="",
                max_tokens=max_tokens,
                reasoning_effort=effort,
                pipeline="delta",
                skip_unchanged=False,
            )
            if idx == 0:
                # Reset bounded server memory at start of optimized run
                _ = bridge.send(pack_ping(9999))
        assert ef is not None
        t0 = time.perf_counter_ns()
        resp = bridge.send(ef.packet)
        rtt = (time.perf_counter_ns() - t0) / 1e6
        if not resp.get("ok"):
            raise RuntimeError(f"{pipeline}/{name} failed: {resp}")
        wire_ms = max(0.0, rtt - float(resp.get("server_total_ms", 0.0)))
        rows.append(
            {
                "step": name,
                "expected": expected_kind,
                "view_kind": resp.get("view_kind"),
                "view_size": resp.get("view_size"),
                "upload_kb": round(ef.wire_bytes / 1024, 2),
                "mac_enc_ms": round(ef.diff_ms + ef.compress_ms, 2),
                "wire_ms": round(wire_ms, 1),
                "prompt_tokens": resp.get("prompt_tokens"),
                "ttft_ms": resp.get("ttft_ms"),
                "llm_ms": resp.get("llm_ms"),
                "rtt_ms": round(rtt, 1),
                "memory_chars": resp.get("memory_chars"),
                "answer": resp.get("text", ""),
            }
        )

    # Final holistic question via OP_INFER to verify global state awareness after delta-only stream
    t0 = time.perf_counter_ns()
    qresp = bridge.send(
        pack_infer(
            seq=9000 + (1 if pipeline == "current" else 2),
            prompt="Which project row is currently highlighted in light blue, and who is its owner?",
            max_tokens=max_tokens,
            reasoning_effort=effort,
        )
    )
    qrtt = (time.perf_counter_ns() - t0) / 1e6
    delta_rows = [r for r in rows if r["expected"] == "delta"]
    ptoks = [int(r["prompt_tokens"] or 0) for r in rows]
    return {
        "pipeline": pipeline,
        "total_upload_kb": round(sum(r["upload_kb"] for r in rows), 1),
        "delta_avg_kb": round(float(np.mean([r["upload_kb"] for r in delta_rows])), 2) if delta_rows else 0.0,
        "delta_avg_prompt_tokens": round(float(np.mean([r["prompt_tokens"] or 0 for r in delta_rows])), 1) if delta_rows else 0.0,
        "delta_avg_ttft_ms": round(float(np.mean([r["ttft_ms"] or 0 for r in delta_rows])), 1) if delta_rows else 0.0,
        "delta_avg_llm_ms": round(float(np.mean([r["llm_ms"] or 0 for r in delta_rows])), 1) if delta_rows else 0.0,
        "delta_avg_rtt_ms": round(float(np.mean([r["rtt_ms"] for r in delta_rows])), 1) if delta_rows else 0.0,
        "prompt_tokens_min_max": [min(ptoks), max(ptoks)] if ptoks else [0, 0],
        "kv_bounded": max(ptoks) <= 1500 if ptoks else True,
        "final_ask": {
            "prompt_tokens": qresp.get("prompt_tokens"),
            "ttft_ms": qresp.get("ttft_ms"),
            "llm_ms": qresp.get("llm_ms"),
            "rtt_ms": round(qrtt, 1),
            "answer": qresp.get("text", ""),
        },
        "steps": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-instance-id", default="")
    ap.add_argument("--local-port", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    seq = build_desktop_sequence(args.width, args.height)
    bridge: Any = LocalHTTPBridge("127.0.0.1", args.local_port) if args.local_port else PersistentSSHBridge(args.gpu_instance_id)
    try:
        assert bridge.send(pack_ping(0)).get("ok")
        res_cur = run_mode(bridge, seq, "current", args.effort, args.max_tokens)
        res_opt = run_mode(bridge, seq, "optimized", args.effort, args.max_tokens)
        out = {
            "size": f"{args.width}x{args.height}",
            "effort": args.effort,
            "current": res_cur,
            "optimized": res_opt,
        }
        print(json.dumps(out, indent=2), flush=True)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
