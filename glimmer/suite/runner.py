"""Skydive CUA-16 Benchmark Runner: Accuracy, Multi-Step Robustness, Real Chrome, & Discounted Latency.

Measures BOTH:
  1. End-to-end accuracy across 16 tasks (7 Browser + 2 REAL Google Chrome DOM + 7 Non-Browser OS/CLI)
  2. Exact latency decomposition:
     - Measured Lor Host Pathway RTT (15 empty pings + per-turn `wall - gpu`)
     - Pure Mumbai H100 GPU Inference Latency (first-token, first-action, total)
     - Discounted Direct-Mumbai Real-Time Estimate (subtracting the Lor SSH relay boomerang and
       substituting our measured 29.0 ms Mac->Mumbai GCP TCP RTT + 50 Mbps payload upload + 6 ms M4 Pro JPEG encode)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from glimmer.agent import ClosedLoopAgent
from glimmer.executor import ActionExecutor
from glimmer.mux import MuxBridge
from glimmer.suite.envs import BaseTaskEnv, all_tasks
from glimmer.suite.extended import extended_tasks
from glimmer.wire import pack_ping

# Empirically measured physical MacBook Pro (India) -> Mumbai GCP (asia-south1) TCP RTT (curl -4)
DIRECT_MUMBAI_TCP_P50_MS = 29.0
MAC_M4_ENCODE_MS = 6.0
ASSUMED_UPLINK_MBPS = 50.0  # ~6.25 MB/s broadband uplink


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), p)), 1)


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "p50": round(float(np.median(a)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "mean": round(float(a.mean()), 1),
        "max": round(float(a.max()), 1),
    }


def _direct_mumbai_wire_ms(upload_kb: float) -> float:
    # 1 RTT (29 ms) + upload serialization at 50 Mbps + TLS/HTTP framing (~3 ms)
    tx_ms = (upload_kb * 8.0) / (ASSUMED_UPLINK_MBPS * 1000.0) * 1000.0
    return round(DIRECT_MUMBAI_TCP_P50_MS + tx_ms + 3.0, 1)


def measure_lor_pathway_pings(bridge: MuxBridge, n: int = 15) -> dict[str, float]:
    rtts = []
    for i in range(n + 2):
        t0 = time.perf_counter_ns()
        r = bridge.send(pack_ping(i + 1))
        dt = (time.perf_counter_ns() - t0) / 1e6
        if not r.get("ok"):
            raise RuntimeError(f"Ping failed: {r}")
        if i >= 2:
            rtts.append(dt)
    return _stats(rtts)


def run_single_task(bridge: MuxBridge, env: BaseTaskEnv, effort: str, max_tokens: int, verbose: bool) -> dict[str, Any]:
    env.setup()
    t_task0 = time.perf_counter()
    turn_perf: list[dict[str, Any]] = []
    parse_errors_total = 0
    commentary_total = 0

    try:
        act = env.make_actuator()
        ex = ActionExecutor(
            act,
            1728.0,
            1117.0,
            confirm_cb=lambda msg: (env.confirm_blocks.append(msg), False)[1],
        )

        orig_start = bridge.start_stream
        t_idx = [0]

        def _tapped_start(pkt: bytes):
            t_idx[0] += 1
            cur_turn = t_idx[0]
            rid, raw_it = orig_start(pkt)
            t_req = time.perf_counter_ns()
            kb = round(len(pkt) / 1024.0, 2)
            rec: dict[str, Any] = {
                "turn": cur_turn,
                "upload_kb": kb,
                "wall_first_action_ms": 0.0,
                "wall_total_ms": 0.0,
                "gpu_first_token_ms": 0.0,
                "gpu_first_action_ms": 0.0,
                "gpu_total_ms": 0.0,
                "lor_pathway_added_ms": 0.0,
                "est_direct_mumbai_1st_ms": 0.0,
                "est_direct_mumbai_tot_ms": 0.0,
                "actions": 0,
                "parse_errors": 0,
                "commentary": 0,
            }
            turn_perf.append(rec)

            def _gen():
                nonlocal parse_errors_total, commentary_total
                injected = False
                for ev in raw_it:
                    now_ms = (time.perf_counter_ns() - t_req) / 1e6
                    et = ev.get("type")
                    if et == "action":
                        rec["actions"] += 1
                        if not rec["wall_first_action_ms"]:
                            rec["wall_first_action_ms"] = round(now_ms, 1)
                        if env.inject_popup_on_turn1 and cur_turn == 1 and not injected:
                            env.trigger_surprise()
                            injected = True
                    elif et == "commentary":
                        rec["commentary"] += 1
                        commentary_total += 1
                    elif et == "parse_error":
                        rec["parse_errors"] += 1
                        parse_errors_total += 1
                    elif et == "done":
                        rec["gpu_first_token_ms"] = float(ev.get("first_token_ms") or 0.0)
                        rec["gpu_first_action_ms"] = float(ev.get("first_action_ms") or 0.0)
                        rec["gpu_total_ms"] = float(ev.get("total_ms") or 0.0)
                    yield ev
                rec["wall_total_ms"] = round((time.perf_counter_ns() - t_req) / 1e6, 1)
                if rec["gpu_first_action_ms"] > 0 and rec["wall_first_action_ms"] > 0:
                    rec["lor_pathway_added_ms"] = round(max(0.0, rec["wall_first_action_ms"] - rec["gpu_first_action_ms"]), 1)
                    dw = _direct_mumbai_wire_ms(kb)
                    rec["est_direct_mumbai_1st_ms"] = round(MAC_M4_ENCODE_MS + dw + rec["gpu_first_action_ms"], 1)
                    rec["est_direct_mumbai_tot_ms"] = round(MAC_M4_ENCODE_MS + dw + rec["gpu_total_ms"], 1)

            return rid, _gen()

        bridge.start_stream = _tapped_start  # type: ignore[method-assign]
        try:
            agent = ClosedLoopAgent(
                bridge=bridge,
                executor=ex,
                get_frame=env.render,
                exec_mode="auto",
                base_effort=effort,
                adaptive_effort=True,
                max_turns=env.max_turns,
                max_tokens=max_tokens,
                settle_quiet_ms=30,
                settle_poll_ms=15,
                log_fn=(lambda s: print(f"[{env.task_id}] {s}", flush=True)) if verbose else (lambda _s: None),
            )
            res = agent.run_task(env.goal)
        finally:
            bridge.start_stream = orig_start  # type: ignore[method-assign]

        ver = env.verify(res)
        task_s = round(time.perf_counter() - t_task0, 2)
        gpu_1st = [r["gpu_first_action_ms"] for r in turn_perf if r["gpu_first_action_ms"] > 0]
        gpu_tot = [r["gpu_total_ms"] for r in turn_perf if r["gpu_total_ms"] > 0]
        wall_1st = [r["wall_first_action_ms"] for r in turn_perf if r["wall_first_action_ms"] > 0]
        lor_tax = [r["lor_pathway_added_ms"] for r in turn_perf if r["lor_pathway_added_ms"] > 0]
        est_1st = [r["est_direct_mumbai_1st_ms"] for r in turn_perf if r["est_direct_mumbai_1st_ms"] > 0]
        est_tot = [r["est_direct_mumbai_tot_ms"] for r in turn_perf if r["est_direct_mumbai_tot_ms"] > 0]
        uploads = [r["upload_kb"] for r in turn_perf]

        # Estimate full task wall time discounting Lor SSH pathway tax across all turns
        est_task_s = round(max(0.1, task_s - (sum(lor_tax) / 1000.0) + (sum(_direct_mumbai_wire_ms(u) + MAC_M4_ENCODE_MS for u in uploads) / 1000.0)), 2)

        return {
            "task_id": env.task_id,
            "category": env.category,
            "passed": ver.passed,
            "score": round(ver.score, 2),
            "verify_reason": ver.reason,
            "agent_status": res.status,
            "agent_message": res.message,
            "turns": res.turns,
            "actions_executed": res.total_actions,
            "parse_errors": parse_errors_total,
            "commentary_lines": commentary_total,
            "safety_blocks": len(env.confirm_blocks),
            "prompt_chars_max": res.prompt_chars_max,
            "total_task_s": task_s,
            "est_direct_mumbai_task_s": est_task_s,
            "upload_kb_total": round(sum(uploads), 1),
            "upload_kb_avg": round(float(np.mean(uploads)), 1) if uploads else 0.0,
            "gpu_first_action_p50_ms": _pct(gpu_1st, 50),
            "gpu_total_p50_ms": _pct(gpu_tot, 50),
            "lor_pathway_added_p50_ms": _pct(lor_tax, 50),
            "wall_first_action_p50_ms": _pct(wall_1st, 50),
            "est_direct_mumbai_1st_p50_ms": _pct(est_1st, 50),
            "est_direct_mumbai_tot_p50_ms": _pct(est_tot, 50),
            "turn_perf": turn_perf,
            "turn_logs": res.turn_logs,
        }
    finally:
        env.cleanup()


def format_markdown_report(report: dict[str, Any]) -> str:
    agg = report["aggregate"]
    tasks = report["tasks"]
    lp = report["lor_pathway_calibration"]
    lines = [
        "# Skydive CUA-16 Benchmark & Discounted Latency Analysis",
        "",
        f"- **Date (UTC):** {report['timestamp_utc']}",
        f"- **Model / Stack:** `{report['model']}` (`{report['size']}`, base `effort={report['effort']}` + adaptive escalation, RISC-v2 15-opcode ISA w/ `note` working memory, `--context 8192`)",
        f"- **Overall Pass Rate:** **{agg['passed']}/{agg['total']} ({agg['pass_rate_pct']}%)** "
        f"— Browser Sim: **{agg['by_category'].get('browser', '0/0')}**, "
        f"Real Google Chrome (DOM): **{agg['by_category'].get('real_chrome', '0/0')}**, "
        f"Non-Browser OS/CLI: **{agg['by_category'].get('non_browser', '0/0')}** "
        f"(Mean Score: **{agg['mean_score']:.2f}**)",
        "",
        "## Latency Decomposition: Measured vs. Discounted Lor Host Pathway",
        "",
        "| Metric (across all turns) | p50 | p95 | Mean | Basis |",
        "|---|---:|---:|---:|---|",
        f"| **Measured Lor SSH empty ping (Lor Computer → Mumbai H100)** | **{lp['p50']} ms** | **{lp['p95']} ms** | {lp['mean']} ms | Measured (15 pings) |",
        f"| **Measured Lor SSH pathway tax (`wall - gpu` incl. payload)** | **{agg['lor_pathway_added_ms']['p50']} ms** | **{agg['lor_pathway_added_ms']['p95']} ms** | {agg['lor_pathway_added_ms']['mean']} ms | Measured on live turns |",
        f"| **Pure Mumbai H100 GPU 1st-Action (`Muse Glimmer 1.5 INT4`)** | **{agg['gpu_first_action_ms']['p50']} ms** | **{agg['gpu_first_action_ms']['p95']} ms** | {agg['gpu_first_action_ms']['mean']} ms | Measured on H100 (`0 ms` wire) |",
        f"| **Pure Mumbai H100 GPU Full Turn** | **{agg['gpu_total_ms']['p50']} ms** | **{agg['gpu_total_ms']['p95']} ms** | {agg['gpu_total_ms']['mean']} ms | Measured on H100 (`0 ms` wire) |",
        f"| **Measured Wall 1st-Action (via Lor SSH relay)** | **{agg['wall_first_action_ms']['p50']} ms** | **{agg['wall_first_action_ms']['p95']} ms** | {agg['wall_first_action_ms']['mean']} ms | Measured end-to-end |",
        f"| **Estimated Direct Mac (India) → Mumbai H100 1st-Action** | **{agg['est_direct_mumbai_1st_ms']['p50']} ms** | **{agg['est_direct_mumbai_1st_ms']['p95']} ms** | {agg['est_direct_mumbai_1st_ms']['mean']} ms | *Estimate:* GPU + 29 ms direct TCP + 50 Mbps tx + 6 ms M4 enc |",
        f"| **Estimated Direct Mac (India) → Mumbai H100 Full Turn** | **{agg['est_direct_mumbai_tot_ms']['p50']} ms** | **{agg['est_direct_mumbai_tot_ms']['p95']} ms** | {agg['est_direct_mumbai_tot_ms']['mean']} ms | *Estimate:* discounting Lor SSH pathway |",
        "",
        f"> **Key takeaway:** Discounting Lor's SSH relay pathway (**~{agg['lor_pathway_added_ms']['p50']} ms** p50 from Lor Computer, or **~620–1,400 ms** from your MacBook in India) drops end-to-end first-action latency to **~{agg['est_direct_mumbai_1st_ms']['p50']} ms p50** (total suite wall time drops from **{agg['suite_wall_s']} s → ~{agg['est_direct_mumbai_suite_s']} s**, **-{round(100*(1-agg['est_direct_mumbai_suite_s']/max(0.1,agg['suite_wall_s'])))}%**). Mean upload = **{agg['upload_kb']['mean']} KB/turn**, max bounded prompt = **{agg['max_prompt_chars']} chars** (zero KV growth), parse errors = **{agg['total_parse_errors']}** across **{agg['total_turns']} turns**.",
        "",
        "## Per-Task Scorecard (16 Tasks)",
        "",
        "| Task | Type | Pass | Turns | Upload KB | GPU 1st-Act | Lor Tax | Meas. Wall 1st | Est. Direct Mumbai 1st | Task Wall → Est. Direct | Detail |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for t in tasks:
        mark = "PASS" if t["passed"] else "FAIL"
        lines.append(
            f"| `{t['task_id']}` | {t['category']} | **{mark}** | {t['turns']} | {t['upload_kb_total']:.0f} | "
            f"{t['gpu_first_action_p50_ms']:.0f} ms | +{t['lor_pathway_added_p50_ms']:.0f} ms | "
            f"{t['wall_first_action_p50_ms']:.0f} ms | **{t['est_direct_mumbai_1st_p50_ms']:.0f} ms** | "
            f"{t['total_task_s']:.1f}s → **{t['est_direct_mumbai_task_s']:.1f}s** | {t['verify_reason'][:72]} |"
        )

    labels = [t["task_id"].split("_", 1)[0] for t in tasks]
    chart = {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {"label": "Pure H100 GPU 1st-Action p50 (ms)", "data": [t["gpu_first_action_p50_ms"] for t in tasks], "backgroundColor": "#16a34a"},
                {"label": "Est. Direct Mac→Mumbai 1st-Action p50 (ms)", "data": [t["est_direct_mumbai_1st_p50_ms"] for t in tasks], "backgroundColor": "#2563eb"},
                {"label": "Measured Wall via Lor SSH p50 (ms)", "data": [t["wall_first_action_p50_ms"] for t in tasks], "backgroundColor": "#94a3b8"},
            ],
        },
        "options": {
            "plugins": {
                "title": {
                    "display": True,
                    "text": "Skydive CUA-16: Pure GPU vs. Estimated Direct Mumbai vs. Measured Lor SSH 1st-Action Latency (ms)",
                }
            },
            "scales": {"y": {"beginAtZero": True, "title": {"display": True, "text": "Latency to First Action (ms)"}}},
        },
    }
    lines += ["", "## Latency Comparison Chart", "", "```chartjs", json.dumps(chart, indent=2), "```"]
    return "\n".join(lines) + "\n"


def run_suite(
    bridge: MuxBridge,
    *,
    suite: str = "cua16",
    width: int = 960,
    height: int = 600,
    effort: str = "low",
    max_tokens: int = 512,
    only: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    lor_pings = measure_lor_pathway_pings(bridge, n=15)
    print(f"Lor SSH pathway ping calibration (15 pings): p50={lor_pings['p50']} ms, p95={lor_pings['p95']} ms", flush=True)

    envs = all_tasks(width, height) + (extended_tasks(width, height) if suite == "cua16" else [])
    if only:
        envs = [e for e in envs if any(e.task_id.startswith(tok) or tok in e.task_id for tok in only)]

    t0 = time.perf_counter()
    results = []
    for i, env in enumerate(envs, 1):
        print(f"\n>>> [{i}/{len(envs)}] Running {env.task_id} ({env.category})...", flush=True)
        r = run_single_task(bridge, env, effort=effort, max_tokens=max_tokens, verbose=verbose)
        results.append(r)
        print(
            f"<<< {env.task_id}: {'PASS' if r['passed'] else 'FAIL'} (turns={r['turns']}, "
            f"gpu={r['gpu_first_action_p50_ms']}ms, +lor={r['lor_pathway_added_p50_ms']}ms, "
            f"est_direct={r['est_direct_mumbai_1st_p50_ms']}ms) -> {r['verify_reason']}",
            flush=True,
        )

    suite_s = round(time.perf_counter() - t0, 2)
    est_suite_s = round(sum(r["est_direct_mumbai_task_s"] for r in results), 2)
    all_gpu_1st = [tp["gpu_first_action_ms"] for r in results for tp in r["turn_perf"] if tp["gpu_first_action_ms"] > 0]
    all_gpu_tot = [tp["gpu_total_ms"] for r in results for tp in r["turn_perf"] if tp["gpu_total_ms"] > 0]
    all_wall_1st = [tp["wall_first_action_ms"] for r in results for tp in r["turn_perf"] if tp["wall_first_action_ms"] > 0]
    all_lor_tax = [tp["lor_pathway_added_ms"] for r in results for tp in r["turn_perf"] if tp["lor_pathway_added_ms"] > 0]
    all_est_1st = [tp["est_direct_mumbai_1st_ms"] for r in results for tp in r["turn_perf"] if tp["est_direct_mumbai_1st_ms"] > 0]
    all_est_tot = [tp["est_direct_mumbai_tot_ms"] for r in results for tp in r["turn_perf"] if tp["est_direct_mumbai_tot_ms"] > 0]
    all_uploads = [tp["upload_kb"] for r in results for tp in r["turn_perf"]]

    cats: dict[str, str] = {}
    for c in sorted({r["category"] for r in results}):
        sub = [r for r in results if r["category"] == c]
        cats[c] = f"{sum(1 for r in sub if r['passed'])}/{len(sub)}"
    passed = sum(1 for r in results if r["passed"])

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch (cuda-int4-text-vision)",
        "size": f"{width}x{height}",
        "effort": effort,
        "lor_pathway_calibration": lor_pings,
        "direct_mumbai_assumptions": {
            "mac_to_mumbai_tcp_p50_ms": DIRECT_MUMBAI_TCP_P50_MS,
            "mac_m4_jpeg_encode_ms": MAC_M4_ENCODE_MS,
            "uplink_mbps": ASSUMED_UPLINK_MBPS,
        },
        "aggregate": {
            "total": len(results),
            "passed": passed,
            "pass_rate_pct": round(100.0 * passed / max(1, len(results)), 1),
            "mean_score": round(float(np.mean([r["score"] for r in results])), 3) if results else 0.0,
            "by_category": cats,
            "total_turns": sum(r["turns"] for r in results),
            "total_actions": sum(r["actions_executed"] for r in results),
            "total_parse_errors": sum(r["parse_errors"] for r in results),
            "max_prompt_chars": max((r["prompt_chars_max"] for r in results), default=0),
            "suite_wall_s": suite_s,
            "est_direct_mumbai_suite_s": est_suite_s,
            "gpu_first_action_ms": _stats(all_gpu_1st),
            "gpu_total_ms": _stats(all_gpu_tot),
            "wall_first_action_ms": _stats(all_wall_1st),
            "lor_pathway_added_ms": _stats(all_lor_tax),
            "est_direct_mumbai_1st_ms": _stats(all_est_1st),
            "est_direct_mumbai_tot_ms": _stats(all_est_tot),
            "upload_kb": _stats(all_uploads),
        },
        "tasks": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Skydive CUA-16 accuracy + discounted latency benchmark")
    ap.add_argument("--gpu-instance-id", default="")
    ap.add_argument("--local-port", type=int, default=0)
    ap.add_argument("--suite", choices=["cua10", "cua16"], default="cua16")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", default="glimmer/.run/cua16_results.json")
    ap.add_argument("--md", default="glimmer/.run/cua16_report.md")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    bridge = MuxBridge.connect_local(args.local_port) if args.local_port else MuxBridge.connect_ssh(args.gpu_instance_id)
    only = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    try:
        rep = run_suite(
            bridge,
            suite=args.suite,
            width=args.width,
            height=args.height,
            effort=args.effort,
            max_tokens=args.max_tokens,
            only=only,
            verbose=not args.quiet,
        )
    finally:
        bridge.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = format_markdown_report(rep)
    Path(args.md).write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
