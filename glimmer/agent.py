"""M3 Speculative Closed-Loop Multi-Turn Controller for Skydive RISC-v2.

Features:
  - Closed-loop multi-turn execution (observe -> stream RISC-v2 -> execute w/ guards -> visual settle -> repeat)
  - Multi-task queue with clean bounded-KV boundaries (zero cross-task bleed, zero KV growth)
  - Event-driven visual settle detector (replaces hardcoded w 1500 / w 2000 sleeps)
  - Adaptive effort router (default effort=low; auto-escalates 1 turn to medium on Turn 0 complex,
    visual interrupt, 2-turn stall, or explicit `think` opcode)
  - Three modes: `dry-run` (log only), `confirm` (confirm each streamed batch), `auto` (execute
    each safe opcode the millisecond its line arrives on CH1, with live CH1 ABORT on interrupt!)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable

import numpy as np

from glimmer.executor import ActionExecutor, ExecOutcome
from glimmer.isa import Action, format_dry_run
from glimmer.mux import MuxBridge
from glimmer.telemetry import MacTelemetryProbe
from glimmer.wire import MultiClusterDeltaEncoder, pack_infer


class BoundedActionLedger:
    """Strictly fixed-size rolling action history so prompt tokens & KV NEVER grow unboundedly."""

    def __init__(self, max_receipts: int = 4, max_receipt_chars: int = 280, max_notes: int = 3):
        self.max_receipt_chars = max_receipt_chars
        self.goal: str = ""
        self.turn: int = 0
        self.receipts: deque[str] = deque(maxlen=max_receipts)
        self.notes: deque[str] = deque(maxlen=max_notes)
        self.clipboard_preview: str = ""
        self.recent_sigs: deque[str] = deque(maxlen=4)
        self.zoom_box: tuple[int, int, int, int] | None = None
        self.consecutive_stalls: int = 0
        self.last_sig: str = ""

    def reset_for_task(self, goal: str) -> None:
        self.goal = goal.strip()
        self.turn = 0
        self.receipts.clear()
        self.notes.clear()
        self.clipboard_preview = ""
        self.recent_sigs.clear()
        self.zoom_box = None
        self.consecutive_stalls = 0
        self.last_sig = ""

    def add_note(self, text: str) -> None:
        clean = " ".join(text.split())[:80]
        if clean and clean not in self.notes:
            self.notes.append(clean)

    def set_clipboard_preview(self, text: str) -> None:
        self.clipboard_preview = " ".join(text.split())[:80]

    def add_receipt(self, turn: int, ran: list[str], outcome: str, changed_pct: float | None = None) -> None:
        ops = "; ".join(r[:50] for r in ran[:4]) if ran else "(none)"
        if len(ops) > 90:
            ops = ops[:87] + "..."
        chg = f" | chg={changed_pct*100:.1f}%" if changed_pct is not None else ""
        line = f"T{turn}: {ops} -> {outcome}{chg}"
        self.receipts.append(" ".join(line.split())[: self.max_receipt_chars])

    def render_prompt(self, telemetry_hdr: str, extra_hint: str = "") -> str:
        lines = []
        if telemetry_hdr:
            lines.append(telemetry_hdr)
        lines.append(f"Goal: {self.goal}")
        if self.notes:
            lines.append("Pinned notes: " + " | ".join(self.notes))
        if self.clipboard_preview:
            lines.append(f"Clipboard: {self.clipboard_preview}")
        if self.zoom_box is not None:
            zx1, zy1, zx2, zy2 = self.zoom_box
            lines.append(f"View: Retina zoom crop of global box ({zx1},{zy1})-({zx2},{zy2}); emit 0..1000 coords inside this crop.")
        if self.receipts:
            lines.append("Recent turns:\n" + "\n".join(f"- {r}" for r in self.receipts))
        if extra_hint:
            lines.append(f"Hint: {extra_hint}")
        lines.append("Emit ONLY valid RISC-v2 opcode lines for the next step:")
        return "\n".join(lines)

    def char_len(self) -> int:
        return len(self.render_prompt(""))


def frame_diff_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Fast subsampled RGB difference fraction (every 4th pixel -> <0.15 ms on 960x600)."""
    if a.shape != b.shape:
        return 1.0
    sa = a[::4, ::4, :3].astype(np.int16)
    sb = b[::4, ::4, :3].astype(np.int16)
    return float((np.abs(sa - sb).max(axis=2) > 12).mean())


def wait_for_visual_settle(
    ref_frame: np.ndarray,
    get_frame: Callable[[], np.ndarray | None],
    *,
    max_ms: int = 2000,
    quiet_ms: int = 220,
    poll_ms: int = 35,
    start_thresh: float = 0.005,
    quiet_thresh: float = 0.008,
    interrupted_fn: Callable[[], str | None] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Event-driven visual settle wait: wakes as soon as screen changes & settles, never dumb-sleeps."""
    t0 = time.monotonic()
    deadline = t0 + max(0.05, max_ms / 1000.0)
    prev = ref_frame
    latest = ref_frame
    saw_change = False
    quiet_since: float | None = None

    while time.monotonic() < deadline:
        if interrupted_fn and interrupted_fn():
            break
        cur = get_frame()
        now = time.monotonic()
        if cur is not None:
            step_diff = frame_diff_fraction(prev, cur)
            total_diff = frame_diff_fraction(ref_frame, cur)
            latest = cur
            prev = cur
            if total_diff >= start_thresh:
                saw_change = True
            if saw_change:
                if step_diff < quiet_thresh:
                    if quiet_since is None:
                        quiet_since = now
                    elif (now - quiet_since) * 1000.0 >= quiet_ms:
                        break
                else:
                    quiet_since = None
        time.sleep(poll_ms / 1000.0)

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    final_diff = frame_diff_fraction(ref_frame, latest)
    return latest, final_diff, round(elapsed_ms, 1)


@dataclass
class TaskResult:
    goal: str
    status: str  # "done" | "fail" | "ask" | "stalled" | "aborted" | "max_turns" | "dry_run"
    message: str
    turns: int
    total_actions: int
    prompt_chars_max: int
    turn_logs: list[dict[str, Any]] = field(default_factory=list)


class ClosedLoopAgent:
    """Speculative closed-loop multi-turn RISC-v2 controller."""

    def __init__(
        self,
        bridge: Any,
        executor: ActionExecutor,
        get_frame: Callable[[], np.ndarray | None],
        *,
        exec_mode: str = "confirm",  # "dry-run" | "confirm" | "auto"
        base_effort: str = "low",
        adaptive_effort: bool = True,
        max_turns: int = 15,
        max_tokens: int = 512,
        confirm_batch_cb: Callable[[list[Action]], str] | None = None,
        ask_user_cb: Callable[[str], str] | None = None,
        log_fn: Callable[[str], None] | None = None,
        telemetry_probe: MacTelemetryProbe | None = None,
        settle_quiet_ms: int = 220,
        settle_poll_ms: int = 35,
    ):
        assert exec_mode in ("dry-run", "confirm", "auto")
        self.bridge = bridge
        self.executor = executor
        self.get_frame = get_frame
        self.exec_mode = exec_mode
        self.base_effort = base_effort
        self.adaptive_effort = adaptive_effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.confirm_batch_cb = confirm_batch_cb
        self.ask_user_cb = ask_user_cb
        self.log = log_fn or (lambda s: print(s, flush=True))
        self.telemetry = telemetry_probe or MacTelemetryProbe()
        self.encoder = MultiClusterDeltaEncoder(quality=82, tile=32, pad=16, max_clusters=3, full_threshold=0.45)
        self.ledger = BoundedActionLedger(max_receipts=4)
        self.settle_quiet_ms = settle_quiet_ms
        self.settle_poll_ms = settle_poll_ms

    def _choose_effort(self, turn: int, goal: str, escalated: bool) -> str:
        if escalated:
            return "medium" if self.base_effort == "low" else self.base_effort
        if not self.adaptive_effort:
            return self.base_effort
        # Turn 0 complex multi-clause decomposition gets 1 turn of medium effort
        if turn == 1 and self.base_effort == "low" and (len(goal) > 55 or " and " in goal.lower() or " then " in goal.lower()):
            return "medium"
        return self.base_effort

    def run_task(self, goal: str) -> TaskResult:
        self.ledger.reset_for_task(goal)
        self.encoder.reset()
        self.executor.act.clear_interrupt()

        escalate_next = False
        extra_hint = ""
        pending_zoom_jpeg: bytes | None = None
        total_actions = 0
        max_prompt_chars = 0
        turn_logs: list[dict[str, Any]] = []

        for turn in range(1, self.max_turns + 1):
            self.ledger.turn = turn
            frame = self.get_frame()
            if frame is None:
                return TaskResult(goal, "fail", "No capture frame available", turn - 1, total_actions, max_prompt_chars, turn_logs)

            tele = self.telemetry.sample()
            effort = self._choose_effort(turn, goal, escalate_next)
            escalate_next = False
            prompt = self.ledger.render_prompt(tele.to_header(), extra_hint=extra_hint)
            max_prompt_chars = max(max_prompt_chars, len(prompt))
            extra_hint = ""

            # Encode current frame (or native Retina zoom JPEG if model issued `z` on previous turn!)
            if pending_zoom_jpeg is not None:
                from glimmer.wire import HEADER, META_LEN, OP_JPEG_AND_INFER
                meta_b = json.dumps(
                    {
                        "prompt": prompt,
                        "max_tokens": self.max_tokens,
                        "reasoning_effort": effort,
                        "reset_memory": (turn == 1),
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                now_ns = time.perf_counter_ns()
                self.encoder.seq += 1
                pkt = HEADER.pack(OP_JPEG_AND_INFER, 0, frame.shape[1], frame.shape[0], self.encoder.seq, 0, now_ns, now_ns) + META_LEN.pack(len(meta_b)) + meta_b + pending_zoom_jpeg
                pending_zoom_jpeg = None
            else:
                ef = self.encoder.encode(
                    frame,
                    force_key=(turn == 1),
                    infer_after=True,
                    prompt=prompt,
                    max_tokens=self.max_tokens,
                    reasoning_effort=effort,
                    pipeline="delta",
                    skip_unchanged=False,
                )
                assert ef is not None
                pkt = ef.packet

            self.log(f"\n--- Turn {turn} [effort={effort}, mode={self.exec_mode}, ledger={self.ledger.char_len()}c] ---")

            # Stream RISC-v2 actions over CH1
            t_req = time.perf_counter_ns()
            streamed: list[Action] = []
            ran_raw: list[str] = []
            parse_errors: list[dict[str, Any]] = []
            done_meta: dict[str, Any] = {}
            outcome_summary = "ok"
            terminal_status: str | None = None
            terminal_msg = ""
            want_settle_ms = 500
            expected_app: str | None = tele.app if tele.app not in ("Unknown", "LinuxTest") else None
            aborted_mid_stream = False

            if isinstance(self.bridge, MuxBridge):
                req_id, ev_iter = self.bridge.start_stream(pkt)
            else:
                req_id, ev_iter = 0, self.bridge.send_stream(pkt)

            def _run_one(act: Action) -> tuple[bool, ExecOutcome]:
                nonlocal total_actions, want_settle_ms, expected_app, escalate_next, pending_zoom_jpeg
                nonlocal terminal_status, terminal_msg, outcome_summary, extra_hint
                res = self.executor.execute(
                    act,
                    ref_frame=frame,
                    live_frame_fn=self.get_frame,
                    zoom_box=self.ledger.zoom_box,
                    expected_app=expected_app,
                )
                self.log(f"    -> {act.raw:42s} [{res.status}] {res.detail}")
                if res.status == "ok":
                    ran_raw.append(act.raw)
                    total_actions += 1
                    if act.op == "o":
                        want_settle_ms = max(want_settle_ms, 2200)
                        if act.args.get("kind") == "app":
                            expected_app = act.args["target"]
                            # Wait mid-batch until the newly opened app actually takes focus (or settles)
                            # so subsequent `k cmd+l` / `t URL` opcodes land in the target app, NOT Terminal!
                            if not isinstance(self.executor.act, type(None)) and getattr(self.executor.act, "lib", None) is not None:
                                deadline_f = time.monotonic() + 2.0
                                target_l = expected_app.lower()
                                while time.monotonic() < deadline_f and not self.executor.act.interrupted_reason():
                                    cur_a = self.telemetry.sample().app.lower()
                                    if target_l in cur_a or cur_a in target_l:
                                        time.sleep(0.15)
                                        break
                                    time.sleep(0.05)
                    elif act.op == "k" and act.args.get("combo") in ("enter", "return"):
                        want_settle_ms = max(want_settle_ms, 1800)
                    elif act.op in ("sh", "ax", "clip"):
                        outcome_summary = res.detail
                        if act.op == "clip" and act.args.get("action") == "set":
                            self.ledger.set_clipboard_preview(act.args.get("text", ""))
                    return True, res
                if res.status == "note":
                    self.ledger.add_note(res.detail)
                    ran_raw.append(act.raw)
                    total_actions += 1
                    outcome_summary = f"noted: {res.detail}"
                    return True, res
                if res.status == "wait":
                    ms_cap = int((res.extra or {}).get("ms", 1200))
                    want_settle_ms = max(want_settle_ms, ms_cap)
                    ran_raw.append(act.raw)
                    # Actually wait mid-batch for visual settle (wakes early as soon as screen settles!)
                    cur_f = self.get_frame()
                    if cur_f is not None:
                        wait_for_visual_settle(
                            cur_f,
                            self.get_frame,
                            max_ms=min(ms_cap, 2500),
                            quiet_ms=self.settle_quiet_ms,
                            poll_ms=self.settle_poll_ms,
                            interrupted_fn=self.executor.act.interrupted_reason,
                        )
                    return True, res
                if res.status == "zoom":
                    self.ledger.zoom_box = (res.extra or {}).get("zoom_box")
                    pending_zoom_jpeg = (res.extra or {}).get("jpeg")
                    ran_raw.append(act.raw)
                    outcome_summary = res.detail
                    return False, res  # Zoom ends batch immediately to re-observe sharply
                if res.status == "think":
                    escalate_next = True
                    outcome_summary = "escalated effort"
                    return False, res
                if res.status in ("done", "fail"):
                    terminal_status = res.status
                    terminal_msg = res.detail
                    outcome_summary = f"{res.status}: {res.detail}"
                    return False, res
                if res.status == "ask":
                    if self.ask_user_cb is not None:
                        reply = self.ask_user_cb(res.detail)
                        outcome_summary = f"user replied: {reply}"
                        extra_hint = f"User answered your question ({res.detail!r}) with: {reply!r}"
                        return False, res
                    terminal_status = "ask"
                    terminal_msg = res.detail
                    outcome_summary = f"ask: {res.detail}"
                    return False, res
                if res.status == "blocked":
                    # User explicitly declined a destructive/risky safety gate:
                    # NEVER let the model bypass the refusal via another method (e.g. GUI Terminal)!
                    terminal_status = "fail"
                    terminal_msg = f"safety gate blocked: {res.detail}"
                    outcome_summary = f"blocked: {res.detail}"
                    return False, res
                # aborted — stop batch immediately and escalate next turn!
                outcome_summary = f"{res.status}: {res.detail}"
                escalate_next = True
                extra_hint = f"Previous batch stopped ({res.status}: {res.detail}). Inspect the updated screen before acting."
                return False, res

            for ev in ev_iter:
                et = ev.get("type")
                if et == "action":
                    act = Action(ev["op"], ev["raw"], ev.get("args") or {})
                    streamed.append(act)
                    wall_ms = (time.perf_counter_ns() - t_req) / 1e6
                    self.log(f"  [+{wall_ms:5.0f}ms] {act.raw:44s} | {format_dry_run(act, self.executor.display_w, self.executor.display_h, self.ledger.zoom_box)}")
                    if self.exec_mode == "auto":
                        cont, res = _run_one(act)
                        if not cont:
                            if res.status in ("aborted", "blocked", "zoom", "think") and isinstance(self.bridge, MuxBridge) and req_id:
                                self.bridge.abort(req_id)
                                aborted_mid_stream = True
                            break
                elif et == "commentary":
                    self.log(f"  [commentary] {ev.get('text', '')}")
                elif et == "parse_error":
                    parse_errors.append(ev)
                    outcome_summary = f"parse_error: {ev.get('reason')}"
                    escalate_next = True
                    extra_hint = f"Invalid opcode line {ev.get('raw')!r}: {ev.get('reason')}. Emit ONLY valid RISC-v2 opcodes."
                    self.log(f"  [PARSE_ERROR fail-closed] {ev.get('raw')!r}: {ev.get('reason')}")
                    break
                elif et == "done":
                    done_meta = ev
                elif et == "aborted":
                    aborted_mid_stream = True
                    break
                elif et == "error":
                    return TaskResult(goal, "fail", f"stream error: {ev.get('error')}", turn, total_actions, max_prompt_chars, turn_logs)

            # Clear zoom box after it was consumed for this turn (unless a new `z` just set one)
            if pending_zoom_jpeg is None:
                self.ledger.zoom_box = None

            if self.exec_mode == "dry-run":
                turn_logs.append({"turn": turn, "effort": effort, "streamed": [a.raw for a in streamed], "done": done_meta})
                return TaskResult(goal, "dry_run", f"streamed {len(streamed)} actions", turn, len(streamed), max_prompt_chars, turn_logs)

            if self.exec_mode == "confirm" and streamed and not parse_errors:
                decision = self.confirm_batch_cb(streamed) if self.confirm_batch_cb else "run"
                if decision == "stop":
                    return TaskResult(goal, "aborted", "stopped by user at confirm prompt", turn, total_actions, max_prompt_chars, turn_logs)
                if decision == "skip":
                    outcome_summary = "skipped by user"
                else:
                    self.executor.act.clear_interrupt()
                    for act in streamed:
                        cont, _ = _run_one(act)
                        if not cont:
                            break

            # Terminal check (`done`, `fail`, `ask`)
            if terminal_status is not None:
                turn_logs.append({"turn": turn, "effort": effort, "ran": ran_raw, "outcome": outcome_summary})
                return TaskResult(goal, terminal_status, terminal_msg, turn, total_actions, max_prompt_chars, turn_logs)

            # Check human interrupt after batch
            intr = self.executor.act.interrupted_reason()
            if intr:
                self.executor.act.release_modifiers()
                turn_logs.append({"turn": turn, "effort": effort, "ran": ran_raw, "outcome": f"human interrupt: {intr}"})
                return TaskResult(goal, "aborted", f"human interrupt ({intr})", turn, total_actions, max_prompt_chars, turn_logs)

            # Event-driven visual settle (only if we ran GUI/wait actions and didn't just zoom/sh)
            changed_pct: float | None = None
            if pending_zoom_jpeg is None and any(a.op in ("c", "d", "s", "t", "write", "k", "o", "wait", "m", "n") for a in streamed):
                _, changed_pct, settle_ms = wait_for_visual_settle(
                    frame,
                    self.get_frame,
                    max_ms=want_settle_ms,
                    quiet_ms=self.settle_quiet_ms,
                    poll_ms=self.settle_poll_ms,
                    interrupted_fn=self.executor.act.interrupted_reason,
                )
                self.log(f"  [settle] changed={changed_pct*100:.1f}% in {settle_ms:.0f}ms")

            self.ledger.add_receipt(turn, ran_raw or [a.raw for a in streamed[:3]], outcome_summary, changed_pct)
            turn_logs.append(
                {
                    "turn": turn,
                    "effort": effort,
                    "ran": ran_raw,
                    "outcome": outcome_summary,
                    "changed_pct": round(changed_pct, 4) if changed_pct is not None else None,
                    "aborted_mid_stream": aborted_mid_stream,
                }
            )

            # Stall & 2-turn ping-pong oscillation detector
            sig = "|".join(a.raw for a in streamed)
            oscillating = bool(sig) and len(self.ledger.recent_sigs) >= 2 and self.ledger.recent_sigs[-2] == sig and sig != self.ledger.recent_sigs[-1]
            self.ledger.recent_sigs.append(sig)
            if oscillating:
                escalate_next = True
                extra_hint = "Detected ping-pong oscillation between two views! Pin any needed code/value with `note VALUE` or `clip set VALUE` BEFORE switching tabs/apps."
            no_progress = (changed_pct is not None and changed_pct < 0.001) and (not any(a.op in ("sh", "ax", "clip", "z", "think", "note") for a in streamed))
            if no_progress or (sig and sig == self.ledger.last_sig and not ran_raw):
                self.ledger.consecutive_stalls += 1
                if self.ledger.consecutive_stalls >= 3:
                    return TaskResult(goal, "stalled", f"screen unchanged after {self.ledger.consecutive_stalls} consecutive turns", turn, total_actions, max_prompt_chars, turn_logs)
                if self.ledger.consecutive_stalls >= 2:
                    escalate_next = True
                    extra_hint = "Screen did not change on the last 2 turns. Try a different approach (k esc, scroll, ax probe, z zoom, or sh)."
            else:
                self.ledger.consecutive_stalls = 0
            self.ledger.last_sig = sig

        return TaskResult(goal, "max_turns", f"reached max_turns={self.max_turns}", self.max_turns, total_actions, max_prompt_chars, turn_logs)

    def run_tasks(self, goals: list[str]) -> list[TaskResult]:
        """Execute multiple tasks sequentially with clean bounded-KV handoff between tasks."""
        results = []
        for i, g in enumerate(goals, 1):
            self.log(f"\n================ TASK {i}/{len(goals)}: {g} ================")
            res = self.run_task(g)
            results.append(res)
            self.log(f"================ TASK {i} END: {res.status} ({res.message}) ================")
            if res.status == "aborted" and "human interrupt" in res.message:
                break
        return results
