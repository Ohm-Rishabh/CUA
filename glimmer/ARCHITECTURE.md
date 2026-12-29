# Skydive RISC-v2: General-Purpose Real-Time macOS Harness Architecture

**Model:** `meta-models/Muse-Glimmer-1.5-30B` (Apache 2.0, `cuda-int4-text-vision` via `muse-inference`, swappable to BF16/NVFP4/SGLang/vLLM over OpenAI `/v1/chat/completions`)  
**Target:** Real-time execution of **all** desktop & developer tasks on macOS without sacrificing latency or accuracy.

---

## 1. Why Step 1's 9-Opcode GUI-Only RISC ISA Is Too Constrained

Our Step 1 RISC ISA (`c, t, k, s, d, o, z, w, done/fail`) proved streaming line execution works (0 parse errors, 303–441 ms GPU, 24 ms for 6 actions), but falls short of **general-purpose PC use** in five concrete ways:

1. **Pixel-only control is slow and brittle for programmatic OS work:** Editing files, running git/builds, inspecting PDFs/CSVs, managing 50 files, or reading terminal output via clicks takes 30–60 turns and fails frequently. Hybrid GUI+CLI agents (*HybridCUA*, OSWorld-MCP) gain **+15–30 pts** accuracy while slashing turn count **5×** — and Muse Glimmer 1.5 specifically scores **74.1% DeepSWE** and **83.9% ScreenSpot-Pro with Python**.
2. **Missing desktop input primitives:** No hover (`m`), no modifier-clicks (`cmd+click`, `shift+click`), no key hold/release (scrubbing, games, Cmd-Tab), no horizontal scroll (spreadsheets, Figma, wide editors), and no lossless clipboard read/write (`clip`).
3. **Pure 960×600 vision misses 8–9pt text and disabled/off-screen controls:** Dumping a full Accessibility tree every turn kills latency (+5,000–15,000 tokens), yet zero structured sensing hurts accuracy on dense IDEs/web apps.
4. **Static reasoning effort forces a bad tradeoff:** `effort=low` (~350 ms) is fast for routine steps but weak on hard recovery/planning; `effort=high` (~5.4 s) is accurate but destroys real-time feel on trivial clicks.
5. **Single-lock synchronous transport blocks continuous perception:** While the model thinks or streams for 0.5–5 s, our current single-lock SSH bridge blocks background frame uploads — preventing real-time visual interrupts and zero-wait frame freshness.

---

## 2. The RISC-v2 Solution: 14 Orthogonal Opcodes Across 4 Planes

Keep the **RISC line-stream discipline** (1 short opcode per line, zero JSON schema bloat, ~5–8 tokens/action, stream-and-execute immediately on `\n`, `0..1000` normalized grid), while expanding cleanly to **4 orthogonal planes**:

### Plane 1 — Complete Human Input (8 opcodes, zero gaps)
```text
m X Y                     # hover / move without clicking (dropdowns, tooltips, scrubbers)
c X Y [l|r|m] [1|2|3] [M] # click: button, multi-click, optional modifiers (e.g. c 420 310 l 1 cmd)
d X1 Y1 X2 Y2 [M]         # drag with optional modifiers (e.g. opt+drag to copy)
s X Y DX DY               # 2D scroll (horizontal + vertical)
t TEXT                    # fast CGEvent typing (~0.3 ms/char; clipboard-safe Cmd+V if >24 chars)
k COMBO [down|up|MS]      # tap, hold, or release keys/shortcuts (k cmd+l, k space down, k space up)
o TARGET                  # instant OS open: app name or URL via NSWorkspace (o Google Chrome, o https://...)
clip get | clip set TEXT  # lossless clipboard read/write (no OCR typos on code/URLs/tables)
```

### Plane 2 — Programmatic OS / Shell Plane (1 opcode)
```text
sh CMD                    # bounded local shell/Python command (timeout 10s, stdout/stderr capped <=600 chars)
```
- Unlocks **every non-visual PC task** in 1 turn: file manipulation, coding, git, CSV/PDF/JSON parsing, package installs, AppleScript/Chrome tab inspection, system status.
- Risk-gated locally before execution (read-only commands auto-run if enabled; destructive commands like `rm -rf`, `sudo`, credential paths, or outbound pushes pause for user confirmation).

### Plane 3 — Pull-On-Demand Precision Sensing (2 opcodes — ZERO default token tax!)
```text
z X1 Y1 X2 Y2             # native-Retina 3456x2234 foveated crop (~8 ms via SCScreenshotManager)
ax [X Y | QUERY]          # targeted Accessibility/DOM micro-probe (~80-150 tokens, top 10 elements + 0..1000 rects)
```
- **Default turn stays pure vision** (`70–240 ms` TTFT) — zero Accessibility tree bloat!
- When the model encounters tiny 8pt text, crowded tables, or ambiguous buttons, it pulls a **true Retina crop (`z`)** or **10-line local AX table (`ax`)** for just that turn.

### Plane 4 — Flow Control & Adaptive Reasoning (3 opcodes)
```text
wait [MS]                 # event-driven visual settle wait (wakes immediately on settle; MS is max cap)
think                     # escalate ONLY the next turn to effort=medium/high for hard planning/recovery
done MSG | fail MSG | ask MSG  # finish, report blocker, or pause to ask user (login/2FA/preference)
```

---

## 3. Pipeline Wiring: Keeping Latency Low AND Accuracy High

```text
Ohm's MacBook Pro (M4 Pro)                                    Mumbai H100 (or B300)
──────────────────────────                                    ─────────────────────
30 FPS ScreenCaptureKit (capture.dylib, 960x600 BGRA)
  ├── Local Visual Watchdog (<0.2 ms/frame)
  │     • Pre-click 64x64 patch hash guard
  │     • NSWorkspace frontmost-app & modal guard
  │     • Settle detector (wakes immediately on paint settle)
  ├── Multi-Cluster Dirty Crop Encoder (wire.py)
  │     • Connected-component tile clusters (1-3 tight JPEG crops)
  │     • Fallback full JPEG only if total dirty area > 45%
  │
  ├── [CH 0: Non-blocking Async Frame Stream] ──────────────► glimmer/server.py
  │     (never blocked by LLM thinking; GPU always hot!)        ├── Persistent RGB framebuffer
  │                                                             ├── BoundedScreenMemory (<=250 tok)
  ├── [CH 1: Full-Duplex Action + Interrupt Stream] ◄─────────► ├── Adaptive Effort Router
  │     • Streams RISC-v2 lines via SSE (`stream: true`)        │     • Default: effort=low (~70-350 ms)
  │     • Mac sends instant ABORT on unexpected popup!          │     • Escalate: Turn 0 / interrupt / stall / `think`
  │                                                             └── muse-inference serve (port 8000)
  └── Native Actuator (glimmer/act.mm -> act.dylib)                   Muse Glimmer 1.5 INT4 + DFlash-2
        • Direct CGEvent (<1-3 ms) + tagged SKYDIVE_TAG               (--context 8192 hard KV ceiling)
        • Human-wins CGEventTap + Esc kill-switch
        • On-click AX destructive-label gate (<0.5 ms)
        • On-demand Retina zoom (`z`), AX micro-probe (`ax`), bounded `sh`
```

### Five Core Wiring Mechanisms

1. **Dual-Channel Multiplexed Transport (Zero Head-of-Line Blocking)**
   - Separate **Channel 0 (non-blocking 30 FPS delta frame upload)** from **Channel 1 (streamed RISC actions + `ABORT` interrupts)** over a single persistent connection using length-prefixed channel-tagged frames (`!BBI`).
   - Result: While Muse is thinking or executing a `sh` command, Channel 0 keeps the GPU framebuffer continuously up-to-date. When the next turn triggers, the fresh image is **already on the GPU** (zero upload wait!).

2. **Multi-Cluster Dirty Crops (Fixing Two-Region Full-Frame Fallbacks)**
   - Instead of one giant bounding box when two separate areas change (e.g., row 2 un-highlights AND row 7 highlights, or sidebar + main pane), group dirty 32×32 tiles via 8-connected components into up to **3 tight crops** (~3–10 KB total) and paste each into the server canvas.
   - Keeps incremental vision in the **~70–110 ms TTFT** regime across far more real desktop interactions.

3. **Zero-Latency Local Speculation & Interrupts (Accuracy Without Extra LLM Calls)**
   - **Pre-click 64×64 pixel guard (<0.2 ms):** Aborts a speculative batch immediately if an ad/popup/toast shifts pixels under `(X, Y)` while Muse was generating.
   - **Frontmost-app & modal guard (<0.1 ms):** Aborts `k`/`t` immediately if focus moved unexpectedly (e.g., Chrome profile picker or macOS permission sheet).
   - **Event-driven settle detector:** Replaces hardcoded `w 1500`/`w 2000` with 30 FPS change-start → change-settle detection (~250 ms on fast loads, waits cleanly on slow sites).
   - **Stall detector:** If 2 consecutive actions produce 0% visual change, injects `err: screen unchanged` and escalates `effort` for 1 turn (or triggers `ax` / `z`).

4. **Adaptive Effort Router (Same Single Model — Reflex vs. Deliberate)**
   - **Default (`effort=low`):** 90% of turns run at **~70–350 ms GPU** (`350–640 tok/s` DFlash-2).
   - **Auto-escalate (`effort=medium`, 1 turn only):** Triggered automatically on complex Turn-0 decomposition, mid-batch visual interrupts, 2-turn stalls, or explicit `think` opcode — then immediately drops back to `effort=low`.
   - Avoids paying 5.4 s `high` thinking on trivial clicks while preserving high-accuracy recovery when surprises hit.

5. **Compact Situational Telemetry + Strictly Bounded KV Cache**
   - Every turn carries a **~30-token OS telemetry header** (`app="Google Chrome" win="YouTube" cursor=(312,188) display=1728x1117 last="ok: o Chrome; k cmd+l"`) so Muse never wastes visual tokens guessing active window focus or whether its last command succeeded.
   - Rolling ledger capped at **4 recent receipts + base summary (≤250 tokens)** + immutable prefix-cached RISC-v2 prompt (~260 tokens) + hard `--context 8192` ceiling → **flat KV cache forever**.

---

## 4. Implementation Roadmap (Incremental, Measurable Milestones)

| Milestone | Scope | Verification Gate |
|---|---|---|
| **M1 — Dual-Channel Wire + Multi-Cluster Crops + OS Telemetry** | Upgrade `glimmer/wire.py` & `REMOTE_BRIDGE` to multiplexed CH0/CH1; add connected-component multi-crop diff; inject 30-token macOS frontmost-app/window telemetry; expand `glimmer/isa.py` to 14 RISC-v2 opcodes. | Unit tests + 2-region dirty crop stays `<15 KB` (no full-frame fallback); CH0 never blocks during CH1 SSE stream. |
| **M2 — Native macOS Actuator & Guards (`glimmer/act.mm`)** | Compile `act.dylib` (`CGEvent` + `NSWorkspace` + clipboard + tagged human-wins `CGEventTap` + `Esc` kill-switch + on-click AX safety gate + on-demand `ax` micro-probe + Retina `z` capture). | Headless unit checks + live Mac confirm-mode test on Chrome/Notes/Finder with forced popup-interrupt test. |
| **M3 — Closed-Loop Speculative Controller (`glimmer/agent.py`)** | Wire multi-turn loop with visual settle detector, pre-click pixel guard, adaptive `effort` escalation (`low` ↔ `medium`), bounded `sh` plane (with risk gate), and stall recovery. | End-to-end real Mac tasks: (a) Chrome → YouTube → play specific video (handling ads/popups), (b) unfamiliar website search & navigate, (c) hybrid GUI + `sh` coding/file task. |
| **M4 — Latency Floor Breakthrough (Optional / Parallel)** | Direct India ↔ Mumbai transport (Tailscale P2P / Cloudflare `BOM` / `lor compute endpoint` → wire `600 ms → ~35 ms`) + optional 8×H100 TP (same $16/hr node) or Blackwell B300 NVFP4. | Full action turn drops from ~1.1 s (SSH) → **~150–400 ms true real-time**. |
