# Skydive CUA — Real-Time RISC Computer-Use Harness for macOS + GPU VLMs

A low-latency, end-to-end **Computer-Use Agent (CUA)** pipeline pairing native Apple Silicon screen capture and CoreGraphics/Accessibility actuation with GPU-hosted Vision-Language Models (**Muse Glimmer 1.5 30B INT4** on H100, plus an earlier **Sage-Interaction / MiniCPMO** streaming stack).

Instead of CISC JSON tool-calling wrappers, Skydive compiles GUI interaction into a **16-opcode line-oriented streaming RISC-v2 ISA** executed turn-by-turn over a dual-channel binary/SSE multiplex bridge with **strictly bounded KV memory** (`--context 8192`).

---

## Live Benchmark Summary (`Skydive CUA-16`)

Evaluated live against `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` (`cuda-int4-text-vision`, `muse-inference`, `sm90` AOTI + Helion INT4×INT8 + DFlash-2) on a single **Mumbai spot H100**:

| Category | Pass Rate | Highlights |
|---|---:|---|
| **Real Google Chrome (DOM via Playwright)** | **2 / 2** | Flight booking (`R1`), Kanban drag/comment (`R2`) |
| **Non-Browser OS / CLI Hybrid** | **7 / 7** | Settings toggle, Notes, slider drag, CSV `sh` sum, safety refusal, code bugfix + `unittest`, cross-app Email→Calendar |
| **Browser Simulations** | **6 / 7** | Gmail draft, YouTube popup recovery, multi-field form, scroll-inspect, e-commerce filter+coupon, GitHub PR review |
| **Overall (`CUA-16`)** | **15 / 16 (93.8%)** | 1 parse error across 76 live turns; 0 KV growth (`max 1,513 chars/prompt`) |

### Latency Breakdown (1st-Action Streaming Turn)

| Stage | p50 | p95 | Notes |
|---|---:|---:|---|
| **Pure H100 GPU 1st-Action (`Muse Glimmer 1.5 INT4`)** | **474.7 ms** | 842.3 ms | `effort=low`, `960×600`, `28.5 KB` avg JPEG |
| **Measured Lor SSH Relay Tax (control plane boomerang)** | +626.5 ms | +974.7 ms | Eliminated on direct India↔Mumbai transport (`29 ms` TCP RTT) |
| **Estimated Direct India Mac → Mumbai H100 1st-Action** | **~515.8 ms** | ~886.2 ms | GPU + 29 ms RTT + 50 Mbps upload + 6 ms M4 encode |

Full per-task tables and raw traces live in [`benchmarks/cua16_live_run1.md`](benchmarks/cua16_live_run1.md) and [`benchmarks/cua16_live_run1.json`](benchmarks/cua16_live_run1.json).

---

## Architecture

Full specification: [`glimmer/ARCHITECTURE.md`](glimmer/ARCHITECTURE.md).

```text
macOS (Apple Silicon)                                   GPU Node (H100)
┌─────────────────────────────────────────────┐         ┌──────────────────────────────────────┐
│ 1. Aspect-Exact 30 FPS ScreenCaptureKit     │         │ glimmer/server.py (FastAPI / SSE)    │
│    live/capture.mm -> 774x500 / 928x600     │         │  • BoundedScreenMemory (<=775 chars) │
│ 2. NEON 32x32 Tile Diff + Multi-Cluster     │  CH0/1  │  • Multi-cluster crop strip composer │
│    glimmer/wire.py + fivt/wire/diff.cpp     ├────────►│  • OpenAI /v1/chat/completions proxy │
│ 3. 0.3ms OS Telemetry (NSWorkspace + CG)    │  Mux    │                                      │
│    glimmer/telemetry.py (0..1000 cursor)    │◄────────┤ muse-inference (Muse Glimmer 1.5)    │
│ 4. Closed-Loop Controller + Safety Guards   │  SSE    │  • sm90 AOTI + INT4xINT8 + DFlash-2  │
│    glimmer/agent.py + glimmer/executor.py   │  RISC   │  • Hard --context 8192 KV ceiling    │
│ 5. Native Actuator (120Hz Glide + AX Snap)  │         └──────────────────────────────────────┘
│    glimmer/act.mm -> act.dylib              │
└─────────────────────────────────────────────┘
```

### Key Design Choices
1. **16-Opcode Streaming RISC-v2 ISA (`glimmer/isa.py`):**
   - Pointer & precision: `m X Y` (move), `n DX DY` (micro-nudge), `c X Y [btn] [clicks] [mods]`, `d X1 Y1 X2 Y2` (drag), `s X Y DX DY` (scroll)
   - Text & rich drafting: `t TEXT`, **`write X Y TEXT`** / **`draft`** (atomic focus + native `NSPasteboardTypeHTML` rich-text paste + pluggable `--writer-hook` in `glimmer/writer.py`), `k COMBO`
   - OS & hybrid planes: `o APP`, `clip set/get`, `sh CMD` (risk-gated shell/Python), `z X1 Y1 X2 Y2` (native 2× Retina `SCScreenshotManager` zoom), `ax X Y` (Accessibility micro-probe), `note KEY VAL` (bounded 3-slot working memory), `wait MS`, `think`, `done`/`fail`/`ask`
2. **Smooth, Zero-Drift Mouse Precision (`glimmer/act.mm`, `glimmer/telemetry.py`):**
   - Aspect-exact capture (`928×600` for `1728×1117` 16" MacBook Pro) eliminates ScreenCaptureKit pillarboxing drift (~29 pt error).
   - Unified `0..1000` cursor coordinates across telemetry and actions.
   - 120 Hz ease-out cubic cursor glide (`40–110 ms`) + 20 ms hover settle + `<1 ms` magnetic `AXUIElement` target snapping (hard-blocked from ever snapping onto destructive controls).
3. **Safety Rails (`glimmer/executor.py`, `glimmer/act.mm`):**
   - Tagged synthetic `CGEvent`s (`SKYDIVE_TAG`) + passive `CGEventTap` human-wins / `Esc` kill-switch.
   - Pre-click 64×64 pixel-patch popup guard (aborts if UI changed under cursor).
   - On-click AX destructive-button gate (`Send`, `Delete`, `Pay`, `Submit`, `Merge`) + immediate termination on refused shell safety gates.
4. **Strictly Bounded KV & Delta Vision (`glimmer/wire.py`, `glimmer/agent.py`, `glimmer/server.py`):**
   - Stateless single-turn inference + fixed-size rolling `BoundedActionLedger` (4 receipts + 3 pinned `note`s) + `BoundedScreenMemory`.
   - 8-connected-component dirty-crop JPEG deltas (`6–33 KB` vs `~1 MB` raw BGRA).

---

## Repository Layout

```text
glimmer/                  # Active Muse Glimmer 1.5 RISC-v2 CUA stack
  ARCHITECTURE.md         # Full RISC-v2 architecture blueprint
  isa.py                  # 16-opcode streaming ISA, parser, prompts, coordinate math
  wire.py                 # Binary protocol + Jpeg / Hybrid / MultiClusterDeltaEncoder
  mux.py                  # Dual-channel non-blocking MuxBridge (CH0 frames + CH1 SSE + ABORT)
  telemetry.py            # 0.3ms native macOS telemetry + aspect-exact sizing
  writer.py               # Markdown -> rich HTML/text formatter + pluggable WriterHarness
  act.mm                  # Native macOS Objective-C++ actuator (CGEvent, AX, Retina zoom, rich paste)
  executor.py             # NativeMacActuator, pre-click pixel guard, AX & shell safety gates
  agent.py                # ClosedLoopAgent, BoundedActionLedger, settle detector, effort router
  server.py               # GPU gateway (FastAPI + SSE streaming + bounded screen memory)
  launch.py               # Bounded Mumbai spot H100 launcher
  client.py               # Interactive CLI (ask / read / agent-confirm / agent-auto / agent-dry)
  Skydive Glimmer.command # One-click macOS launcher
  suite/                  # Skydive CUA-16 benchmark suite (browser sim + real Chrome DOM + OS/CLI)
  test_*.py               # Unit & integration tests (ISA, M1, M2/M3, mouse precision)
live/                     # Earlier Sage-Interaction (MiniCPMO) streaming stack + capture.mm
  capture.mm              # Hardware-scaled 30 FPS ScreenCaptureKit Objective-C++ dylib
fivt/wire/                # ARM NEON 32x32 tile differ (diff.cpp) & low-level wire codec
fixtures/                 # Synthetic PIL UI test frames (00..11.png + cases.jsonl)
benchmarks/               # Live H100 CUA-16, CUA-10, edge-eval, and E2E JSON/Markdown scorecards
```

---

## Quickstart

### 1. Install Python Dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Offline Test Suite (Linux or macOS)
```bash
python3 -m unittest \
  glimmer.test_isa \
  glimmer.test_m1 \
  glimmer.test_m2_m3 \
  glimmer.test_mouse \
  glimmer.suite.test_suite
```

### 3. Build Native macOS Libraries (Apple Silicon)
```bash
# 30 FPS ScreenCaptureKit capture library
clang++ -std=c++17 -O3 -fobjc-arc -shared -o live/capture.dylib live/capture.mm \
  -framework ScreenCaptureKit -framework CoreMedia -framework CoreVideo \
  -framework CoreGraphics -framework Foundation

# Native CGEvent + Accessibility + Retina zoom + rich paste actuator
clang++ -std=c++17 -O3 -fobjc-arc -shared -o glimmer/act.dylib glimmer/act.mm \
  -framework ApplicationServices -framework AppKit -framework CoreGraphics \
  -framework ScreenCaptureKit -framework Foundation

# NEON 32x32 tile differ
(cd fivt/wire && ./build.sh)
```

### 4. Run Live Against a GPU Endpoint
Point the client at any OpenAI-compatible `glimmer.server` endpoint (default `http://127.0.0.1:8001`):
```bash
# Interactive closed-loop agent with confirmation on risky actions
python3 -m glimmer.client --mode agent --exec-mode confirm --preset 928x600

# Or run the CUA-16 live benchmark suite against a running gateway
python3 -m glimmer.suite.runner --base-url http://127.0.0.1:8001
```
