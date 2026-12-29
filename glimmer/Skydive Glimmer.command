#!/bin/bash
set -eu
cd "$HOME/skydive-bench"
export PATH="$HOME/.lor/runtime/current/bin:$HOME/.lor/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
unset PYTHONHOME PYTHONPATH

PY=/opt/anaconda3/bin/python3
NAME="glimmer-live"
ACTIVE="glimmer/.run/$NAME/active.json"

echo ""
echo "=================================================================="
echo "  Skydive  ·  Muse Glimmer 1.5 (30B INT4 Vision) Live Screen Agent"
echo "=================================================================="
echo "  GPU: Mumbai spot H100 (gke-asia-south1-h100, 30 min auto-expiry)"
echo '  Cost: $2/GPU-hr x 8 GPUs = $16/hr whole-node while running.'
echo ""

# 1. Ensure lor CLI is logged in for this Terminal
if ! lor billing get >/dev/null 2>&1; then
  echo "Signing in to Lor CLI (one-time browser login)..."
  lor login
fi

# 2. Reuse a running instance if present, or explicitly confirm starting one
GID=""
if [[ -f "$ACTIVE" ]]; then
  CUR_GID=$("$PY" -c "import json; print(json.load(open('$ACTIVE')).get('gpu_instance_id',''))" 2>/dev/null || true)
  if [[ -n "$CUR_GID" ]]; then
    ST=$(lor compute instance get --gpu-instance-id "$CUR_GID" 2>/dev/null | "$PY" -c "import sys,json; d=json.load(sys.stdin); d=d.get('gpu_instance',d); print(d.get('state',''))" 2>/dev/null || true)
    if [[ "$ST" == *RUNNING ]]; then
      GID="$CUR_GID"
      echo "Reusing running Muse Glimmer 1.5 GPU instance: $GID"
    fi
  fi
fi

if [[ -z "$GID" ]]; then
  read -r -p 'Type START to spin up a fresh 30-min Mumbai H100 with Muse Glimmer 1.5 (or Enter to cancel): ' go || exit 1
  if [[ "$go" != "START" ]]; then
    echo "Cancelled. No GPU started."
    exit 0
  fi
  "$PY" -u -m glimmer.launch start --name "$NAME" --minutes 30
  GID=$("$PY" -c "import json; print(json.load(open('$ACTIVE'))['gpu_instance_id'])")
fi

echo ""
echo "Choose pipeline:"
echo "  1) optimized - Hybrid JPEG dirty-crop comms (~2-15 KB) + delta-ROI vision + bounded KV [default]"
echo "  2) current   - Full-frame direct JPEG stateless baseline (~25-65 KB)"
read -r -p "Pipeline [1=optimized, 2=current, default 1]: " ppick || ppick=1
PIPELINE="optimized"
[[ "$ppick" == "2" || "$ppick" == "current" ]] && PIPELINE="current"

echo ""
echo "Choose interaction mode:"
echo "  1) ask           - Stream screen continuously + ask questions interactively"
echo "  2) read          - Continuously emit screen updates whenever your screen changes"
echo "  3) agent-confirm - LIVE macOS RISC-v2 agent (confirm each streamed batch; Esc/mouse aborts)"
echo "  4) agent-auto    - LIVE macOS RISC-v2 agent (hands-free streaming; Send/Delete/Pay ALWAYS confirm)"
echo "  5) agent-dry     - RISC-v2 agent in dry-run mode (streams opcodes + coords, zero clicks)"
read -r -p "Mode [1..5, default 3]: " pick || pick=3
MODE="agent"; EXEC_MODE="confirm"
case "$pick" in
  1|ask) MODE="ask" ;;
  2|read) MODE="read" ;;
  3|confirm|agent-confirm|"") MODE="agent"; EXEC_MODE="confirm" ;;
  4|auto|agent-auto) MODE="agent"; EXEC_MODE="auto" ;;
  5|dry|agent-dry) MODE="agent"; EXEC_MODE="dry-run" ;;
esac

echo ""
echo "Choose resolution (30 FPS aspect-exact capture — zero pillarboxing!):"
echo "  1) 500p (774x500)  - Fastest (~160 ms full / ~70 ms delta TTFT)"
echo "  2) 600p (928x600)  - Balanced (~240 ms full / ~90 ms delta TTFT) [default]"
echo "  3) 800p (1238x800) - Crispest (~350 ms full / ~110 ms delta TTFT)"
read -r -p "Resolution [1/2/3, default 2]: " rpick || rpick=2
W=928; H=600
if [[ "$rpick" == "1" ]]; then W=774; H=500; fi
if [[ "$rpick" == "3" ]]; then W=1238; H=800; fi

read -r -p "Reasoning effort [low/medium/high, default low]: " epick || epick=low
EFFORT="${epick:-low}"
MAX_TOK=512
[[ "$EFFORT" == "high" || "$EFFORT" == "xhigh" ]] && MAX_TOK=1536

"$PY" -u -m glimmer.client \
  --gpu-instance-id "$GID" \
  --pipeline "$PIPELINE" \
  --mode "$MODE" --exec-mode "$EXEC_MODE" \
  --width "$W" --height "$H" --fps 30 \
  --effort "$EFFORT" --max-tokens "$MAX_TOK" || true

echo ""
read -r -p "Stop and release Mumbai H100 $GID now to stop billing? [Y/n]: " stop_now || stop_now=Y
if [[ "${stop_now:-Y}" != "n" && "${stop_now:-Y}" != "N" ]]; then
  "$PY" -u -m glimmer.launch stop --name "$NAME" --gpu-instance-id "$GID"
else
  echo "Left running ($GID). Stop anytime with: $PY -m glimmer.launch stop --name $NAME"
fi
read -r -p "Press Return to close..." _
