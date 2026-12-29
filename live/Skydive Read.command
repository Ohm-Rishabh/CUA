#!/bin/bash
set -eu
cd "$HOME/skydive-bench"
export PATH="$HOME/.lor/runtime/current/bin:$HOME/.lor/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
unset PYTHONHOME PYTHONPATH

GID="${1:-d0c628e4-a006-42f8-bc2c-567ff42c2362}"

# Ensure lor CLI is signed in for this Terminal session
if ! lor compute instance get --gpu-instance-id "$GID" >/dev/null 2>&1; then
  echo "Signing in to Lor CLI (one-time browser login for your Terminal)..."
  lor login
fi

/opt/anaconda3/bin/python3 -u -m live.read_screen \
  --gpu-instance-id "$GID" \
  --width 560 --height 364 --fps 15 --max-tokens 24 || {
  echo ""
  read -r -p "Press Return to close..." _
  exit 1
}
