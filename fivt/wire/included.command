#!/bin/bash
# No VM creation or public listener. Run in the user's own Mac Terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.lor/bin:$PATH"
py=${FIVT_PYTHON:-/opt/anaconda3/bin/python3}
if [[ ! -e wire/diff.dylib || wire/diff.cpp -nt wire/diff.dylib ]]; then wire/build.sh; fi
mkdir -p wire/results
echo 'Uses one Lor SSH session to the included Lor Computer. Generated data only. No new VM.'
"$py" -u -m wire.included "$@" 2>&1 | tee wire/results/included-launch.log
