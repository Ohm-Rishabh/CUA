#!/bin/bash
# Only --new creates a VM. The EXIT trap deletes only a VM created by this invocation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.lor/bin:$PATH"
py=${FIVT_PYTHON:-/opt/anaconda3/bin/python3}
"$py" -c 'import numpy, zstandard, xxhash, lz4.block, PIL'
if [[ ! -e wire/diff.dylib || wire/diff.cpp -nt wire/diff.dylib ]]; then wire/build.sh; fi
mkdir -p wire/results
if [[ ${1:-} == --new ]];then
  echo 'Creating a 2-vCPU, 4 GiB transport VM with 25 minute hard expiry. Deletes after test.'
  response=$(lor vm create --request-id "$(uuidgen)" --name "fivt-$(date +%s)" --cpu 2 --memory-gib 4 --disk-gib 10 --expires-at "$(date -u -v+25M +%Y-%m-%dT%H:%M:%SZ)" --image docker.io/library/python:3.12-slim --setup-script @wire/setup.sh)
  vm=$(printf "%s" "$response" | "$py" -c 'import json,sys;print(json.load(sys.stdin)["vm_id"])')
  trap 'lor vm delete --vm-id "$vm" >/dev/null || echo "Could not confirm deletion. Check lor vm get --vm-id $vm"' EXIT
  echo "Waiting for $vm..."
  for ((n=0;n<90;n++));do
    state=$(lor vm get --vm-id "$vm" | "$py" -c 'import json,sys;v=json.load(sys.stdin);print(v["state"],v.get("setup",{}).get("state"))')
    [[ $state == 'VM_STATE_RUNNING VM_SETUP_STATE_SUCCEEDED' ]] && break
    if [[ $state == *FAILED* || $state == *DELETED* ]];then echo "$state" >&2; exit 1;fi
    sleep 3
  done
  [[ $state == 'VM_STATE_RUNNING VM_SETUP_STATE_SUCCEEDED' ]] || { echo 'VM not ready';exit 1; }
  wire/deploy.sh "$vm"
elif [[ $# -eq 0 && -f wire/vm-id ]]; then
  vm=$(cat wire/vm-id)
  if ! lor vm get --vm-id "$vm" | "$py" -c 'import json,sys;sys.exit(json.load(sys.stdin)["state"]!="VM_STATE_RUNNING")'; then
    echo 'No running dedicated VM. Use remote.command --new only if you want to provision one.';exit 1
  fi
else
  echo 'Use remote.command --new to create a temporary VM, or run without arguments after wire/deploy.sh ID.';exit 1
fi
echo 'Only generated data and the private LOCAL TEST panel are sent. No global input.'
"$py" -u -m wire.loop --link ssh --vm "$vm" --rounds 20 --pings 12 --replay full --modes zstd delta move --out wire/results/ssh.json 2>&1 | tee wire/results/ssh.log
"$py" -u -m wire.bench --ssh --out wire/results/ssh-stream.json
