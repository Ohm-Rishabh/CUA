#!/bin/bash
# Usage: wire/deploy.sh VM_ID. Deploy only the receiver and tiny model to a dedicated scratch VM.
set -euo pipefail
cd "$(dirname "$0")/.."
vm=${1:?pass a dedicated Lor VM UUID}
archive=$(mktemp); trap 'rm -f "$archive"' EXIT
COPYFILE_DISABLE=1 tar czf "$archive" wire/{codec,receiver,exec_client,policy,audit}.py wire/requirements.txt
lor vm cp "$archive" "$vm:/root/fivt.tgz"
lor vm exec --vm-id "$vm" --command 'set -eu; mkdir -p /root/fivt; cd /root/fivt; tar xzf /root/fivt.tgz; python3 -c "from wire.receiver import Sessions; assert Sessions().reply(b\"\")==b\"FVT1 ready\""; if ! test -S model.sock; then nohup python3 -u -m wire.receiver --socket /root/fivt/model.sock >receiver.log 2>&1 </dev/null & echo $! > receiver.pid; fi'
lor vm exec --vm-id "$vm" --command 'cd /root/fivt; python3 wire/exec_client.py ""; sha256sum wire/*.py'
printf '%s\n' "$vm" > wire/vm-id
