"""Bounded Mumbai H100 spot launcher + keyed HTTPS endpoint for live Sage-Interaction."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tarfile
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "live" / ".run"
CLUSTER = "gke-asia-south1-h100"
IMAGE = "docker.io/pytorch/pytorch@sha256:3878fcd85c416d8a837aca22f6b3382a4dd9e77111da4ad6d3612fc354912321"
ALLOW_IPS = [ip.strip() for ip in os.environ.get("SKYDIVE_ALLOW_IPS", "").split(",") if ip.strip()]


def call(args: list[str], timeout: int = 120) -> dict:
    return json.loads(sp.check_output(args, timeout=timeout))


def build_bundles(run_dir: Path) -> tuple[Path, str, Path, str]:
    boot_tgz = run_dir / "boot.tgz"
    with boot_tgz.open("wb") as out:
        sp.run(["bash", str(ROOT / "gpu/full/bundle.sh")], stdout=out, check=True, cwd=str(ROOT))
    boot_sha = hashlib.sha256(boot_tgz.read_bytes()).hexdigest()

    live_tgz = run_dir / "live_gpu.tgz"
    with tarfile.open(live_tgz, "w:gz") as tf:
        for rel in [
            "live/__init__.py",
            "live/wire.py",
            "live/sage_engine.py",
            "live/server.py",
            "gpu/vision.py",
            "fivt/encoder/reference.py",
        ]:
            tf.add(ROOT / rel, arcname=rel)
    live_sha = hashlib.sha256(live_tgz.read_bytes()).hexdigest()
    return boot_tgz, boot_sha, live_tgz, live_sha


def cmd_start(name: str, minutes: int) -> None:
    run_dir = RUN / name
    run_dir.mkdir(parents=True, exist_ok=True)
    id_file = run_dir / "id"
    if id_file.exists():
        raise RuntimeError(f"Instance already recorded at {id_file}; use status/serve/release.")

    boot_tgz, boot_sha, live_tgz, live_sha = build_bundles(run_dir)
    boot_script = f"""set -euo pipefail
umask 077
mkdir -p /tmp/fivt; cd /tmp/fivt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for i in {{1..240}}; do test -e /tmp/boot.tgz && test -e /tmp/live_gpu.tgz && break; sleep 1; done
echo "{boot_sha}  /tmp/boot.tgz" | sha256sum -c -
echo "{live_sha}  /tmp/live_gpu.tgz" | sha256sum -c -
tar xzf /tmp/boot.tgz
tar xzf /tmp/live_gpu.tgz
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' >/tmp/constraints.txt
export PIP_CONSTRAINT=/tmp/constraints.txt
bash gpu/full/setup.sh
python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --target .full-deps -q aiohttp lz4 xxhash
export PYTHONPATH=/tmp/fivt/.full-deps:/tmp/fivt HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_FLAGOS=0
python -c 'import torch, aiohttp, lz4.block, xxhash; assert torch.cuda.is_available()'
echo SKYDIVE_BOOT_READY
touch /tmp/fivt/ready
nohup python -u -m live.server --host 0.0.0.0 --port 8000 --width 560 --height 364 --max-gen 32 >/tmp/fivt/server.log 2>&1 </dev/null &
exec sleep infinity
"""
    sp.run(["bash", "-n"], input=boot_script, text=True, check=True)
    (run_dir / "spec.json").write_text(
        json.dumps({"imageDigest": IMAGE, "command": ["bash", "-c", boot_script]})
    )
    limits = {"cpu": "6", "memory": "56Gi"}
    pod_cfg = {"spec": {"containers": [{"name": "ray-node", "resources": {"requests": limits, "limits": limits}}]}}
    (run_dir / "pod.json").write_text(json.dumps(pod_cfg))

    expiry = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    req_key = str(uuid.uuid4())
    args = [
        "lor", "compute", "instance", "create",
        "--cluster", CLUSTER,
        "--tier", "preemptible",
        "--name", name,
        "--expires-at", expiry,
        "--request-key", req_key,
        "--resources", json.dumps({"workers": 1, "accelerator": {"kind": "COMPUTE_ACCELERATOR_KIND_GPU", "model": "H100", "countPerWorker": 1}}),
        "--spec", "@" + str(run_dir / "spec.json"),
        "--pod-config", str(run_dir / "pod.json"),
    ]
    for host in ["huggingface.co", "*.gcp.cdn.hf.co", "*.aws.cdn.hf.co", "*.xethub.hf.co", "*.cdn.huggingface.co"]:
        args += ["--egress-allow", host]
    res = call(args, timeout=180)
    (run_dir / "create.json").write_text(json.dumps(res, indent=2))
    inst = res.get("gpu_instance", res)
    gid = inst["gpu_instance_id"]
    id_file.write_text(gid)
    print(f"CREATED {gid} expires={expiry}", flush=True)

    # Wait for RUNNING
    last = None
    for _ in range(150):
        info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid])
        info = info.get("gpu_instance", info)
        st = info["state"]
        cur = (st, info.get("launch_phase"), info.get("pending_reason"))
        if cur != last:
            print("STATE", cur, flush=True)
            last = cur
        if st.endswith("RUNNING"):
            break
        if st.endswith(("STOPPED", "FAILED", "EXPIRED", "TERMINATED", "CANCELLED")):
            raise RuntimeError(f"Instance ended prematurely: {st}")
        time.sleep(5)
    else:
        raise TimeoutError("Timed out waiting for RUNNING")

    # Upload bundles
    for local_p, remote_p in [(boot_tgz, "/tmp/boot.tgz"), (live_tgz, "/tmp/live_gpu.tgz")]:
        for attempt in range(4):
            if sp.call(["lor", "compute", "instance", "cp", str(local_p), f"{gid}:{remote_p}"]) == 0:
                break
            time.sleep(3)
        else:
            raise RuntimeError(f"Upload failed: {local_p}")
    print("BUNDLES_UPLOADED", flush=True)

    # Wait for SKYDIVE_SERVER_READY in /tmp/fivt/server.log
    for _ in range(90):
        res_p = sp.run(
            ["lor", "compute", "instance", "ssh", gid, "--", "bash -c 'test -f /tmp/fivt/server.log && tail -n 40 /tmp/fivt/server.log || true'"],
            capture_output=True, text=True, timeout=40,
        )
        txt = res_p.stdout or ""
        if "SKYDIVE_SERVER_READY" in txt:
            (run_dir / "server.log").write_text(txt)
            for line in txt.splitlines()[-15:]:
                print("SRV:", line, flush=True)
            print(f"READY_FOR_BENCH gid={gid}", flush=True)
            return
        if "Traceback (most recent call last)" in txt:
            (run_dir / "server.log").write_text(txt)
            print(txt[-2500:], file=sys.stderr, flush=True)
            raise RuntimeError("Server startup traceback (instance still running for fast fix)")
        time.sleep(5)
    raise TimeoutError("Timed out waiting for SKYDIVE_SERVER_READY")


def cmd_release(name: str) -> None:
    run_dir = RUN / name
    ep_file = run_dir / "endpoint.json"
    if ep_file.exists():
        ep = json.loads(ep_file.read_text())
        ep_id = ep.get("endpoint_id") or (ep.get("endpoint") or {}).get("endpoint_id")
        if ep_id:
            sp.call(["lor", "compute", "endpoint", "revoke", "--endpoint-id", ep_id])
    id_file = run_dir / "id"
    if id_file.exists():
        gid = id_file.read_text().strip()
        sp.call(["lor", "compute", "instance", "stop", "--request-key", str(uuid.uuid4()), "--gpu-instance-id", gid])
        for _ in range(30):
            info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid])
            info = info.get("gpu_instance", info)
            rs = info.get("release_state", "")
            print("RELEASE", info.get("state"), rs, flush=True)
            if rs == "COMPUTE_RELEASE_STATE_RELEASED":
                break
            time.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "release"])
    ap.add_argument("--name", default="skydive-fast-1")
    ap.add_argument("--minutes", type=int, default=25)
    args = ap.parse_args()
    if args.cmd == "start":
        cmd_start(args.name, args.minutes)
    else:
        cmd_release(args.name)


if __name__ == "__main__":
    main()
