"""Bounded Mumbai spot H100 launcher for Muse Glimmer 1.5 (`muse-inference` + `glimmer.server`).

Works identically from Lor Computer or Ohm's MacBook Pro.
Commands:
  python3 -m glimmer.launch start [--name glimmer-1] [--minutes 30]
  python3 -m glimmer.launch status [--name glimmer-1]
  python3 -m glimmer.launch stop [--name glimmer-1]
  python3 -m glimmer.launch logs [--name glimmer-1]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tarfile
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "glimmer" / ".run"
CLUSTER = "gke-asia-south1-h100"
IMAGE = "docker.io/pytorch/pytorch@sha256:3878fcd85c416d8a837aca22f6b3382a4dd9e77111da4ad6d3612fc354912321"
EGRESS_HOSTS = [
    "huggingface.co",
    "*.hf.co",
    "*.gcp.cdn.hf.co",
    "*.aws.cdn.hf.co",
    "*.xethub.hf.co",
    "*.cdn.huggingface.co",
    "pypi.org",
    "files.pythonhosted.org",
]


def call(args: list[str], timeout: int = 120, retries: int = 1) -> dict:
    last_err = ""
    for attempt in range(max(1, retries)):
        try:
            proc = sp.run(args, capture_output=True, text=True, timeout=timeout)
        except sp.TimeoutExpired as exc:
            last_err = f"timeout after {timeout}s"
            if attempt + 1 < retries:
                time.sleep(3)
                continue
            raise RuntimeError(f"Command timed out: {' '.join(args[:5])}") from exc
        if proc.returncode == 0:
            return json.loads(proc.stdout)
        err = "\n".join(
            ln for ln in (proc.stderr or "").splitlines()
            if not ln.startswith("lor: running as your lor login")
        ).strip()
        last_err = err or proc.stdout[:300]
        transient = any(k in last_err.lower() for k in ("etimedout", "unavailable", "econnreset", "eof", "502", "503", "504", "timed out"))
        if transient and attempt + 1 < retries:
            time.sleep(3)
            continue
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(args[:5])} -> {last_err}")
    raise RuntimeError(f"Command failed: {' '.join(args[:5])} -> {last_err}")


def active_path(name: str) -> Path:
    return RUN / name / "active.json"


def build_bundle(run_dir: Path) -> tuple[Path, str]:
    tgz = run_dir / "glimmer_gpu.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        for rel in ("glimmer/__init__.py", "glimmer/wire.py", "glimmer/isa.py", "glimmer/server.py"):
            tf.add(ROOT / rel, arcname=rel)
    return tgz, hashlib.sha256(tgz.read_bytes()).hexdigest()


def cmd_start(name: str, minutes: int, variant: str, context: int) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,55}", name):
        raise ValueError("Instance name must be lowercase alphanumeric + hyphens")
    run_dir = RUN / name
    run_dir.mkdir(parents=True, exist_ok=True)
    af = active_path(name)
    if af.exists():
        cur = json.loads(af.read_text())
        gid = cur.get("gpu_instance_id")
        if gid:
            try:
                info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid])
                info = info.get("gpu_instance", info)
                if info.get("state", "").endswith("RUNNING"):
                    print(f"ALREADY_RUNNING gid={gid} expires={cur.get('expires_at')}", flush=True)
                    return
            except Exception:
                pass

    tgz, sha = build_bundle(run_dir)
    boot_script = f"""set -euo pipefail
umask 077
mkdir -p /tmp/glimmer/hf /tmp/glimmer/muse
cd /tmp/glimmer
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /tmp
for i in {{1..240}}; do test -e /tmp/glimmer_gpu.tgz && break; sleep 1; done
echo "{sha}  /tmp/glimmer_gpu.tgz" | sha256sum -c -
tar xzf /tmp/glimmer_gpu.tgz

export HF_HOME=/tmp/glimmer/hf
export MUSE_INFERENCE_HOME=/tmp/glimmer/muse
export XDG_CACHE_HOME=/tmp/glimmer/cache
export XDG_DATA_HOME=/tmp/glimmer/data
export PYTHONUNBUFFERED=1

python -m pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' >/tmp/constraints.txt || true
export PIP_CONSTRAINT=/tmp/constraints.txt

(
  set -euo pipefail
  python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --target /tmp/glimmer/.deps -q \
    muse-inference aiohttp lz4 xxhash pillow numpy
  export PYTHONPATH=/tmp/glimmer/.deps:/tmp/glimmer
  export PATH="/tmp/glimmer/.deps/bin:$PATH"
  echo "MUSE_INSTALLED $(python -m muse_inference --version 2>&1 || true)"

  python -m muse_inference pull glimmer_1_5 --variant {variant}
  echo "MUSE_PULLED {variant}"

  nohup python -u -m muse_inference serve \
    --host 127.0.0.1 --port 8000 \
    --context {context} --concurrency 2 --prefix-cache-entries 4 \
    >/tmp/glimmer/muse.log 2>&1 </dev/null &

  for i in $(seq 1 180); do
    if python -c "import urllib.request; open('/tmp/glimmer/models.json','wb').write(urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5).read())" 2>/dev/null; then
      echo "MUSE_SERVE_READY $(cat /tmp/glimmer/models.json)"
      break
    fi
    sleep 2
  done
  if ! test -s /tmp/glimmer/models.json; then
    echo "MUSE_SERVE_LOG_TAIL:"
    tail -n 40 /tmp/glimmer/muse.log || true
    exit 1
  fi

  nohup python -u -m glimmer.server \
    --host 127.0.0.1 --port 8001 --muse-url http://127.0.0.1:8000/v1 \
    >/tmp/glimmer/gateway.log 2>&1 </dev/null &

  for i in $(seq 1 30); do
    if python -c "import urllib.request; open('/tmp/glimmer/health.json','wb').write(urllib.request.urlopen('http://127.0.0.1:8001/healthz',timeout=5).read())" 2>/dev/null; then
      echo "GLIMMER_STACK_READY $(cat /tmp/glimmer/health.json)"
      touch /tmp/glimmer/ready
      break
    fi
    sleep 1
  done
  test -f /tmp/glimmer/ready
) || echo "GLIMMER_SETUP_FAILED"
exec sleep infinity
"""
    sp.run(["bash", "-n"], input=boot_script, text=True, check=True)
    (run_dir / "spec.json").write_text(
        json.dumps({"imageDigest": IMAGE, "command": ["bash", "-c", boot_script]})
    )
    limits = {"cpu": "6", "memory": "56Gi"}
    pod_cfg = {"spec": {"containers": [{"name": "ray-node", "resources": {"requests": limits, "limits": limits}}]}}
    (run_dir / "pod.json").write_text(json.dumps(pod_cfg))

    # Always start fresh when no running instance was found (never reuse expired timestamps/keys)
    req_file = run_dir / "request.key"
    exp_file = run_dir / "expires.txt"
    for stale in (af, req_file, exp_file):
        if stale.exists():
            stale.unlink()
    req_key = str(uuid.uuid4())
    expiry = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    req_file.write_text(req_key)
    exp_file.write_text(expiry)
    print(f"Starting Mumbai spot H100 '{name}' (expires {expiry}, $2/GPU-hr x8 = $16/hr whole-node)...", flush=True)
    args = [
        "lor", "compute", "instance", "create",
        "--cluster", CLUSTER,
        "--tier", "preemptible",
        "--name", name,
        "--expires-at", expiry,
        "--request-key", req_key,
        "--resources", json.dumps({
            "workers": 1,
            "accelerator": {"kind": "COMPUTE_ACCELERATOR_KIND_GPU", "model": "H100", "countPerWorker": 1},
        }),
        "--spec", "@" + str(run_dir / "spec.json"),
        "--pod-config", str(run_dir / "pod.json"),
    ]
    for host in EGRESS_HOSTS:
        args += ["--egress-allow", host]
    res = call(args, timeout=900)
    inst = res.get("gpu_instance", res)
    gid = inst["gpu_instance_id"]
    meta = {"name": name, "gpu_instance_id": gid, "expires_at": expiry, "variant": variant}
    af.write_text(json.dumps(meta, indent=2))
    for tmpf in (req_file, exp_file):
        if tmpf.exists():
            tmpf.unlink()
    print(f"CREATED gid={gid} expires={expiry}", flush=True)

    # Wait for RUNNING (with transient network retry)
    last = None
    for _ in range(150):
        info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid], retries=6)
        info = info.get("gpu_instance", info)
        st = info.get("state", "")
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

    # Upload bundle
    for attempt in range(4):
        if sp.call(["lor", "compute", "instance", "cp", str(tgz), f"{gid}:/tmp/glimmer_gpu.tgz"]) == 0:
            break
        time.sleep(3)
    else:
        raise RuntimeError("Bundle upload failed")
    print("BUNDLE_UPLOADED; installing muse-inference + pulling Muse Glimmer 1.5 INT4 Vision (~17 GB)...", flush=True)

    # Wait for GLIMMER_STACK_READY
    seen_lines = 0
    for _ in range(180):
        lp = sp.run(["lor", "compute", "logs", "--gpu-instance-id", gid], capture_output=True, timeout=40)
        if lp.returncode != 0:
            time.sleep(5)
            continue
        log_bytes = lp.stdout
        (run_dir / "boot.log").write_bytes(log_bytes)
        lines = log_bytes.decode(errors="replace").splitlines()
        if len(lines) > seen_lines:
            for ln in lines[seen_lines:]:
                if any(k in ln for k in ("MUSE_", "GLIMMER_", "NVIDIA", "Error", "ERROR", "Traceback", "%|")):
                    print("BOOT:", ln[:200], flush=True)
            seen_lines = len(lines)
        txt = "\n".join(lines)
        if "GLIMMER_STACK_READY" in txt:
            print(f"READY gid={gid} expires={expiry}", flush=True)
            return
        if "GLIMMER_SETUP_FAILED" in txt:
            print("\n".join(lines[-50:]), file=sys.stderr, flush=True)
            raise RuntimeError("Setup failed (instance still running for inspection/stop)")
        info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid], retries=6)
        info = info.get("gpu_instance", info)
        if info.get("state", "").endswith(("FAILED", "STOPPED", "EXPIRED", "TERMINATED", "CANCELLED")):
            print("\n".join(lines[-40:]), file=sys.stderr, flush=True)
            raise RuntimeError(f"Instance ended during setup: {info.get('state')}")
        time.sleep(5)
    raise TimeoutError("Timed out waiting for GLIMMER_STACK_READY")


def cmd_status(name: str) -> None:
    af = active_path(name)
    if not af.exists():
        print(json.dumps({"running": False, "name": name}))
        return
    meta = json.loads(af.read_text())
    gid = meta["gpu_instance_id"]
    info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid])
    info = info.get("gpu_instance", info)
    print(
        json.dumps(
            {
                "name": name,
                "gpu_instance_id": gid,
                "state": info.get("state"),
                "release_state": info.get("release_state"),
                "expires_at": meta.get("expires_at"),
                "running": info.get("state", "").endswith("RUNNING"),
            },
            indent=2,
        )
    )


def cmd_logs(name: str) -> None:
    af = active_path(name)
    if not af.exists():
        raise RuntimeError(f"No recorded instance for {name}")
    gid = json.loads(af.read_text())["gpu_instance_id"]
    print(sp.check_output(["lor", "compute", "logs", "--gpu-instance-id", gid], timeout=40).decode(errors="replace")[-4000:])
    for remote in ("/tmp/glimmer/muse.log", "/tmp/glimmer/gateway.log"):
        print(f"=== {remote} ===")
        r = sp.run(
            ["lor", "compute", "instance", "ssh", gid, "--", f"bash -c 'test -f {remote} && tail -n 30 {remote} || true'"],
            capture_output=True, text=True, timeout=30,
        )
        print(r.stdout)


def cmd_stop(name: str, gid_override: str = "") -> None:
    af = active_path(name)
    gid = gid_override
    if not gid:
        if not af.exists():
            print(f"No active record for {name}", flush=True)
            return
        gid = json.loads(af.read_text())["gpu_instance_id"]
    sp.call(["lor", "compute", "instance", "stop", "--request-key", str(uuid.uuid4()), "--gpu-instance-id", gid])
    for _ in range(30):
        info = call(["lor", "compute", "instance", "get", "--gpu-instance-id", gid])
        info = info.get("gpu_instance", info)
        st, rs = info.get("state"), info.get("release_state")
        print("STOP:", st, rs, flush=True)
        if rs == "COMPUTE_RELEASE_STATE_RELEASED":
            if af.exists():
                af.unlink()
            return
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "status", "stop", "logs"])
    ap.add_argument("--name", default="glimmer-live")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--variant", default="cuda-int4-text-vision")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--gpu-instance-id", default="")
    args = ap.parse_args()
    if args.cmd == "start":
        cmd_start(args.name, args.minutes, args.variant, args.context)
    elif args.cmd == "status":
        cmd_status(args.name)
    elif args.cmd == "logs":
        cmd_logs(args.name)
    else:
        cmd_stop(args.name, args.gpu_instance_id)


if __name__ == "__main__":
    main()
