"""Local child, user-run Lor SSH stdio, and an explicitly slow Lor VM exec baseline."""

import base64
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

from .codec import LENGTH, require

ROOT = Path(__file__).resolve().parent


class Link:
    def __init__(self, mode, vm=None):
        self.mode = mode
        self.vm = vm
        self.p = None

    def __enter__(self):
        if self.mode == "child":
            cmd = [sys.executable, "-u", "-m", "wire.receiver"]
        elif self.mode == "ssh":
            cmd = [
                "lor",
                "ssh",
                self.vm,
                "--",
                "cd /root/fivt && exec /usr/local/bin/python3 -u -m wire.receiver",
            ]
        elif self.mode == "exec":
            return self
        else:
            raise ValueError("unknown link")
        self.p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT.parent
        )
        return self

    def __exit__(self, *args):
        if self.p:
            try:
                self.p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
            self.p.stdout.close()

    def _exec(self, data):
        # Synthetic fixtures only: small packets travel inline in CLI commands, not for sensitive inputs.
        if len(data) <= 48000:
            arg = base64.b64encode(data).decode("ascii")
        else:
            with tempfile.NamedTemporaryFile() as f:
                f.write(data)
                f.flush()
                subprocess.run(
                    ["lor", "vm", "cp", f.name, self.vm + ":/root/fivt/in.packet"],
                    stdout=subprocess.DEVNULL,
                    check=True,
                    timeout=30,
                )
            arg = "-"
        cmd = f"cd /root/fivt && python3 wire/exec_client.py '{arg}'"
        p = subprocess.run(
            ["lor", "vm", "exec", "--vm-id", self.vm, "--command", cmd],
            stdout=subprocess.PIPE,
            check=True,
            timeout=20,
        )
        line = p.stdout.strip()
        require(line.startswith(b"FVT-ACK:"), "unexpected VM response")
        return base64.b64decode(line[8:], validate=True)

    def _read(self, size, deadline):
        fd = self.p.stdout.fileno()
        buf = bytearray()
        while len(buf) < size:
            if not select.select([fd], [], [], max(0, deadline - monotonic()))[0]:
                raise TimeoutError("response timed out")
            chunk = os.read(fd, size - len(buf))
            if not chunk:
                raise ConnectionError(f"{self.mode} closed; check the VM and SSH status")
            buf.extend(chunk)
        return bytes(buf)

    def send(self, data):
        require(self.mode != "exec", "persistent stream required")
        self.p.stdin.write(LENGTH.pack(len(data)))
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def receive(self):
        deadline = monotonic() + 30
        n = LENGTH.unpack(self._read(4, deadline))[0]
        require(0 < n <= 1024, "invalid reply size")
        return self._read(n, deadline)

    def call(self, data):
        if self.mode == "exec":
            return self._exec(data)
        self.send(data)
        return self.receive()

    def ping(self):
        t = monotonic()
        require(self.call(b"") == b"FVT1 ready", "no receiver")
        return (monotonic() - t) * 1000
