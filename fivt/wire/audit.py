"""Decode a length-prefixed replay on the VM. Independent SHA-256 on every model input."""

import hashlib
import json
import sys
from time import perf_counter_ns as clock

from .codec import ABSTAIN, CLICK, LENGTH, MAX_FRAME, Receiver, require
from .receiver import infer


def process(f):
    hashes = []
    rows = []
    seen = {}

    def model(obs):
        t = clock()
        hashes.append(hashlib.sha256(obs.pixels).hexdigest())
        dt = clock() - t
        start = clock()
        action = infer(obs)
        cost = clock() - start
        seen[obs.stream, obs.seq] = (cost / 1e6, dt / 1e6)
        return action

    workers = {}
    while buf := f.read(4):
        require(len(buf) == 4, "bad prefix")
        n = LENGTH.unpack(buf)[0]
        require(0 < n <= MAX_FRAME, "bad packet length")
        packet = f.read(n)
        require(len(packet) == n, "missing packet")
        from .codec import HEADER

        sid = HEADER.unpack_from(packet)[5]
        require(sid in workers or len(workers) < 4, "too many streams")
        if sid not in workers:
            workers[sid] = Receiver(model)
        ack = workers[sid].handle(packet)
        require(ack.code in (ABSTAIN, CLICK), "unverified state")
        cost, audit = seen.pop((sid, ack.seq))
        rows.append(
            {
                "seq": ack.seq,
                "code": ack.code,
                "ms_decode": ack.decode_us / 1e3,
                "ms_model": cost,
                "ms_audit": audit,
            }
        )
    return {"rows": rows, "sha256": hashes}


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        print(json.dumps(process(f)))
