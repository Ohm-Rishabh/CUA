"""Model endpoint. Persistent stdio over private SSH, or a local-only socket for VM exec tests."""

import argparse
import os
import socket
import sys
from collections import OrderedDict
from dataclasses import replace

from .codec import HEADER, LENGTH, MAX_FRAME, Invalid, Receiver
from .policy import decide


def infer(obs):
    # Swap only this adapter. obs.pixels is a verified, borrowed HWC BGRA8 array.
    # e.g. an RGB model can use np.ascontiguousarray(obs.pixels[:,:,2::-1]).
    return decide(obs.pixels)


class Sessions:
    def __init__(self, model=infer):
        self.sessions = OrderedDict()
        self.model = model
        self.last_model_frame = None

    def predict(self, obs):
        # Delta damage is valid only relative to the model's previous observation,
        # not an older reference or an intervening verification-only upload.
        if self.last_model_frame != (obs.stream, obs.seq - 1):
            h, w = obs.pixels.shape[:2]
            obs = replace(obs, damage=((0, 0, w, h),))
        self.last_model_frame = None
        answer = self.model(obs)
        self.last_model_frame = (obs.stream, obs.seq)
        return answer

    def reply(self, packet):
        if not packet:
            return b"FVT1 ready"
        if len(packet) < HEADER.size:
            raise Invalid("short header")
        sid = HEADER.unpack_from(packet)[5]
        if sid not in self.sessions:
            if len(self.sessions) >= 4:
                self.sessions.popitem(last=False)
            self.sessions[sid] = Receiver(self.predict)
        self.sessions.move_to_end(sid)
        return self.sessions[sid].handle(packet).pack()


def serve(reader, writer, sessions, single=False):
    while True:
        head = reader.read(4)
        if not head:
            return
        if len(head) != 4:
            raise Invalid("short prefix")
        size = LENGTH.unpack(head)[0]
        if size > MAX_FRAME:
            raise Invalid("oversize")
        packet = reader.read(size)
        if len(packet) != size:
            raise Invalid("truncated transfer")
        response = sessions.reply(packet)
        writer.write(LENGTH.pack(len(response)) + response)
        writer.flush()
        if single:
            return


def local_socket(path):
    # VM exec can invoke a short-lived client without granting public network access.
    os.umask(0o077)
    sessions = Sessions()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(path)
        sock.listen(1)
        try:
            while True:
                conn, _ = sock.accept()
                with conn, conn.makefile("rb") as r, conn.makefile("wb") as w:
                    try:
                        serve(r, w, sessions, single=True)
                    except (Invalid, OSError):
                        continue
        finally:
            os.unlink(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--socket")
    a = p.parse_args()
    if a.socket:
        local_socket(a.socket)
    else:
        serve(sys.stdin.buffer, sys.stdout.buffer, Sessions())
