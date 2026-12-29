"""One VM control-plane RPC, only for generated fixtures. Not the fast transport."""

import base64
import socket
import struct
import sys
from pathlib import Path

if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "-":
        p = Path("/root/fivt/in.packet")
        packet = p.read_bytes()
        p.unlink()
    else:
        packet = base64.b64decode(arg, validate=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5)
        s.connect("/root/fivt/model.sock")
        s.sendall(struct.pack("!I", len(packet)) + packet)
        with s.makefile("rb") as f:
            (size,) = struct.unpack("!I", f.read(4))
            assert size <= 1024
            print("FVT-ACK:" + base64.b64encode(f.read(size)).decode("ascii"))
