"""Ordered, bounded-window streaming. Delta references may be in flight, never trusted on arrival."""

from collections import OrderedDict, deque
from time import monotonic

from .codec import ACK, RESYNC, VERIFY, Result, require
from .sender import Sender


class Upload:
    """Observation-only pipelining. Drain before an action barrier. Not for unordered datagrams."""

    def __init__(self, link, window=4, mode="move", tile=64):
        require(1 <= window <= 12, "bad window")
        self.link = link
        self.window = window
        self.mode = mode
        self.tile = tile
        self.sessions = OrderedDict()
        self.inflight = deque()
        self.rows = []
        self.recoveries = 0
        self.acked = 0

    def sender(self, surface):
        if surface not in self.sessions:
            if len(self.sessions) >= 4:
                self.sessions.popitem(last=False)
            self.sessions[surface] = Sender(self.mode, self.tile)
        self.sessions.move_to_end(surface)
        return self.sessions[surface]

    def _issue(self, surface, frame, kw, label):
        sender = self.sender(surface)
        p = sender.prepare(frame, VERIFY, **kw)
        self.link.send(p.data)
        # Sending permits speculative compression of descendants on an ordered channel,
        # not committing an ACK. Each immutable input is retained until confirmed.
        sender.ref = p.image
        sender.base = p.number
        sender.pending = None
        self.inflight.append((surface, sender, p, label))
        self.rows.append(
            {
                "label": label,
                "sid": sender.sid,
                "seq": p.number,
                "bytes": len(p.data) + 4,
                "kind": p.kind,
                "move": p.move,
                "submitted": monotonic(),
                "start": p.start,
            }
        )

    def put(self, surface, frame, label, **kw):
        while len(self.inflight) >= self.window:
            self._advance()
        self._issue(surface, frame, kw, label)

    def _advance(self, action_inflight=False):
        name, s, p, label = self.inflight.popleft()
        a = Result.parse(self.link.receive())
        t = monotonic()
        require(a.stream == s.sid and a.seq == p.number, "wrong ACK; close this stream")
        row = self.rows[-1 - len(self.inflight)]
        row["ack"] = t
        row["code"] = a.code
        if a.code == RESYNC:
            # No actions in this window. Drain untrusted responses, start a fresh epoch, and
            # send retained images in order. No speculative dependent action is ever replayed.
            redo = [(name, p.image, label)]
            while self.inflight:
                surface, _, other, tag = self.inflight.popleft()
                self.link.receive()
                redo.append((surface, other.image, tag))
            if action_inflight:
                # A model response may have been computed against a broken chain. Discard it.
                self.link.receive()
            self.recoveries += 1
            require(self.recoveries <= 4, "too many resyncs")
            self.sessions.clear()
            for key, image, tag in redo:
                self._issue(key, image, {"owned": True}, tag)
            return
        require(
            a.code == ACK and a.digest == p.digest and (a.x, a.y) == (-1, -1),
            "invalid ACK; close stream",
        )
        self.acked += 1
        row.update(
            decode_ms=a.decode_us / 1000,
            encode_and_write_ms=(row["submitted"] - p.start) * 1000,
            ack_ms=(t - p.start) * 1000,
        )

    def drain(self):
        while self.inflight:
            self._advance()

    def action_barrier(self, surface, image, *, overlap=False, max_age_ms=1000, owned=False):
        """One decision at a time; never release before checking every preceding ACK.

        On RESYNC discard the speculative suggestion, repair the observation chain
        and recompute from the same immutable snapshot. Never retry an external action.
        The caller must still validate the current native revision before applying it.
        """
        from .codec import ACT
        deadline=monotonic()+max_age_ms/1000
        if not overlap:
            self.drain()
        for _ in range(3):
            require(monotonic()<deadline,'expired before decision')
            sender=self.sender(surface)
            p=sender.prepare(image,ACT,owned=owned)
            image=p.image;owned=True
            self.link.send(p.data)
            generation=self.recoveries
            while self.inflight and generation==self.recoveries:
                self._advance(action_inflight=True)
            if generation!=self.recoveries:
                continue
            a=sender.acknowledge(self.link.receive())
            require(monotonic()<deadline,'expired decision')
            if a.code!=RESYNC:return a
        raise RuntimeError('action barrier resync failed')
