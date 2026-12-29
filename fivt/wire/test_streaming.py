import unittest
from collections import deque

import numpy as np

from .codec import CLICK, HEADER, KEY, Invalid
from .pipeline import Upload
from .receiver import Sessions
from .test_wire import image


class MemoryLink:
    def __init__(self, fail=None):
        self.service = Sessions()
        self.data = deque()
        self.fail = fail
        self.counter = 0
        self.sent = []

    def send(self, data):
        self.counter += 1
        if self.counter == self.fail:
            self.service = Sessions()
        self.sent.append(HEADER.unpack_from(data))
        self.data.append(self.service.reply(data))

    def receive(self):
        return self.data.popleft()

    def call(self, data):
        self.send(data)
        return self.receive()


class Streaming(unittest.TestCase):
    def test_restart_in_flight(self):
        for size in [1, 2, 4, 8]:
            for fault in (2, 3, 7, 13, 26):
                link = MemoryLink(fault)
                s = Upload(link, size)
                a = image()
                for i in range(26):
                    a[i, i] ^= 1
                    s.put("app", a, i)
                    self.assertLessEqual(len(s.inflight), size)
                s.drain()
                self.assertEqual(s.acked, 26)
                self.assertEqual(s.recoveries, 1)
                self.assertTrue(
                    np.array_equal(link.service.sessions[s.sender("app").sid].cache.canvas, a)
                )

    def test_rollback_before_action(self):
        link = MemoryLink(4)
        s = Upload(link)
        a = image()
        for i in range(5):
            s.put("A", a, i)
        response = s.action_barrier("A", a)
        self.assertEqual((response.code, response.x, response.y), (CLICK, 130, 85))
        self.assertEqual(s.acked, 5)
        self.assertEqual(sum(h[3] for h in link.sent), 1)

    def test_duplicate_reply(self):
        link = MemoryLink()
        s = Upload(link)
        a = image()
        s.put("x", a, 1)
        s.put("x", a, 2)
        link.data[-1] = link.data[0]
        with self.assertRaises(Invalid):
            s.drain()

    def test_rolling_surfaces(self):
        link = MemoryLink()
        s = Upload(link)
        a = image()
        b = a.copy()
        b[5, 5] = 100
        for i in range(6):
            s.put("A", a, i)
            s.put("B", b, i)
        s.drain()
        self.assertEqual(s.acked, 12)
        self.assertEqual(sum(h[1] == KEY for h in link.sent), 2)
        for j in range(8):
            s.put(j, a, j)
        s.drain()
        self.assertLessEqual(len(link.service.sessions), 4)
        self.assertLessEqual(len(s.sessions), 4)

    def test_dependent_packet_failure(self):
        link = MemoryLink()
        s = Upload(link, 4)
        a = image()
        s.put("x", a, 1)
        link.service.sessions[s.sender("x").sid].cache.canvas[0, 0] ^= 1
        for i in range(6):
            s.put("x", a, i + 2)
        s.drain()
        self.assertEqual(s.recoveries, 1)
        self.assertEqual(s.acked, 7)


if __name__ == "__main__":
    unittest.main()
