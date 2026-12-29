"""Unit tests for glimmer.isa (9-opcode RISC grammar, streaming parser, zoom & coordinate mapping)."""
import unittest

from glimmer.isa import (
    Action,
    LineStreamParser,
    ParseError,
    format_dry_run,
    map_norm_to_points,
    parse_line,
)


class TestISA(unittest.TestCase):
    def test_valid_opcodes(self):
        cases = [
            ("c 500 250", "c", {"x": 500, "y": 250, "button": "left", "clicks": 1, "mods": []}),
            ("c 0 1000 r", "c", {"x": 0, "y": 1000, "button": "right", "clicks": 1, "mods": []}),
            ("c 123 456 2", "c", {"x": 123, "y": 456, "button": "left", "clicks": 2, "mods": []}),
            ("t https://www.youtube.com/results?search_query=mkbhd", "t",
             {"text": "https://www.youtube.com/results?search_query=mkbhd"}),
            ("k cmd+l", "k", {"combo": "cmd+l", "keys": ["cmd", "l"], "mode": "tap", "hold_ms": 0}),
            ("k enter", "k", {"combo": "enter", "keys": ["enter"], "mode": "tap", "hold_ms": 0}),
            ("k cmd+shift+t", "k", {"combo": "cmd+shift+t", "keys": ["cmd", "shift", "t"], "mode": "tap", "hold_ms": 0}),
            ("s 500 500 -300", "s", {"x": 500, "y": 500, "dx": 0, "dy": -300}),
            ("d 100 200 800 900", "d", {"x1": 100, "y1": 200, "x2": 800, "y2": 900, "mods": []}),
            ("o Google Chrome", "o", {"target": "Google Chrome", "app": "Google Chrome", "kind": "app"}),
            ("z 200 100 600 400", "z", {"x1": 200, "y1": 100, "x2": 600, "y2": 400}),
            ("w 250", "wait", {"ms": 250, "settle": True}),
            ("done Opened YouTube search for MKBHD", "done", {"msg": "Opened YouTube search for MKBHD"}),
            ("fail Login required", "fail", {"msg": "Login required"}),
        ]
        for raw, exp_op, exp_args in cases:
            res = parse_line(raw)
            self.assertIsInstance(res, Action, f"Expected Action for {raw!r}, got {res}")
            self.assertEqual(res.op, exp_op)
            self.assertEqual(res.args, exp_args)

    def test_ignores_blank_and_fences(self):
        self.assertIsNone(parse_line(""))
        self.assertIsNone(parse_line("   "))
        self.assertIsNone(parse_line("```"))
        self.assertIsNone(parse_line("```text"))

    def test_rejects_bad_lines_fail_closed(self):
        bad = [
            "c 1001 500",
            "c -5 10",
            "c 100 200 bogus",
            "c 100",
            "t",
            "k cmd+notakey",
            "k bogus+a",
            "s 500 500 0",
            "z 500 500 400 600",
            "o Chrome; rm -rf /",
            "w 0",
            "w 99999",
            "Click the blue button",
            '{"type": "click", "x": 100, "y": 200}',
        ]
        for raw in bad:
            res = parse_line(raw)
            self.assertIsInstance(res, ParseError, f"Expected ParseError for {raw!r}, got {res}")

    def test_streaming_line_splitter_emits_immediately(self):
        p = LineStreamParser()
        # Partial tokens arrive mid-line — nothing emitted until newline
        self.assertEqual(p.feed("o Google "), [])
        out1 = p.feed("Chrome\nk cmd+")
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1[0].op, "o")
        self.assertEqual(out1[0].args["app"], "Google Chrome")

        out2 = p.feed("l\nt mkbhd\nk en")
        self.assertEqual([a.op for a in out2], ["k", "t"])
        self.assertEqual(out2[0].args["combo"], "cmd+l")
        self.assertEqual(out2[1].args["text"], "mkbhd")

        out3 = p.feed("ter")
        self.assertEqual(out3, [])
        out4 = p.flush()
        self.assertEqual(len(out4), 1)
        self.assertEqual(out4[0].op, "k")
        self.assertEqual(out4[0].args["combo"], "enter")

    def test_coordinate_mapping_and_zoom(self):
        # 1728x1117 MacBook Pro logical display points
        self.assertEqual(map_norm_to_points(0, 0, 1728, 1117), (0.0, 0.0))
        self.assertEqual(map_norm_to_points(1000, 1000, 1728, 1117), (1727.0, 1116.0))
        self.assertEqual(map_norm_to_points(500, 500, 1728, 1117), (863.5, 558.0))
        # Zoom box (200, 400)-(600, 800): center (500, 500) -> global (400, 600)
        px, py = map_norm_to_points(500, 500, 1728, 1117, zoom_box=(200, 400, 600, 800))
        self.assertEqual((px, py), map_norm_to_points(400, 600, 1728, 1117))
        act = parse_line("c 500 500")
        assert isinstance(act, Action)
        self.assertIn("863.5", format_dry_run(act, 1728, 1117))


if __name__ == "__main__":
    unittest.main()
