"""RISC-v2 14-Opcode Dual-Plane Computer-Use ISA, streaming line parser, and 0..1000 coordinate mapper.

4 Orthogonal Planes (one opcode per line, zero JSON bloat, stream-and-execute on '\\n'):
  Plane 1 — Complete Human Input (8 opcodes):
    m X Y                       hover / move cursor without clicking
    c X Y [l|r|m] [1|2|3] [M]   click (also accepts short forms: c X Y, c X Y r, c X Y 2)
    d X1 Y1 X2 Y2 [M]           drag with optional modifier combo (e.g. opt)
    s X Y DX DY                 2D scroll (also accepts 1D short form: s X Y DY)
    t TEXT                      type literal text (fast CGEvent / clipboard-safe paste)
    k COMBO [down|up|MS]        key/shortcut tap, hold, or release (k cmd+l, k space down, k space 500)
    o TARGET                    open/focus macOS app or URL via NSWorkspace
    clip get | clip set TEXT    lossless clipboard read/write

  Plane 2 — Programmatic OS / Shell (1 opcode):
    sh CMD                      bounded local shell/Python command (risk-gated)

  Plane 3 — Pull-On-Demand High-Precision Sensing (2 opcodes):
    z X1 Y1 X2 Y2               native-Retina foveated zoom crop
    ax [X Y | QUERY]            targeted Accessibility micro-probe (~10 elements)

  Plane 4 — Flow Control & Adaptive Reasoning (3 opcodes):
    w MS | wait [MS]            event-driven visual settle wait (MS = max timeout)
    think                       escalate ONLY next turn to higher reasoning effort
    done [MSG] | fail [MSG] | ask MSG
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

NORM_MAX = 1000

VALID_MODIFIERS = frozenset({"cmd", "command", "ctrl", "control", "alt", "opt", "option", "shift", "fn"})
VALID_KEYS = frozenset(
    {
        "enter", "return", "tab", "esc", "escape", "space", "backspace", "delete",
        "up", "down", "left", "right", "home", "end", "pageup", "pagedown",
        *(f"f{i}" for i in range(1, 13)),
        *(chr(c) for c in range(ord("a"), ord("z") + 1)),
        *(str(d) for d in range(10)),
        "-", "=", "[", "]", "\\", ";", "'", ",", ".", "/", "`",
    }
)
VALID_BUTTONS = {"l": "left", "left": "left", "r": "right", "right": "right", "m": "middle", "middle": "middle"}

AGENT_SYSTEM_PROMPT = """\
You are a real-time macOS computer-use controller. Output ONLY valid RISC-v2 action lines — NO prose, NO markdown fences, NO explanations.

Coordinates use a 0..1000 normalized integer grid: (0,0) = top-left, (1000,1000) = bottom-right of the visible image.

Opcodes (one per line):
m X Y                       smoothly glide/hover cursor to (X,Y) without clicking
n DX DY                     relative micro-nudge cursor by signed (DX,DY) in 0..1000 (-500..+500)
c X Y [l|r|m] [1|2|3] [M]   smoothly glide & click (short forms: c X Y, c X Y r, c X Y 2; optional modifier M like cmd, shift)
d X1 Y1 X2 Y2 [M]           drag from (X1,Y1) to (X2,Y2) with optional modifier M
s X Y DX DY                 2D scroll at (X,Y) (or s X Y DY; negative DY=down, positive=up)
t TEXT                      type short literal text (use \\n for newlines on one line)
write X Y TEXT              ATOMICALLY click (X,Y) + focus + paste rich formatted text (Markdown **bold**, - bullets, \\n\\n paragraphs; use `write - - TEXT` if editor is already focused!)
k COMBO [down|up|MS]        key/shortcut tap, hold, or release (enter, tab, esc, cmd+l, cmd+t, cmd+c, cmd+v)
o TARGET                    open/focus macOS app or URL (o Google Chrome, o https://...)
clip get | clip set TEXT    read or write macOS clipboard losslessly
sh CMD                      run a bounded local shell command (files, git, python, code, data — faster than GUI!)
z X1 Y1 X2 Y2               request a sharp Retina zoom crop of box (X1,Y1)-(X2,Y2) next turn
ax [X Y | QUERY]            probe clickable Accessibility controls near (X,Y) or matching QUERY
note TEXT                   pin a short fact (<=80 chars) to bounded working memory across tabs/apps
wait [MS]                   wait for screen to settle (optional max MS, 1..10000; alias: w MS)
think                       escalate next turn to deeper reasoning
done [MSG]                  task complete
fail [MSG]                  task blocked/infeasible
ask MSG                     ask user for login/2FA/preference

Rules:
- Your VERY FIRST token of final output MUST be a valid opcode (e.g. o, c, write, t, k, s, sh, done). NEVER output commentary, narration, or status sentences before or after opcodes.
- IGNORE the Skydive Terminal prompt itself — it is only the controller showing your task. Never press Enter in Terminal to submit the user's task; immediately act on the goal (e.g. use `o https://mail.google.com` to open a website directly in one step, or `o Google Chrome` to focus Chrome).
- For composing email replies, drafts, notes, messages, or formatted text, ALWAYS use `write X Y TEXT` (or `write - - TEXT` if the compose box is already focused) in ONE atomic step instead of clicking an empty text box alone!
- Do NOT emit redundant `wait` lines after `c` or `o` unless a page is visibly still showing a loading spinner — the harness automatically waits for the screen to settle.
- Use `sh CMD` (keep commands short & print only the exact needed output) for files, coding, git, CSV/PDF/JSON, or CLI work; use GUI opcodes for visual apps/browsers.
- Batch deterministic consecutive steps in one turn (e.g. o Google Chrome / k cmd+l / t URL / k enter).
- Stop batching at every observation boundary where the next click depends on a page/dialog not yet visible.
- Each turn sees ONLY the current screen plus short recent receipts. When reading a code, time, URL, or value on one tab/app that you need on another, pin it with `note VALUE` (or `clip set VALUE`) BEFORE switching tabs/apps!
- If the user declines/blocks a risky action (`blocked`), NEVER retry it or work around it via another app/Terminal — immediately emit `fail` or `ask`.
- Never guess tiny or occluded targets; use `z` or `ax` when needed. Output ONLY opcode lines.
"""


@dataclass(frozen=True)
class Action:
    op: str
    raw: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "raw": self.raw, "args": self.args}


@dataclass(frozen=True)
class ParseError:
    raw: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"raw": self.raw, "reason": self.reason}


def _parse_coord(tok: str, name: str) -> int:
    if not re.fullmatch(r"\d{1,4}", tok):
        raise ValueError(f"invalid {name} coordinate {tok!r}")
    val = int(tok)
    if not (0 <= val <= NORM_MAX):
        raise ValueError(f"{name}={val} out of 0..{NORM_MAX}")
    return val


def _parse_mods(mod_str: str) -> list[str]:
    parts = [p.strip().lower() for p in mod_str.split("+") if p.strip()]
    if not parts or len(parts) > 4:
        raise ValueError(f"invalid modifiers {mod_str!r}")
    for m in parts:
        if m not in VALID_MODIFIERS:
            raise ValueError(f"invalid modifier {m!r}")
    return parts


def _parse_key_combo(combo: str) -> list[str]:
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts or len(parts) > 4:
        raise ValueError(f"invalid key combo {combo!r}")
    for mod in parts[:-1]:
        if mod not in VALID_MODIFIERS:
            raise ValueError(f"invalid modifier {mod!r} in {combo!r}")
    key = parts[-1]
    if key not in VALID_KEYS and key not in VALID_MODIFIERS:
        raise ValueError(f"invalid key {key!r} in {combo!r}")
    return parts


def _parse_scroll_int(tok: str, name: str) -> int:
    if not re.fullmatch(r"-?\d{1,4}", tok):
        raise ValueError(f"invalid scroll {name} {tok!r}")
    val = int(tok)
    if not (-2000 <= val <= 2000):
        raise ValueError(f"scroll {name}={val} out of -2000..2000")
    return val


def parse_line(raw: str) -> Action | ParseError | None:
    """Parse one RISC-v2 opcode line. Returns None for blank lines or markdown fences."""
    s = raw.strip()
    if not s or s.startswith("```"):
        return None
    # Strip occasional Muse Spark Open commentary->recipient transition leak (e.g. "...assistant to=ax 500 460")
    if "assistant to=" in s:
        s = s.split("assistant to=", 1)[1].strip()
        if not s:
            return None
    parts = s.split(None, 1)
    op = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""

    try:
        if op == "m":
            toks = rest.split()
            if len(toks) != 2:
                raise ValueError("m requires X Y")
            return Action("m", s, {"x": _parse_coord(toks[0], "x"), "y": _parse_coord(toks[1], "y")})

        if op == "n":
            toks = rest.split()
            if len(toks) != 2:
                raise ValueError("n requires signed DX DY (-500..500)")
            if not (re.fullmatch(r"[+-]?\d{1,3}", toks[0]) and re.fullmatch(r"[+-]?\d{1,3}", toks[1])):
                raise ValueError(f"invalid nudge delta {rest!r}")
            dx, dy = int(toks[0]), int(toks[1])
            if not (-500 <= dx <= 500 and -500 <= dy <= 500) or (dx == 0 and dy == 0):
                raise ValueError(f"nudge ({dx},{dy}) must be non-zero in -500..500")
            return Action("n", s, {"dx": dx, "dy": dy})

        if op == "c":
            toks = rest.split()
            if not (2 <= len(toks) <= 5):
                raise ValueError("c requires X Y [l|r|m] [1|2|3] [mods]")
            x = _parse_coord(toks[0], "x")
            y = _parse_coord(toks[1], "y")
            button = "left"
            clicks = 1
            mods: list[str] = []
            for tok in toks[2:]:
                tl = tok.lower()
                if tl in VALID_BUTTONS:
                    button = VALID_BUTTONS[tl]
                elif tl in ("1", "2", "3"):
                    clicks = int(tl)
                else:
                    mods = _parse_mods(tl)
            return Action("c", s, {"x": x, "y": y, "button": button, "clicks": clicks, "mods": mods})

        if op == "d":
            toks = rest.split()
            if len(toks) not in (4, 5):
                raise ValueError("d requires X1 Y1 X2 Y2 [mods]")
            mods = _parse_mods(toks[4]) if len(toks) == 5 else []
            return Action(
                "d",
                s,
                {
                    "x1": _parse_coord(toks[0], "x1"),
                    "y1": _parse_coord(toks[1], "y1"),
                    "x2": _parse_coord(toks[2], "x2"),
                    "y2": _parse_coord(toks[3], "y2"),
                    "mods": mods,
                },
            )

        if op == "s":
            toks = rest.split()
            if len(toks) == 3:
                x, y = _parse_coord(toks[0], "x"), _parse_coord(toks[1], "y")
                dx, dy = 0, _parse_scroll_int(toks[2], "dy")
            elif len(toks) == 4:
                x, y = _parse_coord(toks[0], "x"), _parse_coord(toks[1], "y")
                dx, dy = _parse_scroll_int(toks[2], "dx"), _parse_scroll_int(toks[3], "dy")
            else:
                raise ValueError("s requires X Y DY or X Y DX DY")
            if dx == 0 and dy == 0:
                raise ValueError("scroll dx and dy cannot both be 0")
            return Action("s", s, {"x": x, "y": y, "dx": dx, "dy": dy})

        if op == "t":
            if not rest:
                raise ValueError("t requires non-empty text")
            return Action("t", s, {"text": rest.replace("\\n", "\n")})

        if op in ("write", "draft"):
            toks = rest.split(None, 2)
            if len(toks) < 3:
                raise ValueError("write requires X Y TEXT (or - - TEXT if already focused)")
            x_tok, y_tok, text_raw = toks[0], toks[1], toks[2]
            if x_tok == "-" and y_tok == "-":
                x_val, y_val = None, None
            else:
                x_val = _parse_coord(x_tok, "x")
                y_val = _parse_coord(y_tok, "y")
            if not text_raw.strip():
                raise ValueError("write requires non-empty TEXT")
            return Action("write", s, {"x": x_val, "y": y_val, "text": text_raw.replace("\\n", "\n")})

        if op == "k":
            toks = rest.split()
            if len(toks) not in (1, 2):
                raise ValueError("k requires COMBO [down|up|MS]")
            keys = _parse_key_combo(toks[0])
            mode = "tap"
            hold_ms = 0
            if len(toks) == 2:
                arg = toks[1].lower()
                if arg in ("down", "up"):
                    mode = arg
                elif re.fullmatch(r"\d{1,5}", arg) and 1 <= int(arg) <= 10000:
                    mode = "hold"
                    hold_ms = int(arg)
                else:
                    raise ValueError(f"k second arg must be down, up, or MS (1..10000), got {arg!r}")
            return Action("k", s, {"combo": "+".join(keys), "keys": keys, "mode": mode, "hold_ms": hold_ms})

        if op == "o":
            target = rest.strip()
            if not target or len(target) > 512 or any(ch in target for ch in ";|`$\n\r"):
                raise ValueError(f"invalid open target {target!r}")
            kind = "url" if re.match(r"^https?://", target, re.I) else "app"
            return Action("o", s, {"target": target, "app": target, "kind": kind})

        if op == "clip":
            toks = rest.split(None, 1)
            if not toks:
                raise ValueError("clip requires 'get' or 'set TEXT'")
            sub = toks[0].lower()
            if sub == "get" and len(toks) == 1:
                return Action("clip", s, {"action": "get"})
            if sub == "set" and len(toks) == 2 and toks[1]:
                return Action("clip", s, {"action": "set", "text": toks[1]})
            raise ValueError("clip requires 'get' or 'set TEXT'")

        if op == "sh":
            cmd = rest.strip()
            if not cmd or len(cmd) > 1024:
                raise ValueError("sh requires non-empty command (<=1024 chars)")
            return Action("sh", s, {"cmd": cmd})

        if op == "z":
            toks = rest.split()
            if len(toks) != 4:
                raise ValueError("z requires X1 Y1 X2 Y2")
            x1, y1 = _parse_coord(toks[0], "x1"), _parse_coord(toks[1], "y1")
            x2, y2 = _parse_coord(toks[2], "x2"), _parse_coord(toks[3], "y2")
            if not (x1 < x2 and y1 < y2):
                raise ValueError(f"z box must have x1<x2 and y1<y2, got ({x1},{y1})-({x2},{y2})")
            return Action("z", s, {"x1": x1, "y1": y1, "x2": x2, "y2": y2})

        if op == "ax":
            toks = rest.split()
            if not toks:
                return Action("ax", s, {"mode": "focused"})
            if len(toks) == 2 and re.fullmatch(r"\d{1,4}", toks[0]) and re.fullmatch(r"\d{1,4}", toks[1]):
                return Action("ax", s, {"mode": "point", "x": _parse_coord(toks[0], "x"), "y": _parse_coord(toks[1], "y")})
            return Action("ax", s, {"mode": "query", "query": rest.strip()[:120]})

        if op in ("w", "wait"):
            toks = rest.split()
            if not toks:
                return Action("wait", s, {"ms": 1500, "settle": True})
            if len(toks) != 1 or not re.fullmatch(r"\d{1,5}", toks[0]):
                raise ValueError("wait requires optional integer MS in 1..10000")
            ms = int(toks[0])
            if not (1 <= ms <= 10000):
                raise ValueError(f"wait ms={ms} out of 1..10000")
            return Action("wait", s, {"ms": ms, "settle": True})

        if op == "note":
            txt = rest.strip()
            if not txt:
                raise ValueError("note requires non-empty text")
            return Action("note", s, {"text": txt[:120]})

        if op == "think":
            if rest.strip():
                raise ValueError("think takes no arguments")
            return Action("think", s, {"effort": "medium"})

        if op in ("done", "fail", "ask"):
            msg = rest.strip()
            if op == "ask" and not msg:
                raise ValueError("ask requires a message for the user")
            return Action(op, s, {"msg": msg})

        return ParseError(s, f"unknown opcode {op!r}")
    except ValueError as exc:
        return ParseError(s, str(exc))


class LineStreamParser:
    """Incremental line splitter + RISC-v2 parser for SSE token streams."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[Action | ParseError]:
        if not chunk:
            return []
        self._buf += chunk
        out: list[Action | ParseError] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            item = parse_line(line)
            if item is not None:
                out.append(item)
        return out

    def flush(self) -> list[Action | ParseError]:
        out: list[Action | ParseError] = []
        if self._buf.strip():
            item = parse_line(self._buf)
            if item is not None:
                out.append(item)
        self._buf = ""
        return out


def compose_zoom(x: int, y: int, zoom_box: tuple[int, int, int, int] | None) -> tuple[float, float]:
    if zoom_box is None:
        return float(x), float(y)
    zx1, zy1, zx2, zy2 = zoom_box
    return zx1 + (x / NORM_MAX) * (zx2 - zx1), zy1 + (y / NORM_MAX) * (zy2 - zy1)


def map_norm_to_points(
    x: int,
    y: int,
    display_w: float,
    display_h: float,
    zoom_box: tuple[int, int, int, int] | None = None,
) -> tuple[float, float]:
    gx, gy = compose_zoom(x, y, zoom_box)
    px = round((gx / NORM_MAX) * max(1.0, display_w - 1.0), 1)
    py = round((gy / NORM_MAX) * max(1.0, display_h - 1.0), 1)
    return px, py


def format_dry_run(
    act: Action,
    display_w: float = 1728.0,
    display_h: float = 1117.0,
    zoom_box: tuple[int, int, int, int] | None = None,
) -> str:
    a = act.args
    if act.op == "m":
        px, py = map_norm_to_points(a["x"], a["y"], display_w, display_h, zoom_box)
        return f"DRY-RUN GLIDE        norm=({a['x']:4d},{a['y']:4d}) -> macOS=({px:6.1f}, {py:6.1f} pt)"
    if act.op == "n":
        dx_pt = round(a["dx"] * display_w / 1000.0, 1)
        dy_pt = round(a["dy"] * display_h / 1000.0, 1)
        return f"DRY-RUN NUDGE        norm=({a['dx']:+d},{a['dy']:+d}) -> macOS=({dx_pt:+.1f}, {dy_pt:+.1f} pt)"
    if act.op == "c":
        px, py = map_norm_to_points(a["x"], a["y"], display_w, display_h, zoom_box)
        mods = ("+".join(a.get("mods") or []) + "+") if a.get("mods") else ""
        kind = f"{mods}{a['button']}x{a['clicks']}".upper()
        return f"DRY-RUN CLICK[{kind}] norm=({a['x']:4d},{a['y']:4d}) -> macOS=({px:6.1f}, {py:6.1f} pt)"
    if act.op == "d":
        p1 = map_norm_to_points(a["x1"], a["y1"], display_w, display_h, zoom_box)
        p2 = map_norm_to_points(a["x2"], a["y2"], display_w, display_h, zoom_box)
        mods = f" mods={'+'.join(a['mods'])}" if a.get("mods") else ""
        return f"DRY-RUN DRAG{mods} macOS=({p1[0]:.1f},{p1[1]:.1f}) -> ({p2[0]:.1f},{p2[1]:.1f} pt)"
    if act.op == "s":
        px, py = map_norm_to_points(a["x"], a["y"], display_w, display_h, zoom_box)
        return f"DRY-RUN SCROLL       dx={a['dx']:+d} dy={a['dy']:+d} at macOS=({px:6.1f}, {py:6.1f} pt)"
    if act.op == "t":
        return f"DRY-RUN TYPE         {a['text']!r} ({len(a['text'])} chars)"
    if act.op == "write":
        if a["x"] is None or a["y"] is None:
            return f"DRY-RUN RICH-WRITE   [focused] {a['text'][:60]!r} ({len(a['text'])} chars)"
        px, py = map_norm_to_points(a["x"], a["y"], display_w, display_h, zoom_box)
        return f"DRY-RUN RICH-WRITE   norm=({a['x']:4d},{a['y']:4d}) -> macOS=({px:6.1f},{py:6.1f} pt) {a['text'][:48]!r}"
    if act.op == "k":
        extra = f" [{a['mode']}{(' ' + str(a['hold_ms']) + 'ms') if a['hold_ms'] else ''}]" if a.get("mode", "tap") != "tap" else ""
        return f"DRY-RUN KEY          {a['combo']}{extra}"
    if act.op == "o":
        return f"DRY-RUN OPEN[{a.get('kind','app').upper()}]   {a['target']!r}"
    if act.op == "clip":
        return f"DRY-RUN CLIPBOARD    {a['action']}" + (f" {a['text']!r}" if "text" in a else "")
    if act.op == "sh":
        return f"DRY-RUN SHELL        {a['cmd']!r}"
    if act.op == "z":
        p1 = map_norm_to_points(a["x1"], a["y1"], display_w, display_h, zoom_box)
        p2 = map_norm_to_points(a["x2"], a["y2"], display_w, display_h, zoom_box)
        return f"DRY-RUN RETINA ZOOM  ({a['x1']},{a['y1']})-({a['x2']},{a['y2']}) -> macOS=({p1[0]:.0f},{p1[1]:.0f})-({p2[0]:.0f},{p2[1]:.0f} pt)"
    if act.op == "ax":
        if a["mode"] == "point":
            px, py = map_norm_to_points(a["x"], a["y"], display_w, display_h, zoom_box)
            return f"DRY-RUN AX PROBE     point macOS=({px:.1f}, {py:.1f} pt)"
        return f"DRY-RUN AX PROBE     {a['mode']} {a.get('query', '')}"
    if act.op == "wait":
        return f"DRY-RUN SETTLE WAIT  max={a['ms']} ms"
    if act.op == "note":
        return f"DRY-RUN PIN NOTE     {a['text']!r}"
    if act.op == "think":
        return "DRY-RUN ESCALATE     effort -> medium (next turn)"
    if act.op in ("done", "fail", "ask"):
        return f"DRY-RUN {act.op.upper():12s} {a['msg']}"
    return f"DRY-RUN {act.raw}"
