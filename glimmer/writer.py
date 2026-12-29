"""Pluggable rich-text formatting & drafting harness for the atomic RISC-v2 `write` opcode.

Converts compact Markdown (paragraphs, **bold**, *italic*, `code`, bullet lists, links) into
paired (plain_text, html) payloads for native macOS NSPasteboardTypeHTML + NSPasteboardTypeString
pasting into Gmail, Docs, Notion, Notes, Slack, and plain-text editors.

Also supports delegating to any external writing/formatting harness via `--writer-hook CMD`
(JSON over stdin -> JSON/text over stdout).
"""
from __future__ import annotations

import html
import json
import re
import subprocess as sp
from typing import Any


def _inline_md_to_html(line: str) -> str:
    s = html.escape(line)
    # Links [label](https://...)
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2">\1</a>',
        s,
    )
    # Inline code `...`
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Bold **...**
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    # Italic *...*
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    return s


def markdown_to_rich(text: str) -> tuple[str, str]:
    """Convert Markdown text (with real newlines) into (plain_text, clean_html)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks: list[str] = []
    plain_lines: list[str] = []
    in_list = False

    def _close_list():
        nonlocal in_list
        if in_list:
            blocks.append("</ul>")
            in_list = False

    lines = normalized.split("\n")
    para_buf: list[str] = []

    def _flush_para():
        if para_buf:
            inner = "<br>".join(_inline_md_to_html(ln) for ln in para_buf)
            blocks.append(f"<p>{inner}</p>")
            para_buf.clear()

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            _flush_para()
            _close_list()
            plain_lines.append("")
            continue
        m_bul = re.match(r"^[-*•]\s+(.*)$", stripped)
        if m_bul:
            _flush_para()
            if not in_list:
                blocks.append("<ul>")
                in_list = True
            item = m_bul.group(1)
            blocks.append(f"<li>{_inline_md_to_html(item)}</li>")
            plain_lines.append(f"- {item}")
        else:
            _close_list()
            para_buf.append(raw)
            # Strip simple markdown markers for plain fallback
            p = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw)
            p = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", p)
            p = re.sub(r"`([^`]+)`", r"\1", p)
            plain_lines.append(p)

    _flush_para()
    _close_list()

    plain = "\n".join(plain_lines)
    rich_html = (
        '<meta charset="utf-8">'
        '<div style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:14px;line-height:1.45;">'
        + "".join(blocks)
        + "</div>"
    )
    return plain, rich_html


class WriterHarness:
    """Formats or delegates `write` opcode text into (plain, html) for rich pasting."""

    def __init__(self, hook_cmd: str = "", timeout: float = 15.0):
        self.hook_cmd = hook_cmd.strip()
        self.timeout = timeout

    def prepare(self, text: str, *, app: str = "", goal: str = "") -> tuple[str, str]:
        if not self.hook_cmd:
            return markdown_to_rich(text)
        req = json.dumps({"text": text, "app": app, "goal": goal}, ensure_ascii=False)
        proc = sp.run(
            self.hook_cmd,
            shell=True,
            input=req,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            # Fail gracefully back to built-in rich formatter if external hook errors
            return markdown_to_rich(text)
        out = (proc.stdout or "").strip()
        if not out:
            return markdown_to_rich(text)
        try:
            obj: dict[str, Any] = json.loads(out)
            if isinstance(obj, dict):
                if "html" in obj and "plain" in obj:
                    return str(obj["plain"]), str(obj["html"])
                if "text" in obj:
                    return markdown_to_rich(str(obj["text"]))
        except ValueError:
            pass
        return markdown_to_rich(out)
