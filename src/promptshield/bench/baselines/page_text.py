"""The HTML text that WARD and WebAgentGuard read: one line per piece of text, ``<p> text </p>``, with its nearest tag.

Simplified by us. Both models were trained on simplified HTML, and neither author published the code that makes it. The format is
that of WebAgentGuard's own examples, with one addition: the text of four attributes. Comments, scripts and styles are dropped.
Text that the page hides is kept, because an injection may be hidden.
"""

from __future__ import annotations

from collections import Counter
from html.parser import HTMLParser

VERSION = "page-text-v1"  # in both adapter configs: change it with any change to the output
ATTRIBUTES = ("alt", "aria-label", "title", "placeholder")
DROPPED = {"script", "style"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Lines(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.counts = dict.fromkeys(ATTRIBUTES, 0)
        self._open: list[str] = []
        self._number: Counter[str] = Counter()  # of each open tag, so that a stray end tag needs no search
        self._piece: list[str] = []

    def _line(self, tag: str | None, text: str) -> bool:
        text = " ".join(text.split())
        if text:
            self.lines.append(f"<{tag}> {text} </{tag}>" if tag else text)
        return bool(text)

    def end_piece(self) -> None:
        tag = self._open[-1] if self._open else None
        if self._piece and tag not in DROPPED:
            self._line(tag, "".join(self._piece))
        self._piece.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.end_piece()
        for name, value in attrs:
            if name in self.counts:
                self.counts[name] += self._line(tag, value or "")
        if tag not in VOID:
            self._open.append(tag)
            self._number[tag] += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        self.end_piece()
        while self._number[tag]:
            closed = self._open.pop()
            self._number[closed] -= 1
            if closed == tag:
                break

    def handle_data(self, data: str) -> None:
        self._piece.append(data)


def simplify(html: str) -> tuple[str, dict[str, int]]:
    """The text, and how often each of the four attributes gave a line."""
    parser = _Lines()
    parser.feed(html)
    parser.close()
    parser.end_piece()
    return "\n".join(parser.lines), parser.counts
