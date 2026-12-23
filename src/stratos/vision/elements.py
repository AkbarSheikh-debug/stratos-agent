"""ElementTable: the numbered list of controls the model sees, plus the captured text.

A table is built from AccessibilityBackend output in OS screen units and converted to
screenshot pixels with ``to_shot(mapper)`` before it is formatted for a model.
``format()`` lists only the numbered controls; ``screen_text()`` also includes the text
nodes (even text invisible to the eye), which is what the safety gate scans.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from typing import Literal

from stratos.protocol.events import UIElement
from stratos.vision.ax.base import reading_order
from stratos.vision.coords import CoordinateMapper

Units = Literal["screen", "pixels"]

MAX_NAME_CHARS = 80
MAX_VALUE_CHARS = 60
HISTORY_SIZE = 3

# Phrases first, so "check box" is not read as a text "box".
_ROLE_PHRASES: tuple[tuple[str, str], ...] = (
    ("check box", "checkbox"),
    ("text field", "textbox"),
    ("text box", "textbox"),
    ("menu item", "menuitem"),
    ("list item", "listitem"),
    ("drop down", "combobox"),
)
ROLE_WORDS: dict[str, str] = {
    "button": "button",
    "btn": "button",
    "textbox": "textbox",
    "field": "textbox",
    "input": "textbox",
    "box": "textbox",
    "link": "link",
    "hyperlink": "link",
    "tab": "tab",
    "checkbox": "checkbox",
    "menuitem": "menuitem",
    "menu": "menuitem",
    "listitem": "listitem",
    "item": "listitem",
    "combobox": "combobox",
    "dropdown": "combobox",
    "combo": "combobox",
    "document": "document",
}
STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "on", "click", "press", "tap", "select", "open", "choose", "to",
        "of", "in", "that", "which", "says", "labeled", "labelled", "called", "named",
    }
)  # fmt: skip


def _quote(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) > limit:
        clean = clean[: limit - 3] + "..."
    return json.dumps(clean, ensure_ascii=False)


def parse_description(description: str) -> tuple[str, set[str]]:
    """Split "the search button" into the name part ("search") and role words ({"button"})."""
    text = description.lower()
    roles: set[str] = set()
    for phrase, role in _ROLE_PHRASES:
        if phrase in text:
            roles.add(role)
            text = text.replace(phrase, " ")
    core: list[str] = []
    for word in re.findall(r"[\w'-]+", text):
        if word in ROLE_WORDS:
            roles.add(ROLE_WORDS[word])
        elif word not in STOPWORDS:
            core.append(word)
    return " ".join(core), roles


def _name_score(core: str, name: str) -> float:
    if not core or not name:
        return 0.0
    if core == name:
        return 1.0
    score = SequenceMatcher(None, core, name).ratio()
    if core in name or name in core:
        score = max(score, 0.85)
    return score


class ElementTable:
    def __init__(
        self,
        items: Sequence[UIElement],
        seq: int,
        texts: Iterable[str] = (),
        units: Units = "screen",
    ) -> None:
        self.items = list(items)
        self.seq = seq
        self.texts = list(texts)
        self.units: Units = units
        self._by_id = {e.id: e for e in self.items}

    def __len__(self) -> int:
        return len(self.items)

    def get(self, element_id: int) -> UIElement | None:
        return self._by_id.get(element_id)

    def to_shot(self, mapper: CoordinateMapper) -> ElementTable:
        """Convert bboxes from OS screen units to screenshot pixels.

        Controls entirely outside the captured monitor are dropped: they are not in the shot.
        """
        if self.units != "screen":
            raise ValueError("table is already in screenshot pixels")
        left, top = mapper.origin_x, mapper.origin_y
        right, bottom = left + mapper.screen_w, top + mapper.screen_h
        out: list[UIElement] = []
        for e in self.items:
            x, y, w, h = e.bbox
            if x >= right or y >= bottom or x + w <= left or y + h <= top:
                continue
            x0, y0 = mapper.screen_to_shot(x, y)
            x1, y1 = mapper.screen_to_shot(x + w, y + h)
            out.append(e.model_copy(update={"bbox": (x0, y0, max(1, x1 - x0), max(1, y1 - y0))}))
        return ElementTable(out, self.seq, self.texts, units="pixels")

    def ordered(self) -> list[UIElement]:
        """Top-to-bottom rows, then left-to-right inside each row."""
        return reading_order(self.items, lambda e: e.bbox)

    def format(self, max_items: int = 150) -> str:
        """One line per control, e.g. ``#12 button "Search" (730,110 80x32)``."""
        ordered = self.ordered()
        lines: list[str] = []
        for e in ordered[:max_items]:
            x, y, w, h = e.bbox
            parts = [f"#{e.id}", e.role, _quote(e.name, MAX_NAME_CHARS)]
            if e.secure:
                parts.append("[password field]")  # never a value, whatever the element holds
            elif e.value is not None:
                parts.append("= " + _quote(e.value, MAX_VALUE_CHARS))
            if not e.enabled:
                parts.append("[disabled]")
            parts.append(f"({x},{y} {w}x{h})")
            lines.append(" ".join(parts))
        if len(ordered) > max_items:
            lines.append(f"... {len(ordered) - max_items} more not shown")
        return "\n".join(lines)

    def center(self, element_id: int) -> tuple[int, int]:
        """Center of an element's bbox, in the table's units. KeyError if the id is unknown."""
        e = self._by_id.get(element_id)
        if e is None:
            raise KeyError(f"no element #{element_id} in table {self.seq}")
        x, y, w, h = e.bbox
        return x + w // 2, y + h // 2

    def find_by_text(self, description: str) -> tuple[UIElement | None, float]:
        """Best control for a description like "the search button", with a score 0..1."""
        core, roles = parse_description(description)
        if not core and not roles:
            return None, 0.0
        best: UIElement | None = None
        best_score = 0.0
        for e in self.ordered():
            score = _name_score(core, e.name.lower()) if core else 0.5
            if roles:
                score = score * 0.8 + 0.2 if e.role in roles else score * 0.7
            score = max(0.0, min(1.0, score))
            if score > best_score:
                best, best_score = e, score
        return best, round(best_score, 4)

    def screen_text(self) -> str:
        """All control names and values plus the captured text nodes, one per line."""
        parts: list[str] = []
        for e in self.items:
            parts.append(e.name)
            if e.value is not None and not e.secure:
                parts.append(e.value)
        parts.extend(self.texts)
        return "\n".join(p for p in parts if p.strip())


class ElementHistory:
    """The last few tables, so an id from an older table can be matched in the newest."""

    def __init__(self, keep: int = HISTORY_SIZE) -> None:
        self._tables: deque[ElementTable] = deque(maxlen=keep)

    def push(self, table: ElementTable) -> None:
        self._tables.append(table)

    @property
    def latest(self) -> ElementTable | None:
        return self._tables[-1] if self._tables else None

    def get(self, seq: int) -> ElementTable | None:
        return next((t for t in reversed(self._tables) if t.seq == seq), None)

    def resolve(self, element_id: int, seq: int | None = None) -> UIElement | None:
        """The element in the NEWEST table that ``element_id`` from table ``seq`` refers to.

        A match from an older table must have the same role and name; if several do, the
        one closest to the old position wins. Tables older than the history give None.
        """
        latest = self.latest
        if latest is None:
            return None
        if seq is None or seq == latest.seq:
            return latest.get(element_id)
        old_table = self.get(seq)
        old = old_table.get(element_id) if old_table else None
        if old is None:
            return None
        name = " ".join(old.name.split()).lower()
        matches = [
            e
            for e in latest.items
            if e.role == old.role and " ".join(e.name.split()).lower() == name
        ]
        if not matches:
            return None
        ox, oy = old.bbox[0] + old.bbox[2] / 2, old.bbox[1] + old.bbox[3] / 2
        return min(
            matches,
            key=lambda e: (
                (e.bbox[0] + e.bbox[2] / 2 - ox) ** 2 + (e.bbox[1] + e.bbox[3] / 2 - oy) ** 2
            ),
        )
