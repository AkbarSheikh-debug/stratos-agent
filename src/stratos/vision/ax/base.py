"""AccessibilityBackend: read the UI tree of the target app and act on it without the mouse.

All bboxes are in OS screen units (see vision/capture.py); ElementTable.to_shot turns them
into screenshot pixels. Public methods never raise: a failure is logged and gives [] or
False. Subclasses implement the ``_``-prefixed hooks and may raise freely inside them.

Password fields always come out with ``secure=True`` and ``value=None``; implementations
must not even read their value.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from stratos.protocol.events import UIElement

log = logging.getLogger(__name__)

AxAction = Literal["press", "focus", "set_value"]
T = TypeVar("T")

# Canonical role words used across platforms (and in ElementTable.format).
ROLES: frozenset[str] = frozenset(
    {
        "button",
        "textbox",
        "link",
        "menuitem",
        "tab",
        "listitem",
        "checkbox",
        "combobox",
        "document",
    }
)

DEFAULT_MAX_NODES = 200
DEFAULT_MAX_CHARS = 200


@dataclass
class RawNode:
    """One control found by a backend, before it gets an id. ``bbox`` in OS screen units."""

    role: str
    name: str
    bbox: tuple[int, int, int, int]
    handle: Any
    enabled: bool = True
    value: str | None = None
    secure: bool = False


def reading_order(items: Iterable[T], bbox: Callable[[T], tuple[int, int, int, int]]) -> list[T]:
    """Top-to-bottom rows, left-to-right inside a row.

    A control joins the current row when its vertical center lies inside the band of the
    row's first control, so a search box 4 px lower than the buttons beside it still reads
    in line with them instead of after the whole row.
    """
    by_top = sorted(items, key=lambda it: (bbox(it)[1], bbox(it)[0]))
    rows: list[list[T]] = []
    band_bottom = 0
    for it in by_top:
        _, y, _, h = bbox(it)
        if rows and y + h / 2 < band_bottom:
            rows[-1].append(it)
        else:
            rows.append([it])
            band_bottom = y + max(h, 1)
    return [it for row in rows for it in sorted(row, key=lambda it: bbox(it)[0])]


def number_nodes(nodes: Iterable[RawNode]) -> tuple[list[UIElement], dict[int, RawNode]]:
    """Put controls in reading order, give them ids 1..n and build UIElements.

    Returns the elements and a map from id to RawNode, so ``perform`` can find the native
    handle again. Zero-sized controls are dropped; secure controls never keep a value.
    """
    kept = reading_order((n for n in nodes if n.bbox[2] > 0 and n.bbox[3] > 0), lambda n: n.bbox)
    elements: list[UIElement] = []
    handles: dict[int, RawNode] = {}
    for i, node in enumerate(kept, start=1):
        elements.append(
            UIElement(
                id=i,
                role=node.role,
                name=" ".join(node.name.split()),
                bbox=node.bbox,
                enabled=node.enabled,
                value=None if node.secure else node.value,
                secure=node.secure,
            )
        )
        handles[i] = node
    return elements, handles


def cap_texts(texts: Iterable[str], max_nodes: int, max_chars: int) -> list[str]:
    """Strip, drop empties, cut each to ``max_chars`` and keep at most ``max_nodes``."""
    out: list[str] = []
    for text in texts:
        if len(out) >= max_nodes:
            break
        clean = " ".join(str(text).split())
        if clean:
            out.append(clean[:max_chars])
    return out


class AccessibilityBackend(ABC):
    """Reads controls and text from the accessibility tree, and acts on controls."""

    name: str = "base"

    def __init__(self) -> None:
        self.reason = ""  # why available() is False, for `stratos doctor`
        self._handles: dict[int, RawNode] = {}

    # --- public API: never raises ------------------------------------------------------

    def available(self) -> bool:
        try:
            return self._available()
        except Exception as exc:  # noqa: BLE001 - never raise to the caller
            self.reason = f"{type(exc).__name__}: {exc}"
            log.warning("%s accessibility unavailable: %s", self.name, self.reason)
            return False

    def snapshot(self, target_app: str | None = None) -> list[UIElement]:
        try:
            elements, self._handles = number_nodes(self._snapshot(target_app))
            return elements
        except Exception as exc:  # noqa: BLE001
            log.warning("%s snapshot failed: %s: %s", self.name, type(exc).__name__, exc)
            self._handles = {}
            return []

    def texts(
        self,
        target_app: str | None = None,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> list[str]:
        try:
            return cap_texts(self._texts(target_app, max_nodes, max_chars), max_nodes, max_chars)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s texts failed: %s: %s", self.name, type(exc).__name__, exc)
            return []

    def perform(self, element: UIElement, action: AxAction, value: str | None = None) -> bool:
        if action not in ("press", "focus", "set_value"):
            log.warning("unknown accessibility action %r", action)
            return False
        if action == "set_value" and value is None:
            log.warning("set_value needs a value")
            return False
        node = self._handles.get(element.id)
        if node is None or node.role != element.role or node.name.split() != element.name.split():
            log.warning("element #%s is not in the last snapshot (stale?)", element.id)
            return False
        try:
            return bool(self._perform(node, action, value))
        except Exception as exc:  # noqa: BLE001
            log.warning("%s %s on #%s failed: %s", self.name, action, element.id, exc)
            return False

    # --- hooks for implementations -----------------------------------------------------

    @abstractmethod
    def _available(self) -> bool: ...

    @abstractmethod
    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]: ...

    @abstractmethod
    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        """Visible text of labels, static text and document content. Never password fields."""

    @abstractmethod
    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool: ...


class NullAccessibility(AccessibilityBackend):
    """Used when no real backend works: sees nothing, does nothing, says why."""

    name = "none"

    def __init__(self, reason: str = "no accessibility backend") -> None:
        super().__init__()
        self.reason = reason

    def _available(self) -> bool:
        return False

    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]:
        return []

    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        return []

    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool:
        return False
