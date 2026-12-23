"""FakeAccessibility: returns given elements and texts, and records performed actions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from stratos.protocol.events import UIElement
from stratos.vision.ax.base import AccessibilityBackend, AxAction, RawNode


class FakeAccessibility(AccessibilityBackend):
    """Elements keep the ids they were given (no renumbering)."""

    name = "fake"

    def __init__(
        self,
        elements: Sequence[UIElement],
        texts: Iterable[str] = (),
        perform_result: bool = True,
    ) -> None:
        super().__init__()
        self.elements = list(elements)
        self._text_list = list(texts)
        self.perform_result = perform_result
        self.performed: list[tuple[int, AxAction, str | None]] = []
        self.snapshot_calls: list[str | None] = []

    def snapshot(self, target_app: str | None = None) -> list[UIElement]:
        self.snapshot_calls.append(target_app)
        self._handles = {
            e.id: RawNode(e.role, e.name, e.bbox, None, e.enabled, e.value, e.secure)
            for e in self.elements
        }
        return list(self.elements)

    def _available(self) -> bool:
        return True

    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]:  # pragma: no cover
        return []

    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        return list(self._text_list)

    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool:
        element_id = next(i for i, n in self._handles.items() if n is node)
        self.performed.append((element_id, action, value))
        return self.perform_result
