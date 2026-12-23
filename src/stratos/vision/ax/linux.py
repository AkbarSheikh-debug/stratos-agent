"""Linux AT-SPI backend via pyatspi (imported lazily; install your distro's python3-pyatspi).

Works on the app that owns the active window (or the target app), walking to depth 25.
Extents are desktop coordinates, which are OS screen units.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator
from typing import Any

from stratos.vision.ax.base import AccessibilityBackend, AxAction, RawNode

log = logging.getLogger(__name__)

MAX_DEPTH = 25
MAX_WALK = 5000
_MAX_VALUE_CHARS = 500

# pyatspi role constant name -> canonical role.
ROLE_NAMES: dict[str, str] = {
    "ROLE_PUSH_BUTTON": "button",
    "ROLE_TOGGLE_BUTTON": "button",
    "ROLE_ENTRY": "textbox",
    "ROLE_TEXT": "textbox",
    "ROLE_PASSWORD_TEXT": "textbox",
    "ROLE_LINK": "link",
    "ROLE_MENU_ITEM": "menuitem",
    "ROLE_PAGE_TAB": "tab",
    "ROLE_LIST_ITEM": "listitem",
    "ROLE_CHECK_BOX": "checkbox",
    "ROLE_COMBO_BOX": "combobox",
    "ROLE_DOCUMENT_WEB": "document",
}
TEXT_ROLE_NAMES: tuple[str, ...] = ("ROLE_LABEL", "ROLE_STATIC")


def _states(acc: Any) -> Any:
    return acc.getState()


class LinuxAccessibility(AccessibilityBackend):
    name = "linux-atspi"

    def _available(self) -> bool:
        if not sys.platform.startswith("linux"):
            self.reason = "not Linux"
            return False
        try:
            import pyatspi  # noqa: F401
        except ImportError:
            self.reason = "pyatspi not installed (apt install python3-pyatspi)"
            return False
        return True

    def _roles(self) -> tuple[dict[Any, str], set[Any], Any]:
        import pyatspi

        roles = {getattr(pyatspi, k): v for k, v in ROLE_NAMES.items() if hasattr(pyatspi, k)}
        text_roles = {getattr(pyatspi, k) for k in TEXT_ROLE_NAMES if hasattr(pyatspi, k)}
        return roles, text_roles, pyatspi.ROLE_PASSWORD_TEXT

    def _app(self, target_app: str | None) -> Any:
        import pyatspi

        desktop = pyatspi.Registry.getDesktop(0)
        apps = [a for a in desktop if a is not None]
        if target_app:
            needle = target_app.casefold()
            for app in apps:
                if needle in str(app.name or "").casefold():
                    return app
            log.info("no app matches %r, using the active one", target_app)
        for app in apps:
            for win in app:
                if win is not None and _states(win).contains(pyatspi.STATE_ACTIVE):
                    return app
        raise RuntimeError("no active application")

    def _walk(self, target_app: str | None) -> Iterator[Any]:
        stack: list[tuple[Any, int]] = [(self._app(target_app), 0)]
        seen = 0
        while stack and seen < MAX_WALK:
            acc, depth = stack.pop()
            seen += 1
            yield acc
            if depth < MAX_DEPTH:
                kids = [acc.getChildAtIndex(i) for i in range(acc.childCount)]
                stack.extend((k, depth + 1) for k in reversed(kids) if k is not None)

    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]:
        import pyatspi

        roles, _, password_role = self._roles()
        nodes: list[RawNode] = []
        for acc in self._walk(target_app):
            atspi_role = acc.getRole()
            role = roles.get(atspi_role)
            if role is None:
                continue
            states = _states(acc)
            if not states.contains(pyatspi.STATE_SHOWING):
                continue
            ext = acc.queryComponent().getExtents(pyatspi.DESKTOP_COORDS)
            bbox = (int(ext.x), int(ext.y), int(ext.width), int(ext.height))
            secure = atspi_role == password_role
            value: str | None = None
            if not secure and role in ("textbox", "combobox"):
                try:
                    text = acc.queryText().getText(0, _MAX_VALUE_CHARS)
                    value = str(text) or None
                except NotImplementedError:
                    value = None
            enabled = states.contains(pyatspi.STATE_ENABLED)
            nodes.append(RawNode(role, str(acc.name or ""), bbox, acc, enabled, value, secure))
        return nodes

    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        import pyatspi

        _, text_roles, password_role = self._roles()
        out: list[str] = []
        for acc in self._walk(target_app):
            if len(out) >= max_nodes:
                break
            role = acc.getRole()
            if role not in text_roles or role == password_role:
                continue
            if not _states(acc).contains(pyatspi.STATE_SHOWING):
                continue
            text = str(acc.name or "")
            if not text:
                try:
                    text = str(acc.queryText().getText(0, max_chars))
                except NotImplementedError:
                    text = ""
            if text:
                out.append(text)
        return out

    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool:
        acc = node.handle
        if action == "press":
            return bool(acc.queryAction().doAction(0))
        if action == "focus":
            return bool(acc.queryComponent().grabFocus())
        return bool(acc.queryEditableText().setTextContents(value or ""))
