"""macOS accessibility backend via pyobjc ApplicationServices (imported lazily).

Walks AXChildren of the frontmost (or target) app to depth 25. Positions are in points,
which are OS screen units on macOS; the screenshot is ``scale`` times bigger (2 on
Retina). Needs the Accessibility permission (System Settings > Privacy & Security).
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
_AX_SUCCESS = 0

AX_ROLES: dict[str, str] = {
    "AXButton": "button",
    "AXTextField": "textbox",
    "AXTextArea": "textbox",
    "AXSecureTextField": "textbox",
    "AXLink": "link",
    "AXMenuItem": "menuitem",
    "AXCheckBox": "checkbox",
    "AXPopUpButton": "combobox",
    "AXTab": "tab",
}
SECURE = "AXSecureTextField"  # appears as a role or as the subrole of an AXTextField
TEXT_ROLES: frozenset[str] = frozenset({"AXStaticText", "AXWebArea"})


def _attr(elem: Any, name: str) -> Any:
    from ApplicationServices import AXUIElementCopyAttributeValue

    err, value = AXUIElementCopyAttributeValue(elem, name, None)
    return value if err == _AX_SUCCESS else None


def _bbox(elem: Any) -> tuple[int, int, int, int] | None:
    from ApplicationServices import AXValueGetValue, kAXValueCGPointType, kAXValueCGSizeType

    pos, size = _attr(elem, "AXPosition"), _attr(elem, "AXSize")
    if pos is None or size is None:
        return None
    ok_p, point = AXValueGetValue(pos, kAXValueCGPointType, None)
    ok_s, extent = AXValueGetValue(size, kAXValueCGSizeType, None)
    if not (ok_p and ok_s):
        return None
    return int(point.x), int(point.y), int(extent.width), int(extent.height)


def _is_secure(elem: Any, role: str) -> bool:
    return role == SECURE or _attr(elem, "AXSubrole") == SECURE


class MacAccessibility(AccessibilityBackend):
    name = "macos-ax"

    def _available(self) -> bool:
        if sys.platform != "darwin":
            self.reason = "not macOS"
            return False
        try:
            from ApplicationServices import AXIsProcessTrusted
        except ImportError:
            self.reason = "pyobjc not installed (pip install 'stratos-agent[macos]')"
            return False
        if not AXIsProcessTrusted():
            self.reason = "Accessibility permission not granted to this terminal"
            return False
        return True

    def _app(self, target_app: str | None) -> Any:
        from AppKit import NSWorkspace
        from ApplicationServices import AXUIElementCreateApplication

        workspace = NSWorkspace.sharedWorkspace()
        app = None
        if target_app:
            needle = target_app.casefold()
            for running in workspace.runningApplications():
                if needle in str(running.localizedName() or "").casefold():
                    app = running
                    break
            if app is None:
                log.info("no app matches %r, using the frontmost app", target_app)
        app = app or workspace.frontmostApplication()
        if app is None:
            raise RuntimeError("no frontmost application")
        return AXUIElementCreateApplication(app.processIdentifier())

    def _walk(self, target_app: str | None) -> Iterator[tuple[Any, str]]:
        stack: list[tuple[Any, int]] = [(self._app(target_app), 0)]
        seen = 0
        while stack and seen < MAX_WALK:
            elem, depth = stack.pop()
            seen += 1
            yield elem, str(_attr(elem, "AXRole") or "")
            if depth < MAX_DEPTH:
                children = _attr(elem, "AXChildren") or []
                stack.extend((child, depth + 1) for child in reversed(list(children)))

    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]:
        nodes: list[RawNode] = []
        for elem, ax_role in self._walk(target_app):
            role = AX_ROLES.get(ax_role)
            if role is None:
                continue
            bbox = _bbox(elem)
            if bbox is None:
                continue
            enabled = _attr(elem, "AXEnabled")
            secure = _is_secure(elem, ax_role)
            name = _attr(elem, "AXTitle") or _attr(elem, "AXDescription") or ""
            value: str | None = None
            if not secure:  # never read AXValue of a secure field
                raw = _attr(elem, "AXValue")
                value = str(raw)[:_MAX_VALUE_CHARS] if raw not in (None, "") else None
            nodes.append(RawNode(role, str(name), bbox, elem, enabled is not False, value, secure))
        return nodes

    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        out: list[str] = []
        for elem, ax_role in self._walk(target_app):
            if len(out) >= max_nodes:
                break
            if ax_role not in TEXT_ROLES or _is_secure(elem, ax_role):
                continue
            text = _attr(elem, "AXValue") or _attr(elem, "AXTitle") or _attr(elem, "AXDescription")
            if text:
                out.append(str(text)[:max_chars])
        return out

    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool:
        from ApplicationServices import AXUIElementPerformAction, AXUIElementSetAttributeValue

        elem = node.handle
        if action == "press":
            err = AXUIElementPerformAction(elem, "AXPress")
        elif action == "focus":
            err = AXUIElementSetAttributeValue(elem, "AXFocused", True)
        else:
            err = AXUIElementSetAttributeValue(elem, "AXValue", value)
        if err != _AX_SUCCESS:
            log.info("%s on %r returned AX error %s", action, node.name, err)
        return bool(err == _AX_SUCCESS)
