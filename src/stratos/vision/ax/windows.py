"""Windows UI Automation backend via pywinauto (imported lazily).

Works on the target window (title or process name contains ``target_app``, case
ignored) or else the foreground window. Bboxes are physical pixels, which equal OS
screen units once ``ensure_dpi_aware()`` has run. Actions use UIA patterns only and never
fall back to moving the mouse or pressing keys.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator
from typing import Any

from stratos.vision.ax.base import AccessibilityBackend, AxAction, RawNode

log = logging.getLogger(__name__)

# UIA control type -> canonical role.
CONTROL_ROLES: dict[str, str] = {
    "Button": "button",
    "Edit": "textbox",
    "Hyperlink": "link",
    "MenuItem": "menuitem",
    "TabItem": "tab",
    "ListItem": "listitem",
    "CheckBox": "checkbox",
    "ComboBox": "combobox",
    "Document": "document",
}
TEXT_TYPES: frozenset[str] = frozenset({"Text", "Document"})
MAX_WALK = 5000  # stop looking at nodes after this many, even if the tree is bigger
_MAX_VALUE_CHARS = 500


def _process_name(pid: int) -> str:
    """Executable name for a process id, lower case, or "" if it cannot be read."""
    import ctypes
    from ctypes import wintypes

    kernel32: Any = getattr(ctypes, "windll").kernel32  # noqa: B009
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return ""
        return buf.value.rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)


def _is_password(info: Any) -> bool:
    try:
        return bool(info.element.CurrentIsPassword)
    except Exception:  # noqa: BLE001 - if we cannot tell, treat it as secret
        return True


class WindowsAccessibility(AccessibilityBackend):
    name = "windows-uia"

    def _available(self) -> bool:
        if sys.platform != "win32":
            self.reason = "not Windows"
            return False
        try:
            import pywinauto  # noqa: F401 - lazy, heavy import
        except ImportError:
            self.reason = "pywinauto not installed (pip install 'stratos-agent[windows]')"
            return False
        return True

    # --- finding the window ------------------------------------------------------------

    def _window(self, target_app: str | None) -> Any:
        import ctypes

        from pywinauto.uia_element_info import UIAElementInfo

        if target_app:
            needle = target_app.casefold()
            for win in UIAElementInfo().children():
                title = (win.name or "").casefold()
                if needle in title or needle in _process_name(int(win.process_id or 0)):
                    return win
            log.info("no window matches %r, using the foreground window", target_app)
        hwnd = getattr(ctypes, "windll").user32.GetForegroundWindow()  # noqa: B009
        if not hwnd:
            raise RuntimeError("no foreground window")
        return UIAElementInfo(hwnd)

    def _walk(self, target_app: str | None) -> Iterator[Any]:
        for i, info in enumerate(self._window(target_app).descendants()):
            if i >= MAX_WALK:
                log.info("stopped after %d nodes", MAX_WALK)
                return
            yield info

    # --- hooks ---------------------------------------------------------------------------

    def _snapshot(self, target_app: str | None) -> Iterable[RawNode]:
        from pywinauto.uia_defines import NoPatternInterfaceError, get_elem_interface

        nodes: list[RawNode] = []
        for info in self._walk(target_app):
            role = CONTROL_ROLES.get(info.control_type or "")
            if role is None or not info.visible or not info.enabled:
                continue
            r = info.rectangle
            bbox = (int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top))
            secure = role == "textbox" and _is_password(info)
            value: str | None = None
            if not secure and role in ("textbox", "combobox"):
                try:
                    raw = get_elem_interface(info.element, "Value").CurrentValue
                    value = str(raw)[:_MAX_VALUE_CHARS] if raw else None
                except NoPatternInterfaceError:
                    value = None
            nodes.append(RawNode(role, info.name or "", bbox, info, True, value, secure))
        return nodes

    def _texts(self, target_app: str | None, max_nodes: int, max_chars: int) -> Iterable[str]:
        from pywinauto.uia_defines import NoPatternInterfaceError, get_elem_interface

        out: list[str] = []
        for info in self._walk(target_app):
            if len(out) >= max_nodes:
                break
            ctype = info.control_type or ""
            if ctype not in TEXT_TYPES or not info.visible or _is_password(info):
                continue
            text = info.name or ""
            if ctype == "Document":
                try:
                    doc = get_elem_interface(info.element, "Text")
                    text = str(doc.DocumentRange.GetText(max_chars)) or text
                except NoPatternInterfaceError:
                    pass
            if text.strip():
                out.append(text)
        return out

    def _perform(self, node: RawNode, action: AxAction, value: str | None) -> bool:
        from pywinauto.uia_defines import NoPatternInterfaceError, get_elem_interface

        elem = node.handle.element
        try:
            if action == "press":
                get_elem_interface(elem, "Invoke").Invoke()
            elif action == "focus":
                elem.SetFocus()  # raw UIA call: pywinauto's set_focus may fall back to input
            else:
                get_elem_interface(elem, "Value").SetValue(value)
        except NoPatternInterfaceError:
            log.info("%r has no UIA pattern for %s", node.name, action)
            return False
        return True
