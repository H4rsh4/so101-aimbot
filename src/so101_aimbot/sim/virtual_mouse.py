"""Mouse input injected through Windows ``SendInput``.

Relative moves reach the game exactly as a real mouse's counts do: under
pointer lock with ``unadjustedMovement`` Chrome reads raw input, so Windows
pointer speed and acceleration do not apply. ``VirtualMouse`` turns
millimetres of mouse travel into counts at a chosen resolution and keeps the
fractional remainder, so many small moves add up exactly.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
INPUT_MOUSE = 0
MM_PER_INCH = 25.4


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("pad", ctypes.c_byte * 32)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def _send(flags: int, dx: int = 0, dy: int = 0) -> None:
    if sys.platform != "win32":
        raise RuntimeError("SendInput is only available on Windows")
    event = _INPUT(type=INPUT_MOUSE)
    event.mi = _MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=None)
    if ctypes.windll.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT)) != 1:
        raise OSError(ctypes.get_last_error(), "SendInput failed")


def make_dpi_aware() -> None:
    """Use physical pixels for cursor positions (matches mss captures)."""
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            ctypes.windll.shcore.SetProcessDpiAwareness(2)


def move_counts(dx: int, dy: int) -> None:
    """Relative move by raw counts (+x right, +y toward the user)."""
    if dx or dy:
        _send(MOUSEEVENTF_MOVE, int(dx), int(dy))


def press() -> None:
    _send(MOUSEEVENTF_LEFTDOWN)


def release() -> None:
    _send(MOUSEEVENTF_LEFTUP)


def click_at(x: int, y: int) -> None:
    """Put the cursor on a physical screen pixel and left-click there."""
    ctypes.windll.user32.SetCursorPos(int(x), int(y))
    press()
    release()


class VirtualMouse:
    """A mouse with a fixed resolution whose travel is sent as raw counts.

    Input is only sent while the system cursor is hidden, which it is while a
    game holds pointer lock. The first time it is visible (the round ended,
    Escape was pressed, another window took focus) the mouse disables itself
    for good, so no move or click can land on the desktop.
    """

    def __init__(self, counts_per_inch: float = 800.0, *, guard: bool = True) -> None:
        self.counts_per_mm = counts_per_inch / MM_PER_INCH
        self.guard = guard
        self.enabled = True
        self._rx = 0.0
        self._ry = 0.0
        self._lock = threading.Lock()
        self._down = False
        self.sent = [0, 0]
        self.clicks = 0

    def _allowed(self) -> bool:
        if self.enabled and self.guard and not cursor_hidden():
            self.enabled = False
        return self.enabled

    def disable(self) -> None:
        with self._lock:
            self.enabled = False

    def travel(self, right_mm: float, back_mm: float) -> None:
        """Mouse moved right and toward the user by these millimetres."""
        with self._lock:
            self._rx += right_mm * self.counts_per_mm
            self._ry += back_mm * self.counts_per_mm
            dx, dy = round(self._rx), round(self._ry)
            if (dx or dy) and self._allowed():
                self._rx -= dx
                self._ry -= dy
                self.sent[0] += dx
                self.sent[1] += dy
                move_counts(dx, dy)

    def button(self, down: bool) -> None:
        with self._lock:
            if down == self._down:
                return
            if down and not self._allowed():
                return
            self._down = down
            if down:
                self.clicks += 1
                press()
            else:
                release()


def bring_window_to_front(title_part: str) -> bool:
    """Raise and focus the top-level window whose title contains ``title_part``.

    Windows only lets the foreground app hand over focus, so an Alt key tap
    is sent first (the usual way to be allowed to call SetForegroundWindow).
    """
    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def on_window(hwnd: int, _: int) -> bool:
        length = user32.GetWindowTextLengthW(hwnd)
        if length and user32.IsWindowVisible(hwnd):
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if title_part in buffer.value:
                found.append(hwnd)
                return False
        return True

    user32.EnumWindows(on_window, 0)
    if not found:
        return False
    hwnd = found[0]
    VK_MENU, KEYEVENTF_KEYUP = 0x12, 0x0002
    user32.keybd_event(VK_MENU, 0, 0, 0)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    user32.SetForegroundWindow(hwnd)
    return user32.GetForegroundWindow() == hwnd


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    ]


def cursor_hidden() -> bool:
    """True while the system cursor is hidden, as it is under pointer lock."""
    info = _CURSORINFO(cbSize=ctypes.sizeof(_CURSORINFO))
    if not ctypes.windll.user32.GetCursorInfo(ctypes.byref(info)):
        return False
    CURSOR_SHOWING = 0x1
    return not (info.flags & CURSOR_SHOWING) or not info.hCursor


def press_escape() -> None:
    """A real Escape key press (releases pointer lock; ends an AimCrane run)."""
    VK_ESCAPE, KEYEVENTF_KEYUP = 0x1B, 0x0002
    ctypes.windll.user32.keybd_event(VK_ESCAPE, 0, 0, 0)
    ctypes.windll.user32.keybd_event(VK_ESCAPE, 0, KEYEVENTF_KEYUP, 0)
