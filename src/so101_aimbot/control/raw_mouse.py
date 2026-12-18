"""Counts from one physical mouse, read with the Windows Raw Input API.

The arm holds a real mouse, so its sensor measures where the mouse actually
went on the pad, at 1 kHz and 1/800 inch. Raw Input delivers each report
with the device it came from, so the arm's mouse can be told apart from the
mouse on the desk, and RIDEV_INPUTSINK keeps the reports coming while the
game window has focus. Other programs (the game's pointer lock included)
still get the same input.

``python -m so101_aimbot.control.raw_mouse`` lists the mice Windows sees and,
with ``--watch SECONDS``, prints the counts of the configured one.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import ctypes
import ctypes.wintypes as wt
import sys
import threading
import time

RIM_TYPEMOUSE = 0
RID_INPUT = 0x10000003
RIDI_DEVICENAME = 0x20000007
RIDEV_REMOVE = 0x00000001
RIDEV_INPUTSINK = 0x00000100
WM_INPUT = 0x00FF
WM_QUIT = 0x0012
HWND_MESSAGE = -3
MOUSE_MOVE_ABSOLUTE = 0x01
RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002


class _RAWINPUTDEVICELIST(ctypes.Structure):
    _fields_ = [("hDevice", wt.HANDLE), ("dwType", wt.DWORD)]


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wt.USHORT),
        ("usUsage", wt.USHORT),
        ("dwFlags", wt.DWORD),
        ("hwndTarget", wt.HWND),
    ]


class _RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", wt.DWORD),
        ("dwSize", wt.DWORD),
        ("hDevice", wt.HANDLE),
        ("wParam", wt.WPARAM),
    ]


class _BUTTONS(ctypes.Structure):
    _fields_ = [("usButtonFlags", wt.USHORT), ("usButtonData", wt.USHORT)]


class _BUTTONS_UNION(ctypes.Union):
    _fields_ = [("ulButtons", wt.ULONG), ("s", _BUTTONS)]


class _RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", wt.USHORT),
        ("u", _BUTTONS_UNION),
        ("ulRawButtons", wt.ULONG),
        ("lLastX", wt.LONG),
        ("lLastY", wt.LONG),
        ("ulExtraInformation", wt.ULONG),
    ]


class _RAWINPUT(ctypes.Structure):
    _fields_ = [("header", _RAWINPUTHEADER), ("mouse", _RAWMOUSE)]


def _user32() -> ctypes.WinDLL:
    if sys.platform != "win32":
        raise RuntimeError("Raw mouse counts need Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetRawInputDeviceList.argtypes = [ctypes.c_void_p, ctypes.POINTER(wt.UINT), wt.UINT]
    user32.GetRawInputDeviceList.restype = wt.UINT
    user32.GetRawInputDeviceInfoW.argtypes = [wt.HANDLE, wt.UINT, ctypes.c_void_p, ctypes.POINTER(wt.UINT)]
    user32.GetRawInputDeviceInfoW.restype = wt.UINT
    user32.RegisterRawInputDevices.argtypes = [ctypes.c_void_p, wt.UINT, wt.UINT]
    user32.RegisterRawInputDevices.restype = wt.BOOL
    user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, ctypes.c_void_p, ctypes.POINTER(wt.UINT), wt.UINT]
    user32.GetRawInputData.restype = wt.UINT
    user32.CreateWindowExW.argtypes = [
        wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
    ]
    user32.CreateWindowExW.restype = wt.HWND
    user32.DestroyWindow.argtypes = [wt.HWND]
    user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
    user32.GetMessageW.restype = wt.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
    user32.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM]
    user32.PostThreadMessageW.restype = wt.BOOL
    return user32


def list_mice() -> list[tuple[int, str]]:
    """(handle, device path) for every mouse Windows reports, e.g. ``\\\\?\\HID#VID_1038&PID_183A...``."""
    user32 = _user32()
    count = wt.UINT(0)
    size = ctypes.sizeof(_RAWINPUTDEVICELIST)
    user32.GetRawInputDeviceList(None, ctypes.byref(count), size)
    devices = (_RAWINPUTDEVICELIST * max(1, count.value))()
    got = user32.GetRawInputDeviceList(devices, ctypes.byref(count), size)
    if got == 0xFFFFFFFF:
        raise OSError(ctypes.get_last_error(), "GetRawInputDeviceList failed")
    mice = []
    for dev in devices[:got]:
        if dev.dwType != RIM_TYPEMOUSE:
            continue
        chars = wt.UINT(0)
        user32.GetRawInputDeviceInfoW(dev.hDevice, RIDI_DEVICENAME, None, ctypes.byref(chars))
        buf = ctypes.create_unicode_buffer(chars.value + 1)
        user32.GetRawInputDeviceInfoW(dev.hDevice, RIDI_DEVICENAME, buf, ctypes.byref(chars))
        mice.append((int(dev.hDevice or 0), buf.value))
    return mice


class RawMouseCounter:
    """Running totals of one mouse's raw x/y counts (x right, y toward the user)."""

    def __init__(self, device: str) -> None:
        """``device`` is a case-insensitive part of the device path, e.g. ``VID_1038&PID_183A``."""
        self.device = device
        self._handles: set[int] = set()
        self._lock = threading.Lock()
        self._x = 0
        self._y = 0
        self._t = 0.0
        self.reports = 0
        # Time and (x, y) totals of every report of a round, to look up the
        # totals at a past time and for the miss check.
        self._times: list[float] = []
        self._totals: list[tuple[int, int]] = []
        # (time, +1 left button down / -1 up) as the mouse reported them.
        self._buttons: collections.deque[tuple[float, int]] = collections.deque(maxlen=10_000)
        # Times of the latest left-button press and release (0 before any).
        self.last_down_t = 0.0
        self.last_up_t = 0.0
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self._error: BaseException | None = None

    def start(self, timeout_s: float = 2.0) -> None:
        if self._thread is not None:
            return
        mice = list_mice()
        wanted = self.device.lower()
        self._handles = {h for h, name in mice if wanted in name.lower()}
        if not self._handles:
            names = "\n  ".join(name for _, name in mice) or "(none)"
            raise RuntimeError(
                f"No mouse matching {self.device!r} for count feedback. Mice found:\n  {names}\n"
                "Set count_feedback.device in configs/robot.yaml, or remove count_feedback to run without it."
            )
        self._thread = threading.Thread(target=self._run, name="raw-mouse", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            raise RuntimeError("Raw mouse reader did not start")
        if self._error is not None:
            raise RuntimeError(f"Raw mouse reader failed: {self._error}")

    def stop(self) -> None:
        if self._thread is None:
            return
        _user32().PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self._thread.join(timeout=2.0)
        self._thread = None

    def read(self) -> tuple[int, int, float]:
        """Total x and y counts since start, and the time of the last report (perf_counter)."""
        with self._lock:
            return self._x, self._y, self._t

    def history(self) -> list[tuple[float, int, int]]:
        with self._lock:
            return [(t, x, y) for t, (x, y) in zip(self._times, self._totals)]

    def buttons(self) -> list[tuple[float, int]]:
        with self._lock:
            return list(self._buttons)

    def counts_at(self, t: float) -> tuple[int, int]:
        """Total x and y counts as they stood at perf_counter time ``t`` (within the last few seconds)."""
        with self._lock:
            i = bisect.bisect_right(self._times, t)
            return self._totals[i - 1] if i > 0 else (0, 0)

    def __enter__(self) -> RawMouseCounter:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def _run(self) -> None:
        user32 = _user32()
        hwnd = None
        try:
            self._thread_id = ctypes.WinDLL("kernel32").GetCurrentThreadId()
            hwnd = user32.CreateWindowExW(0, "STATIC", "so101 raw mouse", 0, 0, 0, 0, 0,
                                          wt.HWND(HWND_MESSAGE), None, None, None)
            if not hwnd:
                raise OSError(ctypes.get_last_error(), "CreateWindowExW failed")
            rid = _RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)
            if not user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(rid)):
                raise OSError(ctypes.get_last_error(), "RegisterRawInputDevices failed")
        except BaseException as error:  # noqa: BLE001
            self._error = error
            self._ready.set()
            return
        self._ready.set()

        header_size = ctypes.sizeof(_RAWINPUTHEADER)
        buf = ctypes.create_string_buffer(256)
        msg = wt.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_INPUT:
                    size = wt.UINT(ctypes.sizeof(buf))
                    got = user32.GetRawInputData(wt.HANDLE(msg.lParam), RID_INPUT, buf,
                                                 ctypes.byref(size), header_size)
                    if got not in (0, 0xFFFFFFFF):
                        raw = _RAWINPUT.from_buffer_copy(buf)
                        if (raw.header.dwType == RIM_TYPEMOUSE
                                and int(raw.header.hDevice or 0) in self._handles
                                and not raw.mouse.usFlags & MOUSE_MOVE_ABSOLUTE):
                            now = time.perf_counter()
                            flags = raw.mouse.u.s.usButtonFlags
                            with self._lock:
                                if raw.mouse.lLastX or raw.mouse.lLastY:
                                    self._x += raw.mouse.lLastX
                                    self._y += raw.mouse.lLastY
                                    self._t = now
                                    self.reports += 1
                                    self._times.append(now)
                                    self._totals.append((self._x, self._y))
                                if flags & RI_MOUSE_LEFT_BUTTON_DOWN:
                                    self._buttons.append((now, 1))
                                    self.last_down_t = now
                                if flags & RI_MOUSE_LEFT_BUTTON_UP:
                                    self._buttons.append((now, -1))
                                    self.last_up_t = now
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            remove = _RAWINPUTDEVICE(0x01, 0x02, RIDEV_REMOVE, None)
            user32.RegisterRawInputDevices(ctypes.byref(remove), 1, ctypes.sizeof(remove))
            user32.DestroyWindow(hwnd)


def main() -> None:
    from so101_aimbot.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--watch", type=float, default=0.0, help="Print counts for this many seconds.")
    args = parser.parse_args()
    device = str((load_config("robot").get("count_feedback") or {}).get("device", ""))
    for _, name in list_mice():
        mark = "*" if device and device.lower() in name.lower() else " "
        print(f"{mark} {name}")
    if args.watch > 0:
        with RawMouseCounter(device) as counter:
            end = time.perf_counter() + args.watch
            while time.perf_counter() < end:
                time.sleep(0.25)
                x, y, _ = counter.read()
                print(f"x {x:+6d}  y {y:+6d}  reports {counter.reports}")


if __name__ == "__main__":
    main()
