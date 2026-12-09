"""Read a board from a window on screen and show the engine's recommendation.

    python -m bgengine assist --profile gui                      # our own window
    python -m bgengine assist --profile my.npz --window "Title"  # another permitted app

Read-only: it looks at pixels and shows text in its own separate window. It never
clicks, types or draws over the other program. Web browsers and backgammon-cash
are refused (PLATFORM_POLICY.md). Use it only where assistance is allowed.
The window must be visible and not covered. Windows only.
"""
import ctypes
import os
from ctypes import wintypes

import numpy as np

from . import boardread
from .engine import Engine
from .xgid import to_xgid

BROWSERS = ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "iexplore.exe",
            "chromium.exe", "arc.exe", "msedgewebview2.exe")


def dpi_aware():
    """Make window coordinates and screen pixels agree on scaled displays. Call before any window."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass


def refusal(title, process):
    """Why this window must not be read, or None."""
    squashed = "".join(c for c in title.lower() if c.isalnum())
    if "backgammoncash" in squashed or "backgammoncash" in process.lower().replace("-", ""):
        return "backgammon-cash forbids helper programs"
    if process.lower() in BROWSERS:
        return "web browser windows are not read (online platforms generally forbid assistance)"
    return None


def _process_name(hwnd):
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(0x1000, False, pid.value)       # query limited information
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        ok = kernel32.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, buf, ctypes.byref(size))
        return os.path.basename(buf.value) if ok else ""
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(handle))


def _windows(parent=None):
    """Visible top-level windows, or the visible children of one."""
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def add(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    if parent is None:
        user32.EnumWindows(add, 0)
    else:
        user32.EnumChildWindows(wintypes.HWND(parent), add, 0)
    return found


def _title(hwnd):
    buf = ctypes.create_unicode_buffer(512)
    ctypes.windll.user32.GetWindowTextW(wintypes.HWND(hwnd), buf, len(buf))
    return buf.value


def _client(hwnd):
    """Client area in screen pixels: left, top, width, height."""
    user32 = ctypes.windll.user32
    rect, origin = wintypes.RECT(), wintypes.POINT()
    user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect))
    user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin))
    return origin.x, origin.y, rect.right, rect.bottom


def find_window(title):
    """The one window whose title starts with `title`; raises if refused or ambiguous."""
    matches = [h for h in _windows() if _title(h).lower().startswith(title.lower())]
    if not matches:
        raise ValueError(f"no visible window titled {title!r}")
    if len(matches) > 1:
        raise ValueError(f"{len(matches)} windows start with {title!r}: " + "; ".join(map(_title, matches)))
    why = refusal(_title(matches[0]), _process_name(matches[0]))
    if why:
        raise ValueError(why)
    return matches[0]


def board_area(hwnd, aspect, board=None):
    """Screen region of the board. board: X Y W H inside the window. Without it, the
    window or the child control whose shape matches the profile."""
    left, top, width, height = _client(hwnd)
    if board:
        return {"left": left + board[0], "top": top + board[1], "width": board[2], "height": board[3]}
    areas = [(left, top, width, height)] + [_client(c) for c in _windows(hwnd)]
    fits = [a for a in areas if a[2] > 100 and a[3] > 100 and abs(a[2] / a[3] / aspect - 1) < 0.03]
    if not fits:
        raise ValueError("cannot find the board in that window; give --board X Y W H")
    left, top, width, height = max(fits, key=lambda a: a[2] * a[3])
    # a Tk canvas has a 2 px focus border around the drawing
    return {"left": left, "top": top, "width": width, "height": height}


def grab(screen, region):
    shot = screen.grab(region)
    return np.frombuffer(shot.rgb, np.uint8).reshape(shot.height, shot.width, 3)


class Advisor:
    """Turns readings into advice; analyses only a position seen twice running."""

    def __init__(self, engine, settings=None, ply=1):
        self.engine, self.settings, self.ply = engine, settings or {}, ply
        self.last = self.shown = None

    def update(self, reading):
        """New text to show, or None to keep what is there."""
        if reading.board is None or reading.warnings:
            self.last = self.shown = None
            return "Cannot read the board reliably:\n" + "\n".join(reading.warnings)
        key = (reading.board.tobytes(), reading.dice, reading.cube, reading.owner)
        stable, self.last = key == self.last, key
        if not stable or key == self.shown:
            return None
        self.shown = key
        cs = boardread.cube_state(reading, **self.settings)
        try:
            from .board import validate
            validate(reading.board)
            text = self.engine.report(reading.board, cs, reading.dice, ply=self.ply)
        except ValueError as e:
            return f"The position read is not playable: {e}"
        return to_xgid(reading.board, cs, reading.dice) + "\n\n" + text


def run(profile_name, window=None, board=None, settings=None, ply=1, model=None, interval=1.0):
    import tkinter as tk

    import mss
    dpi_aware()
    profile = boardread.Profile.load(profile_name)
    title = window or profile.layout.get("window")
    if not title:
        raise ValueError("give --window TITLE")
    hwnd = find_window(title)
    advisor = Advisor(Engine(model), settings, ply)
    root = tk.Tk()
    root.title("Position advisor")
    text = tk.Text(root, width=86, height=18, font=("Consolas", 10), wrap="word")
    text.pack(fill="both", expand=True)
    screen = mss.MSS()

    def tick():
        try:
            if refusal(_title(hwnd), _process_name(hwnd)):
                raise ValueError("this window may no longer be read")
            out = advisor.update(boardread.read(grab(screen, board_area(hwnd, profile.layout["aspect"], board)),
                                                profile))
        except (ValueError, OSError, mss.ScreenShotError) as e:
            advisor.last = advisor.shown = None
            out = str(e)
        if out is not None and out != text.get("1.0", "end-1c"):
            text.delete("1.0", "end")
            text.insert("end", out)
        root.after(int(interval * 1000), tick)

    tick()
    root.mainloop()
