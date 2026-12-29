"""같은 저장 폴더로 프로그램을 두 번 켜지 않게 한다. 두 창이 서로의 기록을 덮어쓰기 때문."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QLockFile


def claim(root: Path) -> tuple[QLockFile | None, int | None]:
    """(쥐고 있을 자물쇠, 이미 켜진 프로그램의 번호). 자물쇠를 만들 수 없는 폴더면 막지 않는다."""
    lock = QLockFile(str(Path(root) / "기록" / "켜져 있음.lock"))
    lock.setStaleLockTime(0)  # 오래 켜 두어도 풀리지 않는다. 갑자기 꺼졌으면 Qt가 알아서 푼다
    if lock.tryLock(100):
        return lock, None
    if lock.error() != QLockFile.LockError.LockFailedError:
        return lock, None
    return None, lock.getLockInfo()[0]


def show_window(pid: int) -> bool:
    """이미 켜진 프로그램의 창을 앞으로 가져온다. 못 하면 False"""
    if sys.platform != "win32" or not pid:
        return False
    import ctypes
    from ctypes import wintypes
    user, found = ctypes.WinDLL("user32"), []
    call = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = call, wintypes.LPARAM
    user.GetWindowThreadProcessId.argtypes = wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    for name in ("IsWindowVisible", "IsIconic", "SetForegroundWindow", "GetWindowTextLengthW"):
        getattr(user, name).argtypes = wintypes.HWND,
    user.ShowWindow.argtypes = wintypes.HWND, ctypes.c_int

    def look(hwnd, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(hwnd) and user.GetWindowTextLengthW(hwnd):
            found.append(hwnd)
        return True

    user.EnumWindows(call(look), 0)
    if not found:
        return False
    if user.IsIconic(found[0]):
        user.ShowWindow(found[0], 9)  # 작업 표시줄에 내려가 있으면 펼친다
    return bool(user.SetForegroundWindow(found[0]))
