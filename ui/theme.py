"""화면 색. 야간 경기(짙은 잔디 + 조명 노랑)와 형광펜(흑백 + 형광 노랑) 두 벌이고, 켜 둔 채로 바꿔 입는다.

화면을 그리는 곳에서는 C.INK처럼 쓴다. 지금 고른 벌의 색이 나온다.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Theme:
    name: str
    dark: bool
    BG: str  # 창 바탕
    PANEL: str  # 옆 판
    SURFACE: str  # 단추, 카드, 적는 칸
    INK: str
    DIM: str
    LINE: str
    EDGE: str
    ACCENT: str  # 주 단추와 고른 것
    ON_ACCENT: str
    ACCENT_HOVER: str
    ACCENT_PRESS: str
    WARN: str
    GOOD: str
    BAD: str
    HOVER: str
    PRESS: str
    OFF: str  # 못 누르는 단추
    OFF_LINE: str
    OFF_INK: str
    MAIN_OFF: str
    MAIN_OFF_INK: str
    MARK: str  # 켜진 탭
    MARK_INK: str
    SELECT: str  # 펼친 목록에서 가리키는 줄
    FOOT: str  # 재생 막대
    FOOT_INK: str
    FOOT_LINE: str
    FOOT_HOVER: str
    FOOT_BOX: str
    FOOT_OFF: str
    PLAY: str
    PLAY_INK: str
    PLAY_HOVER: str
    TRACK: str  # 시간 막대
    TRACK_ON: str
    SW_OFF: str  # 스위치
    SW_OFF_DOT: str
    SW_ON: str
    SW_ON_DOT: str
    UNSEEN: str  # 작전판에서 카메라에 안 보인 곳
    UNSEEN_LINE: str
    SCROLL: str
    CHECK: str  # 그림 파일 이름
    DOWN: str
    TINT: float  # 추천 목록에서 고른 줄의 바탕 진하기


NIGHT = Theme("야간", True, BG="#10231d", PANEL="#183229", SURFACE="#1d3a30", INK="#f3f1e4", DIM="#a9bdb2", LINE="#2f4d42", EDGE="#5f8072",
              ACCENT="#ffd02e", ON_ACCENT="#10231d", ACCENT_HOVER="#ffdb5c", ACCENT_PRESS="#e6b91c",
              WARN="#ffb454", GOOD="#7fd9a0", BAD="#ff8f86", HOVER="#25473b", PRESS="#2c5345",
              OFF="#152b24", OFF_LINE="#25433a", OFF_INK="#7d9c8d", MAIN_OFF="#2a4539", MAIN_OFF_INK="#93ab9f",
              MARK="#ffd02e", MARK_INK="#10231d", SELECT="#2c5345",
              FOOT="#0a1713", FOOT_INK="#f3f1e4", FOOT_LINE="#0a1713", FOOT_HOVER="#1d3a30", FOOT_BOX="#1d3a30", FOOT_OFF="#6f897d",
              PLAY="#ffd02e", PLAY_INK="#10231d", PLAY_HOVER="#ffdb5c", TRACK="#2f4d42", TRACK_ON="#ffd02e",
              SW_OFF="#48695c", SW_OFF_DOT="#10231d", SW_ON="#ffd02e", SW_ON_DOT="#10231d",
              UNSEEN="#b0c0b7", UNSEEN_LINE="#83988c", SCROLL="#48695c", CHECK="check_dark", DOWN="down_light", TINT=0.10)
MARKER = Theme("형광펜", False, BG="#eff0f0", PANEL="#ffffff", SURFACE="#ffffff", INK="#16181a", DIM="#585d61", LINE="#d5d8d9", EDGE="#8f9699",
               ACCENT="#16181a", ON_ACCENT="#ffffff", ACCENT_HOVER="#33373a", ACCENT_PRESS="#000000",
               WARN="#8f4a00", GOOD="#1b7040", BAD="#b3261e", HOVER="#f3f4f4", PRESS="#e3e5e5",
               OFF="#f2f3f3", OFF_LINE="#dfe2e2", OFF_INK="#7a8286", MAIN_OFF="#d3d7d8", MAIN_OFF_INK="#585d61",
               MARK="#ffe23d", MARK_INK="#16181a", SELECT="#fff3a6",
               FOOT="#ffffff", FOOT_INK="#16181a", FOOT_LINE="#d5d8d9", FOOT_HOVER="#eceeee", FOOT_BOX="#eff0f0", FOOT_OFF="#8a9296",
               PLAY="#16181a", PLAY_INK="#ffffff", PLAY_HOVER="#33373a", TRACK="#d5d8d9", TRACK_ON="#16181a",
               SW_OFF="#bcc1c3", SW_OFF_DOT="#ffffff", SW_ON="#16181a", SW_ON_DOT="#ffe23d",
               UNSEEN="#dbdfdf", UNSEEN_LINE="#a7afb1", SCROLL="#a9b1b5", CHECK="check_mark", DOWN="down", TINT=0.30)

# 발표할 때의 바탕은 영상보다 밝지 않아야 해서, 형광펜도 검은 바탕으로 바꾼다
_STAGE = {"야간": replace(NIGHT, BG="#0a1713", PANEL="#0a1713", FOOT="#10231d", FOOT_LINE="#10231d"),
          "형광펜": replace(NIGHT, name="형광펜", BG="#101112", PANEL="#101112", SURFACE="#26292b", INK="#f4f5f5", DIM="#adb3b6", LINE="#3a3e41",
                         EDGE="#757c80", ACCENT="#ffe23d", ON_ACCENT="#16181a", ACCENT_HOVER="#ffea75", ACCENT_PRESS="#e6c91f", HOVER="#33373a",
                         PRESS="#3f4447", OFF="#1d1f21", OFF_LINE="#2e3234", OFF_INK="#838b8f", MARK="#ffe23d", MARK_INK="#16181a", SELECT="#3f4447",
                         FOOT="#1b1d1f", FOOT_INK="#f4f5f5", FOOT_LINE="#1b1d1f", FOOT_HOVER="#33373a", FOOT_BOX="#33373a", FOOT_OFF="#7b8387",
                         PLAY="#ffe23d", PLAY_INK="#16181a", PLAY_HOVER="#ffea75", TRACK="#44494c", TRACK_ON="#ffe23d", SW_OFF="#5d6468",
                         SW_OFF_DOT="#16181a", SW_ON="#ffe23d", SW_ON_DOT="#16181a", UNSEEN="#bfc4c5", UNSEEN_LINE="#8d9598", SCROLL="#5d6468")}
_ALL = {t.name: t for t in (NIGHT, MARKER)}


class _Current:
    """지금 입고 있는 색"""
    theme = NIGHT

    def __getattr__(self, name):
        return getattr(self.theme, name)


C = _Current()
_note: Path | None = None  # 고른 모드를 적어 두는 파일


def start(note: Path):
    """지난번에 고른 모드로 시작한다."""
    global _note
    _note = note
    try:
        C.theme = _ALL.get(note.read_text(encoding="utf-8").strip(), NIGHT)
    except (OSError, ValueError):
        C.theme = NIGHT


def other() -> str:
    """지금 말고 다른 모드의 이름"""
    return next(n for n in _ALL if n != C.name)


def choose(name: str):
    C.theme = _ALL[name]
    if _note:
        try:
            _note.write_text(name, encoding="utf-8")
        except OSError:  # 다음에 켤 때 기본 모드로 뜰 뿐이라 알리지 않는다
            logging.warning("화면 모드를 기억하지 못함", exc_info=True)


def stage(on: bool):
    """발표를 시작하거나 끝낼 때"""
    C.theme = (_STAGE if on else _ALL)[C.name]
