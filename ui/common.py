from __future__ import annotations

import errno
import html
import logging
import re
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractButton, QApplication, QCheckBox, QGridLayout, QLabel, QPushButton, QStyle,
                               QStyleOptionButton, QWidget)

from core.analysis import Cancelled
from core.video_io import Stopped, VideoError
from core.youtube_source import SourceError

from . import theme
from .motion import Glide, crossfade
from .theme import C

LINE_NAMES = {"near_touch": "카메라 쪽 옆줄", "far_touch": "먼 쪽 옆줄", "halfway": "중앙선", "center_circle": "센터서클"}
for _s, _k in (("left", "왼쪽"), ("right", "오른쪽")):
    LINE_NAMES |= {f"{_s}_goal": f"{_k} 골라인", f"{_s}_box_front": f"{_k} 큰 네모(벌칙구역) 앞선",
                   f"{_s}_box_far": f"{_k} 큰 네모의 먼 쪽 선", f"{_s}_box_near": f"{_k} 큰 네모의 카메라 쪽 선",
                   f"{_s}_small_front": f"{_k} 작은 네모(골구역) 앞선", f"{_s}_small_far": f"{_k} 작은 네모의 먼 쪽 선",
                   f"{_s}_small_near": f"{_k} 작은 네모의 카메라 쪽 선", f"{_s}_arc": f"{_k} 큰 네모 앞 반원"}

LINE_NOW, LINE_DONE = "#ffd166", "#4cc9f0"  # 선 맞추기: 지금 고른 선, 이미 점을 찍은 선. 색은 이 둘만 쓴다


def add_point(marks: list, x: float, y: float, line: str):
    """영상에 찍은 점을 더한다. 프로그램이 미리 찍어 둔 점은 그 선을 직접 찍기 시작하면 지운다."""
    marks[:] = [m for m in marks if not (m.get("auto") and m["on"] == line)]
    marks.append({"image": [round(x, 1), round(y, 1)], "on": line})


def steps(line, marks: list, board: str, screen: str) -> str:
    """선 맞추기에서 할 일 세 가지. 지금 할 일만 진하게. line: 고른 선, marks: 이 장면에 찍은 점들"""
    count, given = sum(m["on"] == line and not m.get("auto") for m in marks), any(m.get("auto") for m in marks)
    now = 0 if not line else 1 if count < 2 else 2
    rows = (f"{board}에서 {'어긋난' if given else '맞출'} 선을 눌러요.",
            (f"{screen}에서 <span style='color:{LINE_NOW}; background:#13212b'>&nbsp;■&nbsp;</span> {LINE_NAMES[line]} 위를 2~4곳 눌러요. 서로 멀수록 정확해요."
             if line else f"{screen}에서 그 선 위를 2~4곳 눌러요."),
            "다른 선도 어긋났으면 똑같이 고쳐요." if given else f"{board}에서 다른 선을 골라 되풀이해요. 3개 이상이면 좋아요.")
    out = [f"<span style='color:{C.INK if k == now else C.DIM}; font-weight:{600 if k == now else 400}'>{k + 1}. {t}</span>" for k, t in enumerate(rows)]
    return "<br>".join([*out, f"<span style='color:{C.DIM}'>잘못 찍은 점은 오른쪽 클릭으로 지워요.</span>"])


ASSETS = Path(getattr(sys, "_MEIPASS", Path(__file__).parents[1])) / "assets"

# 글자 단계: 큰 제목 30, 제목 22, 작은 제목 15, 본문 14, 도움말 13. 제목과 숫자는 페이퍼로지, 나머지는 프리텐다드
FONTS = ["Pretendard JP", "Malgun Gothic", "Apple SD Gothic Neo"]
TITLE_FONTS = ["Paperlogy", *FONTS]
TITLE = "font-family:Paperlogy; font-size:22px; font-weight:700"  # 글 속에 넣는 제목

ICONS = {
    "back": "M15 5l-7 7 7 7", "prev": "M18 6v12l-8-6zM6 6v12", "next": "M6 6v12l8-6zM18 6v12", "play": "M7 4.500v15l12.500-7.500z",
    "pause": "M8 5v14M16 5v14", "field": "M3 6h18v12H3zM12 6v12M12 9.500a2.500 2.500 0 100 5 2.500 2.500 0 000-5",
    "screen": "M3 5h18v11H3zM8 20h8M12 16v4", "save": "M12 4v11M7.500 10.500L12 15l4.500-4.500M5 19.500h14",
    "tactic": "M5 17.500L10 7l9 4.500-5 6z", "player": "M12 12a3.600 3.600 0 100-7.200 3.600 3.600 0 000 7.200zM5 19.500c.8-3.400 3.500-5 7-5s6.200 1.600 7 5",
    "pen": "M5 19l1-4L16 5l3 3L9 18zM14 7l3 3", "team": "M4 7h16M4 12h16M4 17h16M9 5v4M15 10v4M8 15v4",
    "undo": "M8 6L4 10l4 4M4 10h10a5.500 5.500 0 010 11h-3", "redo": "M16 6l4 4-4 4M20 10H10a5.500 5.500 0 000 11h3",
    "merge": "M5 5c0 5 7 4 7 9v5M19 5c0 5-7 4-7 9", "split": "M12 5v5c0 4-6 4-6 9M12 10c0 4 6 4 6 9",
    "swap": "M5 9h13l-3.500-3.500M19 15H6l3.500 3.500", "trash": "M5 7h14M9 7V5h6v2M7 7l1 12h8l1-12",
    "place": "M5 5h14v14H5zM12 9v6M9 12h6", "from": "M6 5v14M10 12h9M15 8l4 4-4 4", "until": "M18 5v14M14 12H5M9 8l-4 4 4 4",
    "move": "M8 5a2.300 2.300 0 100 4.600 2.300 2.300 0 000-4.600M3.500 19c0-4 1.700-6 4.500-6s4.500 2 4.500 6M14 11h7M18 8l3 3-3 3",
    "arrow": "M5 19L19 5M10 5h9v9", "pass": "M5 19l3-3M10.500 13.500l3-3M16 8l3-3M12 5h7v7", "zone": "M12 6c5 0 8.500 2.500 8.500 6S17 18 12 18s-8.500-2.500-8.500-6S7 6 12 6z",
    "text": "M6 6h12M12 6v13", "grow": "M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7", "file": "M4 7h6l2 2h8v10H4z",
    "forward": "M9 5l7 7-7 7", "shield": "M12 4l7 2.500v5c0 4.500-3 7.500-7 9-4-1.500-7-4.500-7-9v-5z",
    "search": "M11 5a6 6 0 100 12 6 6 0 000-12M15.500 15.500L20 20", "check": "M5 12.500l4.500 4.500L19 7", "list": "M4 7h2M9 7h11M4 12h2M9 12h11M4 17h2M9 17h11",
    "info": "M12 3.500a8.500 8.500 0 100 17 8.500 8.500 0 000-17M12 11v5.500M12 7.500v.2",
    "links": "M4 17a2 2 0 104 0 2 2 0 00-4 0M10 7a2 2 0 104 0 2 2 0 00-4 0M16 15a2 2 0 104 0 2 2 0 00-4 0M7 15.300l4-6.600M13.200 8.600l3.500 4.800",
    "sun": "M12 8a4 4 0 100 8 4 4 0 000-8M12 2.500v2M12 19.500v2M2.500 12h2M19.500 12h2M5.300 5.300l1.400 1.400M17.300 17.300l1.400 1.400M5.300 18.700l1.400-1.400M17.300 6.700l1.400-1.400",
    "moon": "M19.500 14.500A8 8 0 119.500 4.500a6.300 6.300 0 0010 10z",
}


def _paint_icon(name: str, color: str, on: str, off: str, size: int) -> QIcon:
    out, ratio = QIcon(), max(1.0, QGuiApplication.primaryScreen().devicePixelRatio())
    for mode, state, c in ((QIcon.Normal, QIcon.Off, color), (QIcon.Normal, QIcon.On, on), (QIcon.Disabled, QIcon.Off, off)):
        fill = c if name == "play" else "none"
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{ICONS[name]}" fill="{fill}" stroke="{c}" '
               'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        pic = QPixmap(round(size * ratio), round(size * ratio))
        pic.fill(Qt.transparent)
        p = QPainter(pic)
        QSvgRenderer(QByteArray(svg.encode())).render(p)
        p.end()
        pic.setDevicePixelRatio(ratio)
        out.addPixmap(pic, mode, state)
    return out


_drawn: dict = {}  # (모양과 색 이름, 실제 색) → 아이콘
_made: dict = {}  # 아이콘의 고유 번호 → 만들 때 쓴 색 이름. 모드를 바꿀 때 같은 것을 새 색으로 다시 그린다


def icon(name: str, color="INK", on: str | None = None, off="OFF_INK", size: int = 22) -> QIcon:
    """선 아이콘. 색은 theme의 이름으로 적는다. on은 눌린 상태의 색"""
    want = name, color, on or color, off, size
    colors = tuple(getattr(C, c) for c in want[1:4])
    if (want, colors) not in _drawn:  # 지금은 같은 색이라도 이름이 다르면 다른 모드에서 달라지므로 따로 둔다
        out = _drawn[want, colors] = _paint_icon(name, *colors, size)
        _made[out.cacheKey()] = want
    return _drawn[want, colors]


def dress(app):
    """글꼴과 색을 프로그램 전체에 입힌다. 윈도우가 어두운 모드여도 같은 모습이 되게 한다."""
    for f in ("PretendardJP-Regular.otf", "PretendardJP-SemiBold.otf", "PretendardJP-Bold.otf", "Paperlogy-7Bold.ttf", "Paperlogy-8ExtraBold.ttf"):
        QFontDatabase.addApplicationFont(str(ASSETS / f))
    app.setStyle("Fusion")
    f = QFont()
    f.setFamilies(FONTS)
    f.setPixelSize(14)
    f.setHintingPreference(QFont.PreferNoHinting)  # 윈도우 기본값은 가로획을 다듬지 않아 굵기가 들쭉날쭉하고 곡선이 계단처럼 보인다
    app.setFont(f)
    _colour(app)


def _colour(app):
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark if C.dark else Qt.ColorScheme.Light)
    colors = QPalette()
    for role, c in ((QPalette.Window, C.BG), (QPalette.Base, C.SURFACE), (QPalette.Button, C.SURFACE), (QPalette.Text, C.INK),
                    (QPalette.WindowText, C.INK), (QPalette.ButtonText, C.INK), (QPalette.Highlight, C.ACCENT),
                    (QPalette.HighlightedText, C.ON_ACCENT), (QPalette.PlaceholderText, C.OFF_INK)):
        colors.setColor(role, QColor(c))
    app.setPalette(colors)
    app.setStyleSheet(re.sub(r"\b[A-Z][A-Z_]+\b", lambda m: str(getattr(C, m[0], m[0])), STYLE).replace("ASSETS", ASSETS.as_posix()))


def recolour():
    """theme에서 고른 색을 켜져 있는 화면 모두에 다시 입힌다."""
    app = QApplication.instance()
    _colour(app)
    for w in app.allWidgets():
        if isinstance(w, QAbstractButton) and w.icon().cacheKey() in _made:
            w.setIcon(icon(*_made[w.icon().cacheKey()]))
    for w in app.allWidgets():
        if hasattr(w, "retheme"):  # 글 속에 색을 적어 둔 화면은 글을 다시 만든다
            w.retheme()


def switch_mode(window):
    """야간과 형광펜을 서로 바꾼다."""
    def change():
        theme.choose(theme.other())
        recolour()
    crossfade(window, change, 260)


def _name_mode(button):
    """단추에 바꿀 모드의 이름과 그림을 붙인다. '형광펜'은 그리는 도구로 알아듣기 쉬워 화면이 어떻게 되는지로 부른다."""
    dark = theme.other() == "야간"
    button.setText("어두운 화면" if dark else "밝은 화면")
    button.setIcon(icon("moon" if dark else "sun", on="MARK_INK"))
    button.setToolTip("화면을 야간 경기 색으로 바꿔요. 어두운 바탕이라 영상이 돋보여요." if dark else "화면을 형광펜 색으로 바꿔요. 밝은 바탕이라 환한 곳에서 보기 좋아요.")


def mode_button(button):
    """button을 모드 변경 단추로 만든다."""
    button.retheme = lambda: _name_mode(button)
    button.retheme()
    button.clicked.connect(lambda: switch_mode(button.window()))
    return button


class Switch(QCheckBox):
    """밀어서 켜고 끄는 스위치. 누르는 방법과 이름은 체크 상자와 같다."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **{"objectName": "switch", **kw})
        self.slide = Glide(self, self.update, 150, float(self.isChecked()))
        self.toggled.connect(lambda on: self.slide.to(float(on)) if self.isVisible() else self.slide.put(float(on)))

    def paintEvent(self, _):
        o = QStyleOptionButton()
        self.initStyleOption(o)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        at = QRectF(self.style().subElementRect(QStyle.SE_CheckBoxIndicator, o, self))
        k, r = self.slide.value, at.height() / 2
        mix = lambda a, b: QColor.fromRgbF(*(x + (y - x) * k for x, y in zip(QColor(a).getRgbF()[:3], QColor(b).getRgbF()[:3])))
        p.setOpacity(1 if self.isEnabled() else 0.4)
        p.setPen(Qt.NoPen)
        p.setBrush(mix(C.SW_OFF, C.SW_ON))
        p.drawRoundedRect(at, r, r)
        p.setBrush(mix(C.SW_OFF_DOT, C.SW_ON_DOT))
        p.drawEllipse(QPointF(at.left() + r + (at.width() - 2 * r) * k, at.center().y()), r - 4, r - 4)
        if self.hasFocus() and o.state & QStyle.State_KeyboardFocusChange:
            p.setPen(QPen(QColor(C.INK), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(at.adjusted(1, 1, -1, -1), r - 1, r - 1)
        p.setOpacity(1)
        o.rect = self.style().subElementRect(QStyle.SE_CheckBoxContents, o, self)
        self.style().drawControl(QStyle.CE_CheckBoxLabel, o, p, self)


class Text(QLabel):
    """여러 줄로 이어지는 글. 한글이 답답하지 않게 줄 사이를 넓힌다."""

    def __init__(self, text="", **kw):
        super().__init__(**{"wordWrap": True, "textFormat": Qt.RichText, **kw})
        self.setText(text)

    def setText(self, text: str):
        self._said = text
        rich = text if re.search(r"</?[a-z]+[^<>]*>", text) else html.escape(text).replace("\n", "<br>")
        super().setText(f"<div style='line-height:126%'>{rich}</div>" if text else "")

    def text(self) -> str:
        return self._said


class _Note(QWidget):
    """모서리가 둥근 쪽지. 따로 뜨는 창이라 스타일시트의 바탕이 칠해지지 않아 직접 칠한다."""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(C.EDGE), 1))
        p.setBrush(QColor(C.SURFACE))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 14, 14)


class InfoButton(QPushButton):
    """누르면 설명 쪽지가 뜨는 i 단추. 쪽지는 바깥을 누르거나 Esc를 누르면 닫힌다."""
    WIDE = 340

    def __init__(self, title: str, tell):
        """tell()은 [(이름, 설명), …]. 열 때마다 불러 지금 장면에 맞는 말을 보여준다. 이름이 비면 설명만 적는다."""
        super().__init__(objectName="info", icon=icon("info", "DIM"), toolTip=title, accessibleName=title)
        self.setCursor(Qt.PointingHandCursor)
        self.title, self.tell, self.note = title, tell, None
        self.clicked.connect(self.open)

    def open(self):
        note = self.note = _Note(self, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        note.setAttribute(Qt.WA_TranslucentBackground)
        note.setAttribute(Qt.WA_DeleteOnClose)
        note.setAttribute(Qt.WA_NoMouseReplay)  # 열린 채로 단추를 다시 누르면 닫히기만 한다
        g = QGridLayout(note)
        g.setContentsMargins(20, 16, 20, 18)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(8)
        g.setColumnStretch(1, 1)
        g.addWidget(QLabel(self.title, objectName="h3"), 0, 0, 1, 2)
        for n, (name, text) in enumerate(self.tell(), 1):
            say = Text(text, objectName="dim")
            if name:
                g.addWidget(QLabel(name), n, 0, Qt.AlignTop)
                g.addWidget(say, n, 1)
            else:
                g.addWidget(say, n, 0, 1, 2)
        note.setFixedWidth(self.WIDE)
        note.setFixedHeight(g.totalHeightForWidth(self.WIDE))
        room, at = self.screen().availableGeometry(), self.mapToGlobal(self.rect().bottomLeft())
        x = max(room.left() + 8, min(at.x(), room.right() - note.width() - 8))
        y = at.y() + 6 if at.y() + 6 + note.height() < room.bottom() else self.mapToGlobal(self.rect().topLeft()).y() - note.height() - 6
        note.move(x, y)
        note.show()


def tabular(w):
    """숫자마다 너비를 같게 해서, 값이 바뀌어도 자리가 흔들리지 않게 한다."""
    f = w.font()
    f.setFeature(QFont.Tag("tnum"), 1)
    w.setFont(f)
    return w


def restyle(w):
    """objectName을 바꾼 뒤 모양을 다시 입힌다."""
    w.style().unpolish(w)
    w.style().polish(w)


STYLE = """
* { font-family: 'Pretendard JP', 'Malgun Gothic', 'Apple SD Gothic Neo'; font-size: 14px; color: INK; }
QWidget#root, QStackedWidget#root, QDialog, QMessageBox, QWidget#scene { background: BG; }
QWidget#surface { background: PANEL; }
QFrame#card { background: SURFACE; border-radius: 16px; }
QFrame#rule { background: LINE; border: none; min-height: 1px; max-height: 1px; }
QWidget#foot { background: FOOT; border-top: 1px solid FOOT_LINE; }
QLabel#h1, QLabel#h2, QLabel#num, QLabel#clock, QPushButton#main, QPushButton#play { font-family: 'Paperlogy', 'Pretendard JP', 'Malgun Gothic'; }
QLabel#h1 { font-size: 30px; font-weight: 800; }
QLabel#h2 { font-size: 22px; font-weight: 700; }
QLabel#h3 { font-size: 15px; font-weight: 600; }
QLabel#dim { color: DIM; }
QLabel#small { color: DIM; font-size: 13px; }
QLabel#warn { color: WARN; }
QLabel#num { font-size: 26px; font-weight: 700; }
QLabel#clock { color: FOOT_INK; font-size: 18px; font-weight: 700; }

QPushButton { background: SURFACE; border: 1px solid LINE; border-radius: 18px; padding: 9px 18px; icon-size: 18px; }
QPushButton:hover { border-color: EDGE; background: HOVER; }
QPushButton:pressed { background: PRESS; }
QPushButton:checked { background: MARK; border-color: MARK; color: MARK_INK; font-weight: 600; }
QPushButton:disabled { color: OFF_INK; background: OFF; border-color: OFF_LINE; }
QPushButton:focus { border-color: ACCENT; }
QPushButton#main { background: ACCENT; border-color: ACCENT; color: ON_ACCENT; font-size: 16px; font-weight: 700; border-radius: 22px; min-height: 26px; }
QPushButton#main:hover { background: ACCENT_HOVER; }
QPushButton#main:pressed { background: ACCENT_PRESS; }
QPushButton#main:focus { border: 2px solid INK; }
QPushButton#main:disabled { background: MAIN_OFF; border: 1px solid MAIN_OFF; color: MAIN_OFF_INK; }
QPushButton#quiet { background: transparent; border: 1px solid transparent; }
QPushButton#quiet:hover { background: HOVER; }
QPushButton#quiet:pressed { background: PRESS; }
QPushButton#quiet:focus { border-color: ACCENT; }
QPushButton#info { background: transparent; border: 1px solid transparent; border-radius: 15px; padding: 0; min-width: 28px; max-width: 28px; min-height: 28px; max-height: 28px; }
QPushButton#info:hover { background: HOVER; }
QPushButton#info:pressed { background: PRESS; }
QPushButton#info:focus { border-color: ACCENT; }
QPushButton#text { background: transparent; border: none; border-radius: 0; padding: 9px 0; color: DIM; text-align: left; }
QPushButton#text:hover, QPushButton#text:focus { color: INK; text-decoration: underline; }
QPushButton#text:disabled { color: OFF_INK; }
QPushButton#row { background: transparent; border: none; border-top: 1px solid LINE; border-radius: 0; text-align: left; padding: 11px 4px; }
QPushButton#row:hover { background: HOVER; }
QPushButton#row:focus { background: SELECT; }
QPushButton#row:disabled { color: OFF_INK; }

QToolButton#nav { background: transparent; border: 1px solid transparent; border-radius: 14px; font-size: 13px; padding: 5px 0 4px 0; }
QToolButton#nav:hover { background: HOVER; }
QToolButton#nav:pressed { background: PRESS; }
QToolButton#nav:checked { background: MARK; color: MARK_INK; font-weight: 600; }
QToolButton#nav:disabled { color: OFF_INK; }
QToolButton#nav:focus { border-color: ACCENT; }

QWidget#foot QToolButton#nav { color: FOOT_INK; }
QWidget#foot QToolButton#nav:hover { background: FOOT_HOVER; }
QWidget#foot QToolButton#nav:checked { background: MARK; color: MARK_INK; }
QWidget#foot QPushButton { background: transparent; border: 1px solid transparent; color: FOOT_INK; }
QWidget#foot QPushButton:hover, QWidget#foot QPushButton:pressed { background: FOOT_HOVER; }
QWidget#foot QPushButton:focus { border-color: EDGE; }
QWidget#foot QPushButton:disabled { color: FOOT_OFF; }
QWidget#foot QPushButton#play { background: PLAY; color: PLAY_INK; font-size: 17px; font-weight: 700; border-radius: 23px; padding: 0; }
QWidget#foot QPushButton#play:hover { background: PLAY_HOVER; }
QWidget#foot QPushButton#play:focus { border: 2px solid FOOT_INK; }
QWidget#foot QLabel, QWidget#foot QCheckBox { color: FOOT_INK; }
QWidget#foot QCheckBox:disabled { color: FOOT_OFF; }
QWidget#foot QComboBox { background: FOOT_BOX; border-color: FOOT_BOX; color: FOOT_INK; }
QWidget#foot QComboBox:hover { border-color: EDGE; }

QLineEdit, QComboBox, QDoubleSpinBox { background: SURFACE; border: 1px solid EDGE; border-radius: 12px; padding: 8px 12px;
    selection-background-color: MARK; selection-color: MARK_INK; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border-color: ACCENT; }
QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled { color: OFF_INK; background: OFF; border-color: LINE; }
QComboBox { padding-right: 26px; }
QComboBox::drop-down { border: none; width: 28px; }
QComboBox::down-arrow { image: url(ASSETS/DOWN.png); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: SURFACE; color: INK; border: 1px solid EDGE; outline: none; padding: 4px;
    selection-background-color: SELECT; selection-color: INK; }
QComboBox QAbstractItemView::item { min-height: 32px; color: INK; }
QCheckBox { spacing: 9px; min-height: 34px; }
QCheckBox:disabled { color: OFF_INK; }
QCheckBox::indicator { width: 24px; height: 24px; border: 2px solid EDGE; border-radius: 14px; background: SURFACE; }
QCheckBox::indicator:hover { border-color: ACCENT; }
QCheckBox::indicator:checked { background: ACCENT; border-color: ACCENT; image: url(ASSETS/CHECK.png); }
QCheckBox::indicator:disabled { border-color: LINE; }
QCheckBox::indicator:checked:disabled { background: MAIN_OFF; border-color: MAIN_OFF; }
QCheckBox#switch::indicator, QCheckBox#switch::indicator:checked { width: 40px; height: 24px; border: none; background: transparent; image: none; }

QMenu { background: SURFACE; border: 1px solid EDGE; padding: 5px; }
QMenu::item { padding: 9px 20px; }
QMenu::item:selected { background: SELECT; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { background: SURFACE; border: 2px solid SURFACE; border-radius: 16px; margin: 0 6px 8px 0; }
QListWidget::item:hover { border-color: EDGE; }
QListWidget::item:selected { border-color: ACCENT; }
QProgressBar { background: TRACK; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }
QProgressBar::chunk { background: TRACK_ON; border-radius: 3px; }
QSplitter::handle { background: BG; }
QScrollArea, QScrollArea > QWidget > QWidget#surface { background: PANEL; border: none; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: SCROLL; border-radius: 4px; min-height: 36px; margin: 1px; }
QScrollBar::handle:vertical:hover { background: EDGE; }
QScrollBar:horizontal { height: 0; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QToolTip { background: INK; color: BG; border: none; padding: 7px 9px; }
"""  # 대문자 이름은 입힐 때 theme의 색으로 바뀐다


def save_trouble(exc: OSError) -> str:
    """저장하지 못한 까닭을 쉬운 말로"""
    if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
        return "디스크에 남은 공간이 없어요. 필요 없는 파일을 지워 주세요."
    if isinstance(exc, PermissionError):
        return "저장 폴더에 쓸 수 없어요. 다른 프로그램이 그 파일을 열어 두었는지 확인해 주세요."
    return "저장 폴더를 찾을 수 없거나 쓸 수 없어요. 문서 폴더를 확인해 주세요."


class Job(QThread):
    """창이 멈추지 않게 오래 걸리는 일을 뒤에서 한다. fn(job)의 결과를 done으로 알린다."""

    progress = Signal(object, str)  # (0~1 또는 None, 설명)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn, self.cancelled = fn, False

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            out = self._fn(self)
        except (Cancelled, Stopped):
            return
        except (SourceError, VideoError, ValueError, FileNotFoundError) as exc:
            logging.warning("%s", traceback.format_exc())
            message = str(exc)
        except MemoryError:
            message = "컴퓨터 메모리가 부족해요. 다른 프로그램을 닫거나 더 짧은 구간으로 시도해 주세요."
        except Exception as exc:
            logging.error("%s", traceback.format_exc())
            message = "저장하지 못했어요. " + save_trouble(exc) if isinstance(exc, OSError) and (
                exc.errno == errno.ENOSPC or isinstance(exc, PermissionError) and exc.filename) else \
                 f"예상하지 못한 문제가 생겼어요.\n({type(exc).__name__}: {str(exc)[:200]})"
        else:
            if not self.cancelled:
                self.done.emit(out)
            return
        if not self.cancelled:
            self.failed.emit(message)
