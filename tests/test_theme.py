"""두 가지 화면 모드(야간, 형광펜): 글이 읽히는지, 바꾸면 모두 따라 바뀌는지, 다음에도 기억하는지"""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QPushButton, QWidget

from ui import theme
from ui.common import Switch, icon, mode_button, recolour, switch_mode
from ui.theme import C
from ui.views import contrast


@pytest.fixture(autouse=True)
def back_to_night(tmp_path):
    theme.start(tmp_path / "화면모드.txt")
    yield
    theme.start(tmp_path / "없음.txt")
    theme._note = None


@pytest.mark.parametrize("t", [*theme._ALL.values(), *theme._STAGE.values()], ids=lambda t: f"{t.name}{'-발표' if t in theme._STAGE.values() else ''}")
def test_words_are_readable(t):
    pairs = [(c, g) for c in ("INK", "DIM", "WARN", "GOOD", "BAD") for g in ("BG", "PANEL", "SURFACE")]
    pairs += [("ON_ACCENT", "ACCENT"), ("ON_ACCENT", "ACCENT_HOVER"), ("ON_ACCENT", "ACCENT_PRESS"), ("MARK_INK", "MARK"), ("INK", "SELECT"),
              ("INK", "HOVER"), ("INK", "PRESS"), ("FOOT_INK", "FOOT"), ("FOOT_INK", "FOOT_HOVER"), ("FOOT_INK", "FOOT_BOX"),
              ("PLAY_INK", "PLAY"), ("PLAY_INK", "PLAY_HOVER")]
    bad = [(a, b, round(contrast(getattr(t, a), getattr(t, b)), 2)) for a, b in pairs if contrast(getattr(t, a), getattr(t, b)) < 4.5]
    assert not bad
    # 적는 칸의 테두리와 스위치는 바탕과 구별되어야 한다
    for a, b in (("EDGE", "PANEL"), ("SW_ON", "PANEL"), ("SW_ON", "FOOT"), ("SW_ON_DOT", "SW_ON")):
        assert contrast(getattr(t, a), getattr(t, b)) >= 2.8, (a, b)


def _colour_of(w: QWidget) -> str:
    """아이콘에서 가장 진하게 칠해진 곳의 색"""
    im = w.icon().pixmap(22, 22).toImage().convertToFormat(QImage.Format_ARGB32)
    return max((im.pixelColor(x, y) for x in range(im.width()) for y in range(im.height())), key=lambda c: c.alpha()).name()


def test_mode_button_changes_everything_and_is_remembered(qtbot, qapp, tmp_path):
    w = QWidget()
    qtbot.addWidget(w)
    mode, other = mode_button(QPushButton(w)), QPushButton(w, icon=icon("pen"))
    w.other = other
    assert C.name == "야간" and mode.text() == "밝은 화면" and _colour_of(other) == theme.NIGHT.INK
    qtbot.mouseClick(mode, Qt.LeftButton)
    assert C.name == "형광펜" and mode.text() == "어두운 화면" and _colour_of(other) == theme.MARKER.INK
    assert theme.MARKER.BG in qapp.styleSheet() and theme.NIGHT.BG not in qapp.styleSheet()
    theme.C.theme = theme.NIGHT
    theme.start(tmp_path / "화면모드.txt")  # 다시 켠 것과 같다
    assert C.name == "형광펜"
    switch_mode(w)
    assert C.name == "야간" and mode.text() == "밝은 화면"


def test_broken_note_starts_with_night(tmp_path):
    for data in (b"\xff\xfe\x00", "없는 모드".encode(), b""):
        (tmp_path / "x.txt").write_bytes(data)
        theme.start(tmp_path / "x.txt")
        assert C.theme is theme.NIGHT


def test_no_colour_name_is_left_in_the_sheet(qapp):
    import re
    for t in theme._ALL:
        theme.choose(t)
        recolour()
        left = re.sub(r"url\([^)]*\)", "", qapp.styleSheet())
        assert not re.findall(r"\b[A-Z][A-Z_]{2,}\b", left)
        for name in (C.CHECK, C.DOWN):
            from ui.common import ASSETS
            assert (ASSETS / f"{name}.png").exists() and (ASSETS / f"{name}@2x.png").exists()


def test_presentation_is_dark_in_both_modes():
    for t in theme._ALL:
        theme.choose(t)
        theme.stage(True)
        assert C.dark and C.name == t and contrast(C.BG, "#000000") < 1.35
        theme.stage(False)
        assert C.theme is theme._ALL[t]


def test_switch_works_like_a_checkbox(qtbot):
    s = Switch("소리", checked=True)
    qtbot.addWidget(s)
    s.show()
    qtbot.mouseClick(s, Qt.LeftButton, pos=s.rect().center() * 0.3)
    assert not s.isChecked()
    s.setFocus()
    qtbot.keyClick(s, Qt.Key_Space)
    assert s.isChecked()
    qtbot.waitUntil(lambda: s.slide.value == 1.0, timeout=1500)
    im = s.grab().toImage()
    k = im.devicePixelRatio()
    assert im.pixelColor(int(6 * k), int(s.height() / 2 * k)).name() == C.SW_ON


def test_saved_video_keeps_the_mode_it_started_with():
    from ui.export import BoardCanvas
    b = BoardCanvas(560, 350)
    b.theme = C.theme
    theme.choose("형광펜")
    b.view_area = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    img = QImage(560, 350, QImage.Format_RGB32)
    p = QPainter(img)
    b.paint(p)
    p.end()
    s, ox, oy = b._scale()
    assert img.pixelColor(int(ox + 30 * s), int(oy + 20 * s)).name() == QColor(theme.NIGHT.UNSEEN).name()


def test_drawing_tools_show_every_time_the_presentation_starts(qtbot, monkeypatch):
    from types import SimpleNamespace

    from ui.scene import ScenePage
    p = ScenePage()
    qtbot.addWidget(p)
    p.resize(1300, 720)
    p.show()
    p.result, p.scene = SimpleNamespace(), None
    for name in ("redraw", "_sync_marks", "wait_for", "retheme"):
        monkeypatch.setattr(p, name, lambda *a, **k: None)
    for _ in range(3):
        p.present(True)
        qtbot.waitUntil(lambda: p.drawer.height() >= 50, timeout=1500)
        assert p.drawer.isVisible() and p.present_box.height() >= 50
        p.present(False)
        qtbot.wait(30)
        assert p.drawer.isHidden() and not p.tactics.isHidden()  # 다른 탭 위에 겹치지 않는다


def test_team_table_does_not_cover_the_board():
    from ui.export import BOARD, plan
    size, _, (x, y, w, h) = plan(BOARD, (1920, 1080))
    assert size[1] - (y + h) >= 130 and all(v % 2 == 0 for v in size)
