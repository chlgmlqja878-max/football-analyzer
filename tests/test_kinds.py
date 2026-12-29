"""추천 목록 나눠 보기와 시간 순서 보기, 또렷한 글씨, i 단추 안의 설명"""
import pytest
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QWidget

from core.field import Field
from core.highlights import Pick
from ui.picks import Head, PicksPage


@pytest.fixture
def page(qtbot, tmp_path):
    return make(qtbot, tmp_path)


def make(qtbot, tmp_path, played=True):
    (tmp_path / "경기장").mkdir(exist_ok=True)
    w = PicksPage(None, tmp_path / "경기장", tmp_path / "임시")
    qtbot.addWidget(w)
    picks = [Pick("left", 300, 320, 2.0, 310), Pick("right", 100, 120, 1.9, 110), Pick("turn", 200, 215, 1.8, 207, "left"),
             Pick("left", 10, 30, 1.7, 20), Pick("right", 400, 420, 1.6, 410)]
    w.field = Field(tmp_path / "경기장" / "a", "a.mp4", "시험", 600.0, picks=picks, attack="left", played=played)
    w.show_list()
    return w


def shown(page):
    """화면에 보이는 차례: 제목은 종류, 줄은 시작 시간"""
    out = []
    for i in range(page.list.count()):
        w = page.list.itemWidget(page.list.item(i))
        if not page.list.item(i).isHidden():
            out.append(w.kind if isinstance(w, Head) else w.pick.start)
    return out


def test_scenes_are_grouped_and_can_be_put_in_time_order(page):
    assert shown(page) == ["attack", 10, 300, "defend", 100, 400, "turn", 200]
    page.by_time.click()
    assert shown(page) == [10, 100, 200, 300, 400] == [r.pick.start for r in page.rows]
    page.by_kind.click()
    assert shown(page) == ["attack", 10, 300, "defend", 100, 400, "turn", 200]


def test_changing_the_view_keeps_what_was_chosen_and_running(page):
    row = page.rows[1]
    row.box.setChecked(True)
    row.end.setText("5:15")
    row.put("선수를 찾는 중 40%")
    page.queue = [row]
    page.by_time.click()
    assert row in page.rows and page.queue[0] is row  # 분석하던 줄이 새것으로 바뀌지 않는다
    assert row.box.isChecked() and row.end.text() == "5:15" and "40%" in row.state.text()
    assert "1개" in page.go.text()


def test_groups_follow_the_side_we_attack(page):
    page.choose_side("right")
    assert shown(page) == ["attack", 100, 400, "defend", 10, 300, "turn", 200]


def test_view_is_remembered(qtbot, tmp_path, page):
    page.by_time.click()
    assert make(qtbot, tmp_path).by_time.isChecked()
    page.by_kind.click()
    assert make(qtbot, tmp_path).by_kind.isChecked()


def test_empty_group_has_no_title_and_empty_list_has_no_buttons(page):
    page.field.picks = page.field.picks[:1]
    page.fill()
    assert shown(page) == ["attack", 300] and not page.by_time.isHidden()
    page.field.picks = []
    page.fill()
    assert shown(page) == [] and page.by_time.isHidden() and page.by_kind.isHidden()


def test_letters_are_smoothed(qapp, qtbot):
    from ui.common import dress
    dress(qapp)
    w = QWidget()
    qtbot.addWidget(w)
    assert w.font().hintingPreference() == QFont.PreferNoHinting and QFont().hintingPreference() == QFont.PreferNoHinting


def test_info_opens_a_solid_note_and_closes(qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel

    from ui.common import InfoButton, dress
    dress(QApplication.instance())
    says = [("", "처음"), ("이상", "더 넓을 수 있어요.")]
    b = InfoButton("숫자 읽는 법", lambda: says)
    qtbot.addWidget(b)
    b.show()
    b.click()
    note = b.note
    qtbot.waitUntil(note.isVisible)
    assert "이상" in [x.text() for x in note.findChildren(QLabel)]
    assert note.grab().toImage().pixelColor(note.width() // 2, 6).alpha() == 255  # 뒤의 글이 비치지 않는다
    assert b.screen().availableGeometry().contains(note.geometry())
    qtbot.keyClick(note, Qt.Key_Escape)
    qtbot.waitUntil(lambda: QApplication.activePopupWidget() is None)
    says[0] = ("", "바뀐 말")  # 열 때마다 지금 말로
    b.click()
    assert any("바뀐 말" in x.text() for x in b.note.findChildren(QLabel))
    b.note.close()


def test_build_ups_are_added_while_the_list_is_open(qtbot, tmp_path, monkeypatch):
    """전개는 목록을 보는 동안 뒤에서 찾고, 골라 둔 것을 건드리지 않고 더해진다."""
    import threading

    from core import finder
    from core.highlights import add_plays
    go, calls = threading.Event(), []

    def fake(f, temp, seen, tell, cancelled):
        calls.append(dict(seen))
        seen[len(calls)] = True
        while not go.is_set():
            if cancelled():
                raise finder.Cancelled
            go.wait(0.02)
        new = add_plays(list(f.picks), [(500, 520, "하늘색 팀", 5)], 600)
        return new, {f"pick_{len(new) - 1}": __import__("numpy").zeros((180, 320, 3), "uint8")}

    monkeypatch.setattr(finder, "find_plays", fake)
    page = make(qtbot, tmp_path, played=False)
    page.show()
    page.rows[1].box.setChecked(True)
    qtbot.waitUntil(lambda: len(calls) == 1)
    assert page.go.isEnabled() and not page.busy  # 찾는 동안에도 고르고 나갈 수 있다
    monkeypatch.setattr(finder, "build", lambda *a: (_ for _ in ()).throw(finder.Cancelled()) if a[-1]() else (None, False))
    page.start_builds()  # 분석을 시작하면 비켜 주고, 끝나면 본 곳부터 이어서 찾는다
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=5000)
    assert calls[1] == {1: True}
    page.rows[0].box.setChecked(True)
    go.set()
    qtbot.waitUntil(lambda: page.field.played, timeout=5000)
    assert shown(page) == ["attack", 10, 300, "defend", 100, 400, "play", 498, "turn", 200]
    assert page.rows[0].box.isChecked() and "1개" in page.hunt_note.text() and page.field.image("pick_5").exists()
    page.field.played = False
    page.show_list()
    assert page.hunt
    page.hide()
    assert page.hunt is None  # 작전판을 보러 가면 쉬고, 돌아오면 이어서 찾는다
    page.show()
    assert page.hunt
    page.show_side()
    assert page.hunt is None
    page.field.played = True
    page.show_list()
    assert page.hunt is None  # 한 번 찾아본 영상은 다시 찾지 않는다
    page.stop_all(final=True)
