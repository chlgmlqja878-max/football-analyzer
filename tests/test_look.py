"""고른 선수만 또렷하게, 선 진하기, 팀 이름 기억, 화면의 움직임"""
from types import SimpleNamespace

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QStackedWidget

from core.edit import Squad
from core.names import recall, remember, unnamed
from core.notes import ARROW, Note
from core.pitch import Pitch
from core.project import Result
from tests.test_edit import tr
from tests.test_program import camera
from ui.compose import Look, compose

COLORS = [(230, 230, 230), (220, 40, 40)]


def shown(look, extra=()):
    """세 명씩 두 팀이 서 있는 순간"""
    at = lambda x, y: lambda f: (x, y)
    tracks = [tr(1, 0, 50, at(46, 30)), tr(2, 0, 50, at(52, 34)), tr(3, 0, 50, at(55, 26)),
              tr(4, 0, 50, at(48, 38), team=1), tr(5, 0, 50, at(53, 40), team=1), tr(6, 0, 50, at(57, 32), team=1), *extra]
    r = Result([camera(0)] * 50, np.zeros(50), Pitch(100, 60), 1.0, Squad(tracks), COLORS)
    v, b = SimpleNamespace(), SimpleNamespace()
    compose(v, b, r, 10, look, [], 30.0, (1920, 1080))
    return v, b


def test_everyone_is_clear_until_someone_is_chosen():
    v, b = shown(Look())
    assert not v.faint and not b.faint and not b.faint_teams and v.spot is None
    v, b = shown(Look(selected=2, focus=False))  # 번호를 고치는 중
    assert not v.faint and not b.faint and v.spot is None


def test_choosing_a_player_or_a_team_fades_the_rest():
    v, b = shown(Look(selected=2))
    assert set(v.faint) == {1, 3, 4, 5, 6} and v.spot is not None
    assert b.faint[1] > b.faint[4] > 0  # 같은 팀은 덜 흐리게, 상대 팀도 사라지지는 않는다
    assert list(b.faint_teams) == [1]
    v, b = shown(Look(who=(1,)))
    assert set(b.faint) == {1, 2, 3} and v.spot is None
    assert len(b.players) == 6 and [s[0] for s in b.shapes] == [1]
    # 화면 밖에 있는 선수를 고르면 둘레를 어둡게 하지 않는다
    v, b = shown(Look(selected=9), [tr(9, 0, 50, lambda f: (5.0, 5.0))])
    assert v.spot is None


def test_line_strength_on_video():
    from tests.test_views import Paint
    from PySide6.QtGui import QImage, QPainter
    line = np.array([[x, 40.0] for x in np.linspace(40, 60, 24)])
    top = {}
    for ink in (0.0, 1.0, 1.8):
        v = Paint()
        v.size_px, v.cam, v.show_names, v.ink = (1920, 1080), camera(0), False, ink
        v.image = QImage(1920, 1080, QImage.Format_RGB888)
        v.image.fill(QColor("black"))
        v.overlays = [(QColor("white"), line, False, False)]
        out = QImage(1920, 1080, QImage.Format_RGB888)
        p = QPainter(out)
        v.paint(p)
        p.end()
        a = np.frombuffer(out.constBits(), np.uint8).reshape(1080, out.bytesPerLine())
        x, y = np.rint(v.cam.to_image([[50, 40.0]])[0]).astype(int)
        top[ink] = int(a[y - 6:y + 7, x * 3].max())
    assert top[0.0] == 0 and top[1.0] + 40 < top[1.8] < 255


def test_drawings_grow_once_even_while_the_picture_is_held(tmp_path, qtbot):
    from ui.export import Painter
    clip = SimpleNamespace(size=(640, 360), fps=30.0)
    r = Result([camera(0)] * 90, np.zeros(90), Pitch(100, 60), 1.0, Squad([]), COLORS)
    art = Painter(clip, r, Look(), [Note(1, ARROW, (40, 30), (60, 30), 20, 80)], "video")
    held = [art.growing(20, k, 60).get(1, 1.0) for k in range(61)]
    assert held[0] < 0.5 and held == sorted(held) and held[-1] == 1.0
    assert art.growing(19, 0, 60) == {} and art.growing(21, 0, 60) == {}  # 멈춤이 끝나면 다시 자라지 않는다
    free = [art.growing(i).get(1, 1.0) for i in range(20, 40)]  # 멈추지 않고 저장할 때
    assert free[0] < 0.5 and free == sorted(free) and free[-1] == 1.0


def test_team_names_follow_shirt_colours(tmp_path):
    f = tmp_path / "팀이름.json"
    q = Squad([])
    assert unnamed(q, COLORS)
    remember(f, "yt_a", q, COLORS)
    assert not f.exists()  # 기본 이름은 기억하지 않는다
    q.teams[0].name, q.teams[1].name = "코호트", "딜로이트"
    remember(f, "yt_a", q, COLORS)
    assert recall(f, "yt_a", COLORS) == ("코호트", "딜로이트")
    assert recall(f, "yt_a", [(200, 60, 50), (210, 215, 220)]) == ("딜로이트", "코호트")  # 다른 장면에서 순서가 바뀜
    assert recall(f, "yt_b", COLORS) is None
    f.write_text("{깨짐", encoding="utf-8")
    assert recall(f, "yt_a", COLORS) is None


def test_name_card_asks_once_and_keeps_order(qtbot):
    from ui.panels import NameCard
    c = NameCard()
    qtbot.addWidget(c)
    c.ask(["#e6e6e6", "#dc2828"])
    assert [n.placeholderText() for n in c.names] == ["흰 팀", "빨간 팀"]
    c.send()
    assert not c.isHidden()  # 아무것도 적지 않으면 그대로
    c.names[1].setText(" 딜로이트 ")
    with qtbot.waitSignal(c.named) as got:
        c.send()
    assert got.args == ["흰 팀", "딜로이트"] and c.isHidden()


def test_moves_can_turn_back_midway(qtbot, monkeypatch):
    from ui import motion
    monkeypatch.setattr(motion, "allowed", lambda: True)
    w = QLabel()
    qtbot.addWidget(w)
    seen = []
    g = motion.Glide(w, lambda: seen.append(g.value), 200)
    g.to(1.0)
    qtbot.waitUntil(lambda: 0.2 < g.value < 1.0, timeout=1000)
    turn, n = g.value, len(seen)
    g.to(0.0)
    qtbot.waitUntil(lambda: g.value == 0.0, timeout=1000)
    assert max(seen[n:]) <= turn + 1e-6  # 튀지 않고 그 자리에서 돌아간다
    monkeypatch.setattr(motion, "allowed", lambda: False)
    g.to(1.0)
    assert g.value == 1.0  # 애니메이션을 꺼 둔 PC에서는 바로


def test_page_fade_never_stays_on_top(qtbot, monkeypatch):
    from ui import motion
    monkeypatch.setattr(motion, "allowed", lambda: True)
    s = QStackedWidget()
    qtbot.addWidget(s)
    for t in "가나다":
        s.addWidget(QLabel(t))
    s.resize(200, 100)
    s.show()
    for k in (1, 2, 0, 1):  # 빠르게 이어 눌러도 덮개는 하나만
        motion.crossfade(s, lambda k=k: s.setCurrentIndex(k))
    assert s.currentIndex() == 1 and s.count() == 3
    qtbot.waitUntil(lambda: getattr(s, "_veil", None) is None, timeout=1500)
    qtbot.wait(20)
    assert not s.findChildren(motion._Veil)


def test_text_keeps_what_was_said(qtbot):
    from ui.common import Text
    t = Text("1 < 2\n다음 줄")
    qtbot.addWidget(t)
    assert t.text() == "1 < 2\n다음 줄" and "&lt;" in QLabel.text(t) and "<br>" in QLabel.text(t)
    t.setText("<b>굵게</b>")
    assert t.text() == "<b>굵게</b>" and "<b>굵게</b>" in QLabel.text(t)
