"""보는 사람이 헷갈리지 않게 하는 것들: 임시 이름, 팀 이름, 저장 폴더, 추천 목록 다시 찾기와 지우기"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage, QPainter

from core import finder, names, place
from core.edit import Squad, called, tag
from core.field import Field, Spot
from core.highlights import Pick
from core.teams import split_teams

RED, WHITE, BLACK = (240, 60, 50), (245, 245, 245), (45, 45, 50)


def test_temporary_names_never_look_like_shirt_numbers():
    all_tags = [tag(n) for n in range(1, 200)]
    assert all_tags[:2] == ["A", "B"] and all_tags[25:28] == ["Z", "A2", "B2"]
    assert len(set(all_tags)) == 199 and not any(t[0].isdigit() for t in all_tags)
    who = lambda name="", keeper=False: called(SimpleNamespace(id=2, name=name, keeper=keeper))
    assert (who(), who("15"), who("김민수"), who(keeper=True)) == ("선수 B", "15번", "김민수", "골키퍼")


def test_teams_are_called_by_their_shirts():
    assert names.by_color([RED, WHITE]) == ("빨간 팀", "흰 팀")
    assert names.by_color([WHITE, RED]) == ("흰 팀", "빨간 팀")
    assert names.by_color([(240, 60, 50), (200, 40, 40)]) == ("밝은 옷 팀", "어두운 옷 팀")
    q = Squad([])
    names.fill(q, [RED, WHITE])
    assert [t.name for t in q.teams] == ["빨간 팀", "흰 팀"] and names.unnamed(q, [RED, WHITE])
    q.teams[0].name = "코호트"
    names.fill(q, [RED, WHITE])
    assert q.teams[0].name == "코호트" and not names.unnamed(q, [RED, WHITE])


def test_color_names_are_remembered_only_when_the_user_says_so(tmp_path):
    q, file = Squad([]), tmp_path / "팀.json"
    names.fill(q, [RED, WHITE])
    names.remember(file, "a", q, [RED, WHITE])
    assert names.recall(file, "a", [WHITE, RED]) is None
    names.remember(file, "a", q, [RED, WHITE], sure=True)
    assert names.recall(file, "a", [WHITE, RED]) == ("흰 팀", "빨간 팀")


@pytest.mark.parametrize("reds,whites", [(4, 9), (9, 4)])
def test_first_team_is_the_same_whoever_is_seen_more(reds, whites):
    feats = np.array([[0.9, 0.1, 0.0]] * reds + [[0.02, 0.03, 0.1]] * whites) + np.random.default_rng(1).normal(0, 0.01, (13, 3))
    team, _ = split_teams(feats, np.ones(13))
    assert set(team[:reds]) == {0} and set(team[reds:]) == {1}


def test_folder_that_cannot_be_written_is_noticed(tmp_path, monkeypatch):
    assert place.usable(tmp_path / "새 폴더")
    assert list((tmp_path / "새 폴더" / "기록").iterdir()) == []
    (tmp_path / "파일").write_text("x")
    bad, good = tmp_path / "파일" / "안쪽", tmp_path / "고른 곳"
    assert not place.usable(bad)
    import main
    monkeypatch.setenv("FA_HOME", str(bad))
    asked = []
    assert main.data_root(lambda root: asked.append(root) or good) == good / place.NAME
    assert asked == [bad] and main.data_root(lambda root: None) is None
    place.remember(tmp_path / "설정" / "저장폴더.txt", good)
    assert place.recall(tmp_path / "설정" / "저장폴더.txt") == good and place.recall(tmp_path / "없음") is None


def _old(folder, ready=True):
    f = Field(folder, "https://youtu.be/abcDEF123_-", "경기", 100.0, spots=[Spot("left", 3.0, ok=True)], ready=ready, attack="left")
    f.picks = [Pick("left", 10.0, 30.0, 20.0, 1.0)]
    f.save()
    (folder / "pick_0.jpg").write_bytes(b"old")
    (folder / "pick_7.jpg").write_bytes(b"old")
    (folder / "left.jpg").write_bytes(b"line")
    return f


def _fake(monkeypatch):
    monkeypatch.setattr(finder, "fetch_preview", lambda *a, **k: None)
    monkeypatch.setattr(finder, "scan", lambda *a: SimpleNamespace(t=[0.0, 1.0], cams=[None, None], size=(640, 360), seconds=100.0))
    monkeypatch.setattr(finder, "loudness", lambda *a: None)
    monkeypatch.setattr(finder, "find", lambda *a: [Pick("right", 40.0, 60.0, 50.0, 1.0)])
    monkeypatch.setattr(finder.fields, "still", lambda *a: np.zeros((360, 640, 3), np.uint8))


def test_searching_again_keeps_the_confirmed_lines(tmp_path, monkeypatch):
    _fake(monkeypatch)
    monkeypatch.setattr(finder, "sample_lines", lambda *a: pytest.fail("선은 다시 찾지 않아야 한다"))
    old = _old(tmp_path / "f")
    finder.search(old.source, "경기", old.folder, tmp_path / "임시", old=old)
    new = Field.load(old.folder)
    assert [p.kind for p in new.picks] == ["right"] and new.ready and new.attack == "left" and new.spots[0].ok
    assert (old.folder / "left.jpg").read_bytes() == b"line"
    assert sorted(p.name for p in old.folder.glob("pick_*")) == ["pick_0.jpg", "pick_0_end.jpg", "pick_0_start.jpg"]


def test_stopping_a_new_search_leaves_the_old_list(tmp_path, monkeypatch):
    _fake(monkeypatch)
    old = _old(tmp_path / "f")
    with pytest.raises(finder.Cancelled):
        finder.search(old.source, "경기", old.folder, tmp_path / "임시", cancelled=_after(3), old=old)
    assert Field.load(old.folder).picks[0].kind == "left" and (old.folder / "pick_0.jpg").read_bytes() == b"old"


def _after(n):
    seen = []
    return lambda: seen.append(1) or len(seen) >= n


def test_past_lists_can_be_opened_and_deleted(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from core.project import Library
    from ui.home import Home, ListsDialog
    old = _old(tmp_path / "경기장" / "yt_a")
    h = Home(Library(tmp_path / "장면"), tmp_path / "경기장")
    qtbot.addWidget(h)
    lists = h.past_lists()
    assert lists[0][1]["title"] == "경기" and lists[0][1]["count"] == 1
    d = ListsDialog(lists, h.delete_list, h)
    said = ["취소"]
    monkeypatch.setattr(QMessageBox, "exec", lambda box: None)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: next(b for b in box.buttons() if b.text() == said[0]))
    d.drop()
    assert old.folder.exists() and d.list.count() == 1
    said[0] = "지우기"
    d.drop()
    assert not old.folder.exists() and d.list.count() == 0 and not d.open_btn.isEnabled()


def test_dark_board_letters_are_readable(qtbot):
    from ui.theme import _ALL, _STAGE
    from ui.views import contrast, lifted
    for t in (*_ALL.values(), *_STAGE.values()):
        for c in (RED, WHITE, BLACK, (40, 60, 200)) if t.dark else ():
            assert contrast(lifted(QColor(*c)), t.BG) >= 4.5, (t.name, c)


def test_small_board_has_dots_without_letters(qtbot, monkeypatch):
    from ui import views
    from ui.export import BoardCanvas
    said = []
    monkeypatch.setattr(views, "draw_badge", lambda p, c, r, color, text, *a, **k: said.append(text))
    b = BoardCanvas(560, 350)
    b.rulers = b.letters = False
    b.players = [(k, QColor("red"), np.array([20.0 + k, 30.0]), True, k == 2, tag(k), False) for k in (1, 2, 3)]
    img = QImage(560, 350, QImage.Format_RGB32)
    p = QPainter(img)
    b.paint(p)
    p.end()
    assert sorted(said) == ["", "", "B"]
