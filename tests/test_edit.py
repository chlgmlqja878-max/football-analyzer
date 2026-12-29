import json

import numpy as np
import pytest

from core.edit import EditError, Squad, guess_first_left, relocate
from core.metrics import measure
from core.pitch import Pitch
from core.project import Result, Scene
from core.track import Track
from tests.test_program import camera

FPS = 30.0


def tr(i, start, end, xy=lambda f: (50.0, 30.0), team=0, seen=True, name=""):
    f = np.arange(start, end, 3)
    return Track(i, f, np.array([xy(k) for k in f], float), np.full(len(f), seen), np.full(len(f), 90.0), team, name=name)


def test_merge_fills_short_gap_only():
    s = Squad([tr(1, 0, 90, name="민수"), tr(2, 150, 240, lambda f: (54.0, 30.0)), tr(3, 600, 700)])
    s.merge(1, 2, FPS)
    t = s.find(1)
    assert s.find(2) is None and t.name == "민수" and s.edited
    xy, seen, _ = t.at(120)
    assert not seen and 50.5 < xy[0] < 53.5 and t.at(200)[1]
    s.merge(3, 1, FPS)  # 오래 사라진 사이는 비워 둔다
    t = s.find(3)
    assert t.at(400) is None and t.at(50) and t.at(650) and len(t.runs()) == 2 and t.name == "민수"


def test_merge_refuses_two_people_on_screen():
    s = Squad([tr(1, 0, 90), tr(2, 30, 120)])
    with pytest.raises(EditError, match="합칠 수 없어요"):
        s.merge(1, 2, FPS)
    assert len(s.tracks) == 2
    s = Squad([tr(1, 0, 90), tr(2, 81, 150, lambda f: (60.0, 30.0))])  # 잠깐 겹친 것은 괜찮다
    s.merge(2, 1, FPS)
    t = s.find(2)
    assert len(t.frames) == len(set(t.frames)) and t.at(3)[0][0] == 50 and t.at(147)[0][0] == 60


def test_split_and_swap():
    s = Squad([tr(1, 0, 90), tr(2, 0, 90, lambda f: (20.0, 10.0), team=1)])
    before = s.copy()
    new = s.split(1, 45, FPS)
    assert new == 3 and s.find(1).frames[-1] < 45 <= s.find(3).frames[0]
    with pytest.raises(EditError):
        s.split(1, 60, FPS)
    s = before.copy()
    s.swap(1, 2, 30, FPS)
    assert s.find(1).at(27)[0][0] == 50 and s.find(1).at(30)[0][0] == 20 and s.find(2).at(60)[0][0] == 50
    assert s.find(1).team == 0 and before.find(1).at(30)[0][0] == 50  # 되돌리기용 사본은 그대로다


def test_suggest_prefers_near_same_team():
    s = Squad([tr(1, 0, 90), tr(2, 120, 200, lambda f: (52.0, 30.0)), tr(3, 120, 200, lambda f: (50.0, 30.0), team=1),
               tr(4, 120, 200, lambda f: (90.0, 60.0)), tr(5, 0, 90, lambda f: (51.0, 30.0))])
    assert [x[0] for x in s.suggest(1, FPS)] == [2]
    assert s.suggest(2, FPS)[0][1] < 0  # 앞쪽에 나왔던 번호


def test_placed_point_moves_between_keys():
    s = Squad([tr(4, 0, 30)])
    p = s.place(1, 30, (10, 20))
    s.move(p, 60, (20, 20))
    assert p == 5 and np.allclose(s.find(p).at(45), (15, 20)) and np.allclose(s.find(p).at(0), (10, 20))
    s.update(p, start=30, end=60)
    assert s.find(p).at(29) is None and s.find(p).at(61) is None
    with pytest.raises(EditError):
        s.merge(4, p, FPS)
    s.remove(p)
    assert s.find(p) is None


def test_shape_numbers():
    m = measure([(20, 10), (40, 10), (40, 40), (20, 40), (30, 25)], 100, True)
    assert (m.width, m.depth, m.area, m.line, m.n) == (30, 20, 600, 20, 5) and len(m.hull) == 4
    assert measure([(20, 10), (40, 10)], 100, False).line == 60
    assert measure([(20, 10), (23, 14)], 100, True).spacing == 5 and measure([(1, 1)], 100, True) is None
    assert measure([(5, 5), (5, 5), (5, 5)], 100, True).area == 0
    assert measure([(-1, 5), (5, 5)], 100, True).line == 0


def test_relocate_keeps_picture_position():
    old, new = [camera(0.0)] * 90, [camera(0.03)] * 90
    [t] = relocate([tr(1, 0, 90, name="민수")], old, new)
    assert t.name == "민수" and np.allclose(new[0].to_image(t.xy[:1]), old[0].to_image([(50, 30)]), atol=0.01)


def test_players_round_trip_and_old_format(tmp_path):
    s = Squad([tr(1, 0, 90, lambda f: (70.0, 30.0), name="민수"), tr(2, 0, 90, team=1)])
    assert guess_first_left(s.tracks) is False
    p = s.place(0, 10, (5, 5))
    s.teams[0].name, s.teams[0].formation, s.first_left = "우리 팀", "4-4-2", False
    s.update(2, keeper=True)
    scene = Scene(tmp_path, "시험")
    r = Result([camera(0)] * 90, np.zeros(90), Pitch(100, 58), 1.0, s, [(1, 2, 3), (4, 5, 6)])
    scene.save_result(r)
    b = scene.load_result().squad
    assert b.teams == s.teams and not b.first_left and b.edited and b.find(p).keys == {10: (5.0, 5.0)}
    assert b.find(1).name == "민수" and b.find(2).keeper
    d = json.loads(scene.result_file.read_text(encoding="utf-8"))  # 1단계 형식: 선수가 result.json 안에 있음
    old = json.loads(scene.players_file.read_text(encoding="utf-8"))["tracks"]
    d["tracks"] = [{k: v for k, v in t.items() if k not in ("name", "keeper")} for t in old]
    scene.result_file.write_text(json.dumps(d), encoding="utf-8")
    scene.players_file.unlink()
    b = scene.load_result().squad
    assert len(b.tracks) == 2 and not b.edited and b.first_left is False


def test_team_box_shows_chosen_players_team(qtbot):
    from ui.panels import PlayerPanel
    s = Squad([tr(1, 0, 90)])
    e = PlayerPanel()
    qtbot.addWidget(e)
    e.set_teams(s)
    for team, keeper, text in ((0, False, "첫째 팀"), (1, False, "둘째 팀"), (0, True, "첫째 팀 골키퍼"),
                               (1, True, "둘째 팀 골키퍼"), (2, False, "심판이나 그 밖의 사람")):
        s.update(1, team=team, keeper=keeper)
        e.show_player(s.find(1), None, [], "", "1번")
        assert e.team.currentText() == text and e.team.currentData() == (team, keeper)
