"""팀 수치에 다른 사람이 섞이지 않는지, 나갔다 온 선수가 이어지는지"""
import numpy as np

from core.pitch import Pitch
from core.teams import OTHER
from core.track import _drop_twins, _is_player, _rejoin, build_tracks
from tests.test_edit import tr
from tests.test_program import FPS, RED, WHITE, camera, scene

P = Pitch(100, 60)
SKY = np.array([-0.5, 0.1, 0.2])


def dressed(t, feat=SKY):
    t.feat = np.array(feat, float)
    return t


def test_people_beside_the_pitch_are_not_players():
    keep = lambda t, c=SKY: _is_player(dressed(t, c), P, SKY, FPS)
    assert not keep(tr(1, 0, 300, lambda f: (-1.4, 25)))  # 골대 옆에 내내 서 있는 사람
    assert not keep(tr(1, 0, 300, lambda f: (30 + f / 30, 0.8)), [-1.0, 0.17, 0.18])  # 옷 색이 다른 부심
    assert keep(tr(1, 0, 300, lambda f: (30 + f / 30, 0.8)))  # 옆줄을 타는 윙어
    assert keep(tr(1, 0, 300, lambda f: (30, -1.0 if f < 90 else 8)))  # 스로인하고 들어온 선수
    assert keep(tr(1, 0, 300, lambda f: (30, 25)), [-1.0, 0.17, 0.18])  # 색이 조금 달라도 안쪽이면 선수


def test_person_behind_the_goal_becomes_other():
    dets, cams = scene([((lambda t: (45 + t, 35)), WHITE), ((lambda t: (55 - t, 33)), RED), ((lambda t: (50, -1.5)), RED)])
    tracks, _ = build_tracks(dets, cams, Pitch(), FPS)
    assert sorted(t.team for t in tracks) == [0, 1, OTHER]


def test_two_labels_on_one_person_become_one():
    keeper = tr(1, 0, 300, lambda f: (15, 30), team=OTHER)
    twin = tr(2, 90, 120, lambda f: (15.3, 30))
    marker = tr(3, 90, 120, lambda f: (40.4, 30), team=1)
    assert [t.id for t in _drop_twins([keeper, twin, marker, tr(4, 0, 300, lambda f: (40, 30))])] == [1, 4, 3]


def test_player_who_left_the_picture_keeps_the_name():
    cams = [camera(0.0)] * 600
    a, b, far, mid = map(np.array, ((83, 10), (82, 13), (62, 45), (50, 20)))  # 앞의 셋은 화면 오른쪽 끝에 보이는 자리
    out = dressed(tr(1, 0, 150, lambda f: a))
    back = dressed(tr(2, 240, 400, lambda f: b))
    one, = _rejoin([out, back], cams, FPS)
    assert one.at(100) is not None and one.at(300) is not None and one.at(200) is None  # 나가 있던 동안은 비워 둔다
    # 헷갈릴 동료가 함께 나갔으면 잇지 않는다
    mate = dressed(tr(3, 0, 150, lambda f: a + [0, 2]))
    assert len(_rejoin([out, back, mate], cams, FPS)) == 3
    # 멀리 있던 동료는 헷갈리지 않는다
    assert len(_rejoin([out, back, dressed(tr(3, 0, 150, lambda f: far))], cams, FPS)) == 2
    # 화면 한가운데서 끊긴 것, 다른 쪽에서 들어온 것, 상대 팀은 잇지 않는다
    assert len(_rejoin([dressed(tr(1, 0, 150, lambda f: mid)), dressed(tr(2, 240, 400, lambda f: mid))], cams, FPS)) == 2
    assert len(_rejoin([out, dressed(tr(2, 240, 400, lambda f: b, team=1))], cams, FPS)) == 2
