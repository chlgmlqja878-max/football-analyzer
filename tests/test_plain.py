"""보는 사람이 헷갈리지 않게: 우리 팀 알리기, 겹친 이름표 풀기, 끝 장면, 미리 찍은 점 바꾸기, 저장 영상의 표"""
import json

import numpy as np
import pytest
from PySide6.QtGui import QColor

from core import names
from core.edit import Squad, Team
from core.highlights import attack_at
from core.metrics import last_seen, measure
from core.pitch import Pitch
from core.project import Result, Scene
from tests.test_edit import tr
from tests.test_program import camera

RED, WHITE, BLACK = (220, 40, 40), (240, 240, 240), (30, 30, 34)


# 우리 팀 ------------------------------------------------------------------
def test_our_team_is_remembered_and_follows_the_shirt(tmp_path):
    f, q = tmp_path / "팀이름.json", Squad([])
    names.fill(q, [RED, WHITE])
    q.set_ours(1)
    names.remember(f, "a", q, [RED, WHITE])
    assert names.recall_ours(f, "a", [RED, WHITE]) == 1 and names.recall_ours(f, "a", [WHITE, RED]) == 0
    assert names.recall(f, "a", [RED, WHITE]) is None  # 이름은 적은 적이 없으니 다시 물을 수 있다
    q.teams[0].name, q.teams[1].name = "상대", "코호트"
    names.remember(f, "a", q, [RED, WHITE])
    assert names.recall(f, "a", [WHITE, RED]) == ("코호트", "상대") and names.recall_ours(f, "a", [WHITE, RED]) == 0


def test_names_written_before_this_version_still_open(tmp_path):
    f = tmp_path / "팀이름.json"
    f.write_text(json.dumps({"a": [["코호트", RED], ["상대", WHITE]]}), encoding="utf-8")
    assert names.recall(f, "a", [RED, WHITE]) == ("코호트", "상대") and names.recall_ours(f, "a", [RED, WHITE]) is None


@pytest.mark.parametrize("ours, attack, left", [(0, "right", True), (0, "left", False), (1, "right", False), (1, "left", True)])
def test_attack_side_decides_which_goal_each_team_defends(ours, attack, left):
    q = Squad([], first_left=not left)
    q.set_ours(ours, attack)
    assert q.first_left == left and q.ours == ours
    q.set_ours(1 - ours)  # 방향을 모르면 지키는 골대는 그대로
    assert q.first_left == left and q.ours == 1 - ours


def test_attack_side_turns_after_half_time():
    assert attack_at("left", 600, 580, 600) == "left" and attack_at("left", 600, 700, 720) == "right"
    assert attack_at("left", 0, 700, 720) == "left" and attack_at("", 600, 700, 720) == ""


def test_our_team_is_saved_with_the_scene(tmp_path):
    s = Scene(tmp_path, "시험")
    q = Squad([tr(1, 0, 60)])
    q.set_ours(1)
    s.save_result(Result([camera(0)] * 60, np.zeros(60), Pitch(100, 60), 1.0, q, [RED, WHITE]))
    assert s.load_result().squad.ours == 1
    d = json.loads(s.players_file.read_text(encoding="utf-8"))
    for t in d["teams"]:
        del t["ours"]  # 예전 버전에서 저장한 장면
    s.players_file.write_text(json.dumps(d), encoding="utf-8")
    assert s.load_result().squad.ours is None and not s.trouble


def test_words_after_the_team_name():
    assert Team("빨간 팀").about == "" and Team("빨간 팀", ours=True).about == " (우리 팀)"
    assert Team("코호트", "4-4-2", True).about == " (우리 팀, 4-4-2)" and Team("우리 팀", ours=True).about == ""


# 겹친 이름표 ----------------------------------------------------------------
def test_crowded_tags_are_pulled_apart():
    from ui.views import spread
    at = np.array([[100, 100], [104, 103], [100, 100], [300, 100]], float)
    out = spread(at, [(10, 10)] * 4)
    d = np.linalg.norm(out[:, None] - out[None], axis=2)[np.triu_indices(4, 1)]
    assert d.min() > 18 and np.allclose(out[3], at[3])  # 떨어져 있던 것은 그대로
    assert np.linalg.norm(out - at, axis=1).max() < 25


def test_tags_on_the_video_never_move_down_and_hand_placed_ones_stay():
    from ui.views import spread
    at = np.array([[100, 100], [103, 105]], float)
    assert (spread(at, [(10, 10)] * 2, rise=True)[:, 1] <= at[:, 1]).all()
    assert np.allclose(spread(at, [(10, 10)] * 2, hold=[0])[0], at[0])


def test_tags_do_not_jump_while_players_run_past_each_other():
    from ui.views import spread
    path = [spread([[100 + 0.5 * k, 100], [160 - 0.5 * k, 104]], [(10, 10)] * 2, rise=True) for k in range(120)]
    assert np.abs(np.diff(path, axis=0)).max() < 6  # 선수는 한 장에 0.5만큼 움직인다


# 끝 장면 ------------------------------------------------------------------
def test_players_stay_until_the_very_last_frame():
    tracks = [tr(1, 0, 295), tr(2, 0, 200)]
    end = int(tracks[0].frames[-1])
    assert last_seen(tracks, end + 5, 30) == end and last_seen(tracks, 100, 30) == 100
    assert last_seen(tracks, end + 40, 30) == end + 40 and last_seen([], 7, 30) == 7  # 정말 아무도 없을 때는 채우지 않는다


# 미리 찍은 점 ----------------------------------------------------------------
def test_own_points_replace_the_ones_the_program_put():
    from ui.common import add_point, steps
    marks = [{"image": [k, k], "on": n, "auto": True} for n in ("halfway", "near_touch") for k in range(6)]
    assert "어긋난 선" in steps(None, marks, "작전판", "영상") and "맞출 선" in steps(None, [], "작전판", "영상")
    add_point(marks, 10.04, 20, "halfway")
    add_point(marks, 30, 40, "halfway")
    assert [m["image"] for m in marks if m["on"] == "halfway"] == [[10.0, 20], [30, 40]]
    assert sum(m["on"] == "near_touch" for m in marks) == 6


# 수치와 저장 영상 --------------------------------------------------------------
def test_spacing_is_marked_as_rough_until_everyone_is_seen():
    some, full = measure([(k, 2 * k) for k in range(6)], 100, True), measure([(k, 2 * k) for k in range(10)], 100, True)
    assert (some.about, some.more, full.about, full.more) == (" 쯤", " 이상", "", "")


@pytest.mark.parametrize("pitch", [Pitch(105, 68), Pitch(90, 90), Pitch(120, 45)])
def test_side_by_side_has_even_margins_and_room_for_the_table(pitch):
    from ui.export import SIDE, plan
    (W, H), (_, _, vw, vh), (x, y, w, h) = plan(SIDE, (1920, 1080), pitch)
    assert abs((x - vw) - (W - x - w)) <= 2 and x - vw >= 14  # 오른쪽 끝에 붙지 않는다
    assert y >= 0 and H - y - h >= 120 and all(v % 2 == 0 for v in (W, H, w, h))


@pytest.mark.parametrize("layout", ["pip", "side"])
@pytest.mark.parametrize("name", ["검은 팀", "이름이 아주 긴 열여섯 글자 축구단"])
def test_black_team_dot_can_be_seen_and_long_names_fit(qtbot, layout, name):
    from types import SimpleNamespace

    from PySide6.QtGui import QImage, QPainter
    from ui.compose import Look
    from ui.export import Painter
    q = Squad([tr(1, 0, 60)], teams=[Team(name, "4-4-2", True), Team("흰 팀")])
    r = Result([camera(0)] * 60, np.zeros(60), Pitch(100, 60), 1.0, q, [BLACK, WHITE])
    art = Painter(SimpleNamespace(size=(1920, 1080), fps=30.0), r, Look(box=True), [], layout)
    art.teams = [(0, 0, 0, None)] * 2
    img = QImage(*art.size, QImage.Format_RGB32)
    img.fill(QColor(art.b.theme.BG))
    before = img.copy()
    p = QPainter(img)
    art._caption(p)
    p.end()
    look = lambda im: np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.width(), 4)[..., :3].astype(int)
    a = look(img)
    ys, xs = np.nonzero(np.abs(a - look(before)).max(2) > 12)
    if layout == "pip":
        assert xs.max() < art.b_at[0]  # 구석의 작은 작전판과 겹치지 않는다
    else:
        assert xs.min() >= art.b_at[0] - 1 and xs.max() <= art.b_at[0] + art.b_at[2] + 8 and ys.max() < art.size[1] - 1
    left = xs.min() + (14 if layout == "pip" else 0)
    dot = a[ys.min():ys.min() + 40, left:left + 26]
    assert dot.min(2).max() > 200  # 검은 점 둘레의 밝은 테
