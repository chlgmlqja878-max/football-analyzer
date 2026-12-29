"""패스를 이어 간 전개 장면 고르기: 답을 아는 가짜 화면으로 확인"""
import numpy as np

from core.highlights import Pick, add_plays, meaning
from core.passes import ENOUGH, Look, plays
from core.pitch import Camera

RED, WHITE = (0.9, 0.0, 0.0), (0.0, 0.0, 0.3)
SPOTS = {"r": [(80, 150), (220, 200), (360, 140), (500, 210)], "w": [(150, 260), (300, 290), (430, 280), (580, 130)]}
H = 36


def game(order, each=2.0, hz=3, pan=0.0, extra=()):
    """order의 선수가 차례로 공을 each초씩 가진다. 넘어가는 동안 공은 두 선수 사이에 있다. pan은 초당 카메라 회전"""
    looks, cams, rng = [], [], np.random.default_rng(0)
    base = Camera(0, 0, 1, 0, 0.1, 0, 700, 640, 360)
    for n in range(int(len(order) * each * hz)):
        t = n / hz
        k, part = int(t // each), t % each / each
        cam = Camera(0, 0, 1, pan * t, 0.1, 0, 700, 640, 360)

        def put(x, y):  # 카메라가 돌아가면 화면에서는 반대로 밀린다
            ray = np.array([(x - 320) / 700, (y - 180) / 700, 1]) @ base.rotation() @ cam.rotation().T
            return ray[:2] / ray[2] * 700 + (320, 180)

        people, shirts = [], []
        for side, color in (("r", RED), ("w", WHITE)):
            for x, y in SPOTS[side]:
                x, y = put(x, y)
                people.append((x - 7, y - H, x + 7, y, 0.9))
                shirts.append(np.array(color) + rng.normal(0, 0.02, 3))
        a = np.array(SPOTS[order[k][0]][int(order[k][1])], float)
        b = np.array(SPOTS[order[min(k + 1, len(order) - 1)][0]][int(order[min(k + 1, len(order) - 1)][1])], float)
        balls = [(*put(*(a + (5, 0) if part < 0.6 else a + (b - a) * (part - 0.6) / 0.4)), 0.6), *((*put(*e), 0.3) for e in extra)]
        balls = np.array([(x - 2, y - 4, x + 2, y, s) for x, y, s in balls])
        looks.append(Look(t, np.array(people), balls, np.array(shirts, np.float32)))
        cams.append(cam)
    at = {k.t: c for k, c in zip(looks, cams)}
    return plays([looks], at.get)


def test_passes_of_one_team_are_counted():
    got = game(["r0", "r1", "r2", "r3", "r2", "r0"])
    assert len(got) == 1
    a, b, team, n = got[0]
    assert team == "빨간 팀" and n == 5 and a < 1 and b > 9


def test_counting_survives_a_turning_camera():
    assert [n for *_, n in game(["r0", "r1", "r2", "r3", "r2", "r0"], pan=0.03)] == [5]


def test_losing_the_ball_is_not_a_build_up():
    assert game(["r0", "r1", "w1", "w2", "r2", "r1", "w0", "w1"]) == []


def test_a_ball_lying_around_is_ignored():
    got = game(["r0", "r1", "r2", "r3", "r2", "r0"], extra=[(222, 202)])  # 선수 발밑에 내내 놓인 다른 공
    assert len(got) == 1 and got[0][3] in (4, 5)  # 바로 그 자리의 패스 하나는 놓칠 수 있다


def test_nobody_or_no_ball():
    empty = Look(0.0, np.zeros((0, 5)), np.zeros((0, 5)), np.zeros((0, 3), np.float32))
    assert plays([], lambda t: None) == [] == plays([[empty] * 5], lambda t: None)


def test_build_up_joins_the_list_or_marks_a_scene():
    old = [Pick("left", 100, 125, 2.0, 110)]
    got = add_plays(old, [(300, 316, "흰 팀", 6), (104, 118, "빨간 팀", ENOUGH)], 600)
    new = next(p for p in got if p.kind == "play")
    assert new.start <= 300 and new.end >= 316 and new.passes == 6 and meaning(new, "left") == ("play", "흰 팀이 패스로 풀어 간 전개")
    assert got[0] is old[0] and [p.passes for p in got[1:]] == [6, ENOUGH]  # 겹쳐도 따로 두고, 있던 차례는 바꾸지 않는다


def test_longer_video_gets_more_places_to_look():
    import numpy as np
    from core.passes import spans

    def count(minutes):
        t = np.arange(0, minutes * 60, 0.5)
        return len(spans(t, 12 * np.sin(t / 6) + 25 * (np.sin(t / 40) > 0.97)))  # 가운데에서 오가다 가끔 끝까지 간다

    assert count(5) <= 6 < count(14) <= 12
    assert count(45) == 12
