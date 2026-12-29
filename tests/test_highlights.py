import numpy as np

from core.highlights import LONG, SHORT, choose, find

T = np.arange(0, 300, 1 / 3)


def _pan(points):
    x, y = zip(*points)
    return np.interp(T, x, y)


def test_goal_scenes_and_turn():
    # 가운데 → 오른쪽 골대(60~70초) → 빠르게 왼쪽 골대(78~90초) → 가운데
    pan = _pan([(0, 0), (50, 0), (58, 1), (70, 1), (78, -1), (90, -1), (105, 0), (300, 0)])
    got = sorted(find(T, pan), key=lambda q: q.start)
    assert [q.kind for q in got] == ["right", "left"]
    assert got[0].start < 60 < got[0].end and got[1].start < 80 < got[1].end
    assert got[0].toward == "" and got[1].toward == "left"  # 두 번째만 빠른 전환으로 이어졌다


def test_length_limits_and_unknown_moments():
    pan = _pan([(0, 0), (20, 0), (25, 1), (120, 1), (130, 0), (200, 0), (203, -1), (207, -1), (212, 0), (300, 0)])
    pan[::7] = np.nan
    for q in find(T, pan):
        assert SHORT - 0.5 <= q.end - q.start <= LONG + 0.5 and 0 <= q.start and q.end <= T[-1]


def test_nothing_to_find():
    assert find(T, np.full(len(T), np.nan)) == [] and find(T[:5], np.zeros(5)) == []


def test_choose_removes_overlap():
    rng = np.random.default_rng(1)
    got = choose(find(T, np.cumsum(rng.normal(0, 0.05, len(T)))), 6)
    assert len(got) <= 6
    for i, a in enumerate(got):
        assert all(min(a.end, b.end) - max(a.start, b.start) <= 0.5 * min(a.end - a.start, b.end - b.start) for b in got[:i])
