"""한 순간의 팀 모양: 폭, 깊이, 선수 간격, 차지한 넓이, 수비 라인."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Shape:
    n: int
    width: float  # 옆줄과 옆줄 사이 방향으로 퍼진 정도(m)
    depth: float  # 골대와 골대 사이 방향으로 퍼진 정도(m)
    spacing: float  # 가장 가까운 동료까지 거리의 평균(m)
    area: float  # 바깥 선수들을 이은 도형의 넓이(㎡)
    hull: np.ndarray  # 바깥 선수들의 위치
    box: tuple[float, float, float, float]  # x최소, y최소, x최대, y최대
    pairs: list[tuple[int, int, float]]  # 가장 가까운 동료 짝과 거리
    line_x: float  # 자기 골대에 가장 가까운 선수의 위치
    line: float  # 그 선수에서 자기 골라인까지 거리(m)
    line_known: bool = True  # 더 뒤에 있는 선수가 화면 밖일 수 있으면 False
    enough: bool = True  # 폭·깊이·간격을 팀의 수치로 봐도 될 만큼 보이는가
    missing: int | None = None  # 더 뒤에 있다가 화면을 벗어난 선수

    @property
    def more(self) -> str:
        """안 보이는 선수가 있으면 실제 폭과 깊이는 이보다 넓다."""
        return "" if self.n >= TEAM else " 이상"

    @property
    def about(self) -> str:
        """선수 간격은 안 보이는 선수에 따라 더 좁을 수도, 더 넓을 수도 있다."""
        return "" if self.n >= TEAM else " 쯤"


def hull_of(p: np.ndarray) -> np.ndarray:
    """바깥쪽을 두르는 점들(반시계 방향)."""
    q = sorted(map(tuple, np.unique(p, axis=0)))
    if len(q) < 3:
        return np.array(q)

    def half(points):
        out = []
        for c in points:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (c[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (c[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(c)
        return out[:-1]

    return np.array(half(q) + half(q[::-1]))


def measure(points, length: float, defends_left: bool) -> Shape | None:
    """points: 골키퍼를 뺀 같은 팀 선수 위치. 두 명보다 적으면 None."""
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 2:
        return None
    lo, hi = p.min(0), p.max(0)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(d, np.inf)
    near = d.argmin(1)
    pairs = sorted({(min(i, j), max(i, j)) for i, j in enumerate(near.tolist())})
    h = hull_of(p)
    x, y = h[:, 0], h[:, 1]
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2 if len(h) > 2 else 0.0
    line_x = lo[0] if defends_left else hi[0]
    return Shape(len(p), hi[1] - lo[1], hi[0] - lo[0], float(d.min(1).mean()), float(area), h,
                 (*lo, *hi), [(i, j, float(d[i, j])) for i, j in pairs], float(line_x),
                 float(max(0.0, line_x if defends_left else length - line_x)))


# 화면 밖 선수 때문에 수치가 틀리는 순간 가려내기 ---------------------------------------
TEAM = 10  # 골키퍼를 뺀 한 팀
FEW = 5  # 이보다 적게 보이면 폭·깊이·간격을 팀의 수치로 보여주지 않는다
BEHIND = 0.3  # 맨 뒤 선수 뒤쪽 5m가 이만큼은 화면에 들어와야 수비 라인으로 본다


@dataclass
class Trust:
    """팀별로, 그 순간의 수치를 믿어도 되는지. step 장면마다 하나씩"""
    step: int
    line: np.ndarray  # (2, T) 수비 라인을 알 수 있는가
    enough: np.ndarray  # (2, T) 폭·깊이를 잴 만큼 보이는가
    missing: np.ndarray  # (2, T) 더 뒤에 있다가 화면을 벗어난 선수 번호. 없으면 -1

    def at(self, team: int, i: int) -> tuple[bool, bool, int | None]:
        k = min(i // self.step, self.line.shape[1] - 1)
        who = int(self.missing[team, k])
        return bool(self.line[team, k]), bool(self.enough[team, k]), who if who >= 0 else None


def _inside(H, pts, w, h, edge=0.0) -> np.ndarray:
    q = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    front = q[:, 2] > 0.3
    z = np.where(front, q[:, 2], 1.0)
    x, y = q[:, 0] / z, q[:, 1] / z
    return front & (x > edge * w) & (x < w - edge * w) & (y > 0) & (y < h)


def _steady(on: np.ndarray, short_on: int, short_off: int) -> np.ndarray:
    """깜빡이지 않게, 아주 짧게 끊긴 곳은 잇고 아주 짧게 켜진 곳은 끈다."""
    on = on.copy()
    for value, limit in ((False, short_off), (True, short_on)):
        edge = np.flatnonzero(np.diff(on.astype(int))) + 1
        for a, b in zip([0, *edge], [*edge, len(on)]):
            if on[a] == value and b - a <= limit and 0 < a and b < len(on):
                on[a:b] = not value
    return on


def last_seen(tracks, i: int, fps: float) -> int:
    """선수는 몇 장에 한 번씩 찾으므로 장면의 맨 끝 몇 장에는 기록이 없다. 그때는 마지막으로 찾은 자리를 쓴다."""
    end = max((int(t.frames[-1]) for t in tracks if len(t.frames)), default=i)
    return end if 0 < i - end <= fps / 3 else i


def trust(tracks, cams, pitch, first_left: bool, fps: float) -> Trust:
    """맨 뒤 선수가 화면을 벗어나면 남은 선수 중 맨 뒤가 '수비 라인'처럼 보인다. 그런 순간을 찾는다.

    화면을 벗어난 선수는 그 자리가 다시 비칠 때까지 거기 있을 수 있다고 본다(앞뒤 시간 모두).
    """
    step = max(1, round(fps / 5))
    times = range(0, max(1, len(cams)), step)
    n, (w, h) = len(times), (cams[0].w, cams[0].h)
    Hs = [cams[i].H() for i in times]
    line, enough, missing = np.zeros((2, n), bool), np.zeros((2, n), bool), np.full((2, n), -1)
    ys = np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * pitch.width
    for team in (0, 1):
        way, goal = (1, 0.0) if first_left == (team == 0) else (-1, pitch.length)
        mine = [t for t in tracks if t.team == team and not t.keeper]
        if not mine:
            continue
        at = np.full((len(mine), n, 2), np.nan)
        for a, t in enumerate(mine):
            for j, i in enumerate(times):
                now = t.at(last_seen(tracks, i, fps))
                if now is not None and _inside(Hs[j], now[0][None], w, h)[0]:
                    at[a, j] = now[0]
        deep = (at[..., 0] - goal) * way
        here = ~np.isnan(deep)
        last = np.where(here, deep, np.inf).min(0)
        gone = np.full((len(mine), n), np.inf)
        for order in (range(n), range(n - 1, -1, -1)):
            left = {}
            for j in order:
                for a in range(len(mine)):
                    if here[a, j]:
                        left[a] = at[a, j], deep[a, j]
                for a in [a for a in left if not here[a, j]]:
                    if _inside(Hs[j], left[a][0][None], w, h, 0.05)[0]:
                        del left[a]  # 있던 자리가 비치는데(가장자리는 잘 못 찾으니 빼고) 없으면 다른 곳으로 갔다
                    else:
                        gone[a, j] = min(gone[a, j], left[a][1])
        for j in np.flatnonzero(np.isfinite(last)):
            back = goal + way * np.maximum(last[j] - np.array([1, 3, 5]), 0)
            seen = _inside(Hs[j], np.array([(x, y) for x in back for y in ys]), w, h).mean()
            hidden = gone[:, j].min() < last[j] - 1
            if hidden:
                missing[team, j] = mine[int(gone[:, j].argmin())].id
            line[team, j] = not hidden and seen >= BEHIND
        line[team] = _steady(line[team], 3, 2)
        enough[team] = _steady(here.sum(0) >= FEW, 3, 2)
    return Trust(step, line, enough, missing)
