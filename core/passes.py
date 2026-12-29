"""영상의 한 구간에서 공이 같은 팀 선수끼리 몇 번 이어졌는지 어림한다.

경기장 선을 맞추기 전에 쓰므로 거리는 '그 선수의 화면 키'를 자로 삼아 잰다(키 하나가 약 1.7미터).
공이 안 보이는 순간이 많아 실제보다 적게 셀 때가 많다. 숫자는 장면을 고르는 데만 쓰고, 정확한 패스 기록으로 보여주지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import analysis
from .detect import BALL, PERSON
from .highlights import path
from .names import by_color
from .scan import frames
from .teams import OTHER, feature_to_rgb, shirt_feature, split_teams
from .track import assign

HZ = 3
SURE = 0.4  # 선명한 화면에서 진짜 공은 대개 0.4~0.9, 신발이나 잔디 무늬를 공으로 잘못 본 것은 그 아래다
WINDOW = 28.0  # 한 번에 살펴볼 길이(초)
ENOUGH = 4  # 패스를 이만큼은 이어야 전개로 추천한다
NEAR = 0.6  # 발에서 공까지 이만큼(키의 몇 배) 안이면 그 선수가 공을 가진 것으로 본다
CLEAR = 0.45  # 상대가 이만큼(키의 몇 배)보다 더 멀리 있어야 누구 공인지 뚜렷하다
APART = 2.2  # 공을 받은 선수가 준 선수에게서 이만큼은 떨어져 있어야 패스로 센다
SPARE = 6.0  # 한자리에 앞뒤로 이 시간(초)만큼 있는 공은 경기 공이 아니거나 멈춘 공이다


@dataclass
class Look:
    """한 순간의 화면에서 찾은 것. people과 balls의 한 줄은 [x1, y1, x2, y2, 점수]"""
    t: float
    people: np.ndarray
    balls: np.ndarray
    shirts: np.ndarray
    width: int = 640  # 화면 너비(픽셀)


@dataclass
class Touch:
    """한 선수가 공을 가지고 있던 때"""
    start: float
    end: float
    who: int
    team: int


def _known(cams) -> list:
    """방향을 모르는 순간은 가장 가까운 순간의 방향으로 채운다. 하나도 모르면 모두 None"""
    ok = [n for n, c in enumerate(cams) if c is not None]
    return [cams[min(ok, key=lambda m: abs(m - n))] for n in range(len(cams))] if ok else list(cams)


def _sized(cam, width: int):
    """같은 방향의 카메라를 다른 화면 크기로"""
    k = width / cam.w if cam else 1
    return cam and replace(cam, f=cam.f * k, w=width, h=round(cam.h * k))


def steady(cam, pts) -> tuple[np.ndarray, float]:
    """카메라가 돌고 확대한 만큼을 뺀 위치와, 화면 길이에 곱할 배율. 카메라 방향을 모르면 화면 그대로"""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if cam is None:
        return pts, 1.0
    x, y, z = (np.column_stack([(pts - (cam.w / 2, cam.h / 2)) / cam.f, np.ones(len(pts))]) @ cam.rotation()).T
    return 1000 * np.column_stack([np.arctan2(x, -y), np.arctan2(-z, np.hypot(x, y))]), 1000 / cam.f


def shirts_of(parts, limit=45):
    """(두 팀의 색으로 팀을 가르는 함수, 두 팀의 색). parts는 이어진 구간마다의 (순간들, 카메라들).

    한 순간의 색은 멀리 있을수록 흔들리므로, 사람마다 이어서 본 여러 순간의 가운데 색으로 정한다.
    """
    seen = []
    for looks, cams in parts:
        who, _ = _follow(looks, _known(cams), lambda x: OTHER)
        each = {}
        for k, (ids, _, _) in zip(looks, who):
            h = k.people[:, 3] - k.people[:, 1]
            for n in np.flatnonzero(np.isfinite(k.shirts).all(1) & (h > 22) & (k.people[:, 4] > 0.5)):
                each.setdefault(int(ids[n]), []).append((*k.shirts[n], h[n]))
        seen += [(len(v), np.median(v, axis=0)) for v in each.values() if len(v) >= 4]
    if len(seen) < 6:
        return None, None
    seen.sort(key=lambda q: -q[0])
    f = np.array([q[1] for q in seen[:limit]])
    label, color = split_teams(f[:, :3], f[:, 3])
    if min((label == 0).sum(), (label == 1).sum()) < 2:
        return None, None
    base = f[:, :3]

    def tell(x):
        """가장 비슷한 세 사람의 팀"""
        if not np.isfinite(x).all():
            return OTHER
        far = np.linalg.norm(base - x, axis=1)
        near = far.argsort()[:3]
        return int(np.bincount(label[near], minlength=3).argmax()) if far[near[0]] < 0.4 else OTHER
    return tell, color


def _follow(looks, cams, tell):
    """사람마다 번호를 잇는다. 결과: 순간마다 (번호, 고정된 발 위치, 키), 번호마다 팀"""
    out, live, votes, new = [], {}, {}, 0
    for k, cam in zip(looks, cams):
        h = np.maximum(k.people[:, 3] - k.people[:, 1], 1.0)
        feet, zoom = steady(cam, np.column_stack([(k.people[:, 0] + k.people[:, 2]) / 2, k.people[:, 3]]))
        h = h * zoom
        teams = [tell(x) for x in k.shirts]
        ids = np.full(len(h), -1)
        old = [(i, q) for i, q in live.items() if k.t - q[0] < 1.2]
        if old and len(h):
            gap = np.array([[np.hypot(*(p - q[1] - q[3] * min(k.t - q[0], 0.7))) / ((a + q[2]) / 2) + 1.2 * (OTHER not in (tm, q[4]) and tm != q[4])
                             + 1.5 * abs(np.log(a / q[2])) for p, a, tm in zip(feet, h, teams)] for _, q in old])
            for a, b in assign(gap, 1.7):
                ids[b] = old[a][0]
        for n in range(len(h)):
            if ids[n] < 0:
                ids[n], new = new, new + 1
                speed = np.zeros(2)
            else:
                q = live[ids[n]]
                speed = 0.5 * q[3] + 0.5 * (feet[n] - q[1]) / max(k.t - q[0], 0.1)
            votes.setdefault(int(ids[n]), []).append(k.shirts[n])
            live[int(ids[n])] = (k.t, feet[n], h[n], speed, teams[n])
        out.append((ids, feet, h))
    side = {}
    for i, v in votes.items():  # 멀리 있는 검은 옷은 순간마다 밝기가 달라 보이므로, 이어서 본 가운데 색으로 팀을 정한다
        v = np.array([x for x in v if np.isfinite(x).all()])
        side[i] = tell(np.median(v, axis=0)) if len(v) else OTHER
    return out, side


def _ball(looks, cams, people):
    """순간마다 공의 고정된 위치. 없으면 None. 한자리에 오래 있는 것은 뺀다."""
    seen = []
    for n, (k, cam) in enumerate(zip(looks, cams)):
        c = np.column_stack([(k.balls[:, 0] + k.balls[:, 2]) / 2, k.balls[:, 3]]) if len(k.balls) else np.zeros((0, 2))
        seen += [(n, k.t, float(k.balls[m, 4]), q) for m, q in enumerate(steady(cam, c)[0]) if k.balls[m, 4] >= SURE]
    tall = np.median(np.concatenate([p[2] for p in people])) if any(len(p[2]) for p in people) else 30.0
    if not seen:
        return [None] * len(looks)
    q, t = np.array([s[3] for s in seen]), np.array([s[1] for s in seen])
    keep = []
    for n, s in enumerate(seen):
        near = np.abs(t - t[n]) < SPARE  # 앞뒤로 내내 그 자리에 있었는지
        same = near & (np.hypot(*(q - q[n]).T) < 0.55 * tall)
        if len(np.unique(t[same])) < 0.45 * min(len(np.unique(t[near])), 2 * SPARE * HZ) or np.ptp(t[same]) < 0.7 * SPARE:
            keep.append(s)
    # 앞뒤로 가장 자연스럽게 이어지는 공을 고른다
    best = []
    for n, s in enumerate(keep):
        score, back = s[2], -1
        for m in range(n - 1, -1, -1):
            dt = s[1] - keep[m][1]
            if dt > 2.5:
                break
            if dt <= 0:
                continue
            far = np.hypot(*(s[3] - keep[m][3])) / tall
            v = best[m][0] + s[2] - 0.06 * max(0.0, far - 14 * dt) - 0.05 * dt
            if v > score:
                score, back = v, m
        best.append((score, back))
    out = [None] * len(looks)
    done = np.zeros(len(keep), bool)
    for n in sorted(range(len(keep)), key=lambda n: -best[n][0]):  # 가장 긴 길부터, 빈 곳만 채운다
        path = []
        while n >= 0 and not done[n]:
            path.append(n)
            n = best[n][1]
        for n in path:
            done[n] = True
            if out[keep[n][0]] is None and len(path) > 1:
                out[keep[n][0]] = keep[n][3]
    return out


def touches(looks: list[Look], cams, tell) -> list[Touch]:
    """공을 가졌던 선수를 순서대로. 한 선수가 계속 가지고 있으면 하나로 합친다."""
    cams = _known(cams)
    people, side = _follow(looks, cams, tell)
    ball = _ball(looks, cams, people)
    out, at = [], []
    for n, (k, b) in enumerate(zip(looks, ball)):
        ids, feet, h = people[n]
        if b is None or not len(ids):
            continue
        gap = np.hypot(*(feet - b).T) / h
        m = int(gap.argmin())
        who, team = int(ids[m]), side[int(ids[m])]
        rival = [g for g, i in zip(gap, ids) if side[int(i)] == 1 - team]
        if gap[m] > NEAR or team == OTHER or min(rival, default=9) - gap[m] < CLEAR:
            continue
        if out and k.t - out[-1].end < 4:
            q = out[-1]
            moved = np.hypot(*(feet[m] - at[-1][0])) / ((h[m] + at[-1][1]) / 2)
            old = np.flatnonzero(ids == q.who)  # 앞 선수가 아직 보이면 둘이 떨어져 있어야 다른 사람이다
            apart = np.hypot(*(feet[old[0]] - feet[m])) / h[m] if len(old) else moved
            if who == q.who or team == q.team and (min(apart, moved) < APART):
                q.end, q.who = k.t, who
                at[-1] = feet[m], h[m]
                continue
        out.append(Touch(k.t, k.t, who, team))
        at.append((feet[m], h[m]))
    return out


def spells(got: list[Touch], rest=5.0) -> list[tuple[float, float, int, int]]:
    """같은 팀이 이어 간 구간들: (시작, 끝, 팀, 패스 수). 상대가 뚜렷이 가져가거나 rest초 넘게 비면 끊는다."""
    out, brush = [], 0
    for n, q in enumerate(got):
        last = out[-1] if out else None
        if last and last[2] == q.team and q.start - last[1] < rest:
            out[-1] = (last[0], q.end, q.team, last[3] + 1)
            continue
        # 상대 것으로 한 순간만 보였다가 곧 돌아오면 잘못 본 것으로 여긴다. 한 구간에 한 번까지만
        if (last and last[3] and brush != last[0] and q.end == q.start and n + 1 < len(got) and got[n + 1].team == last[2]
                and got[n + 1].start - last[1] < rest):
            brush = last[0]
            continue
        out.append((q.start, q.end, q.team, 0))
    return out


def spans(t, pan, most=0) -> list[tuple[float, float]]:
    """전개가 있을 만한 구간 most개까지. 패스를 돌리는 동안에는 카메라가 끝까지 가지 않고 조금씩 계속 움직인다.

    most가 0이면 영상 길이에 맞춘다(1분에 하나쯤, 6~12곳).
    """
    t = np.asarray(t, float)
    if len(t) < 30:
        return []
    most = most or min(12, max(6, round((t[-1] - t[0]) / 70)))
    u = path(t, pan)
    grid = np.arange(t[0], t[-1], 0.5)
    u = np.interp(grid, t, u)
    go = np.abs(np.diff(u, prepend=u[0])) > 0.004
    n = 4  # 앞뒤 2초 안에 카메라가 움직였는지
    live = np.convolve(go, np.ones(2 * n + 1), "same") > 0
    mid = (u > 0.1) & (u < 0.9)
    size, out = int(WINDOW * 2), []
    if len(grid) <= size:
        return [(float(t[0]), float(t[-1]))]
    each = np.convolve(live & mid, np.ones(size), "valid") / size
    travel = np.convolve(np.abs(np.diff(u, prepend=u[0])), np.ones(size), "valid")
    score = each - 0.35 * np.maximum(0, travel - 1.0)  # 끝에서 끝으로 바쁘게 오가는 것은 전개가 아니다
    while len(out) < most and score.max() > 0.6:
        k = int(score.argmax())
        out.append((float(grid[k]), float(grid[k] + WINDOW)))
        score[max(0, k - size + 1):k + size] = -1
    return sorted(out)


def watch(file, start: float, tell=lambda t: None, cancelled=lambda: False) -> tuple[list[Look], dict]:
    """잘라 온 영상을 AI로 본다. start는 원래 영상에서의 시작 시각. 결과: (순간마다 찾은 것, {시각: 작은 그림})"""
    det, _ = analysis.make_detector()
    looks, pics = [], {}
    for t, f in frames(file, HZ):
        if cancelled():
            break
        img = f.to_ndarray(format="bgr24")
        with analysis._busy:
            d = det(img, (2, 1), 0.12)  # 두 칸으로 나눠도 세 칸과 같은 수를 세고 더 빠르다
        p, q = d[d[:, 5] == PERSON, :5], d[d[:, 5] == BALL, :5]
        shirts = np.array([shirt_feature(img, x) for x in p], np.float32).reshape(-1, 3)
        looks.append(Look(start + t, p, q[q[:, 4].argsort()[::-1][:4]], shirts, img.shape[1]))
        if not pics or start + t - max(pics) > 0.9:
            pics[start + t] = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        tell(t)
    return looks, pics


def plays(seen: list[list[Look]], cam_at) -> list[tuple[float, float, str, int]]:
    """패스를 여러 번 이어 간 구간: (시작, 끝, 팀을 옷 색으로 부르는 말, 패스 수). cam_at(초)는 그때의 카메라 방향"""
    parts = []
    for k in sorted((k for k in seen if k), key=lambda k: k[0].t):  # 맞붙은 구간은 이어서 센다
        if parts and k[0].t - parts[-1][-1].t < 3:
            parts[-1] = parts[-1] + k
        else:
            parts.append(k)
    parts = [(looks, [_sized(cam_at(k.t), k.width) for k in looks]) for looks in parts]
    tell, colors = shirts_of(parts)
    if tell is None:
        return []
    names = by_color([feature_to_rgb(c) for c in colors])
    return [(a, b, names[team], n) for looks, cams in parts for a, b, team, n in spells(touches(looks, cams, tell)) if n >= ENOUGH]
