"""주요 장면 찾기: 카메라가 공을 따라간다는 점을 이용해, 카메라 방향만으로 공격·수비·전환 장면을 고른다.

골이 들어갔는지, 누가 공을 가졌는지는 알 수 없으므로 말하지 않는다. 어디까지나 '볼 만한 장면 추천'이다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHORT, LONG = 15.0, 30.0  # 추천 장면 길이(초)


@dataclass
class Pick:
    kind: str  # "left"(왼쪽 골대 앞), "right"(오른쪽 골대 앞), "turn"(빠른 전환)
    start: float
    end: float
    score: float
    peak: float  # 대표 그림으로 쓸 순간
    toward: str = ""  # 전환이 향한 쪽. 골대 앞 장면이면 빠른 전환으로 이어졌다는 뜻
    passes: int = 0  # 같은 팀이 이어 간 패스 수(어림). kind가 "play"(전개)이거나, 그 장면 안에 전개가 있을 때
    team: str = ""  # 패스를 이어 간 팀을 옷 색으로 부르는 말


def path(t, pan) -> np.ndarray:
    """카메라 방향을 0(왼쪽 끝)~1(오른쪽 끝)로. 모르는 순간은 앞뒤로 잇고 떨림을 없앤다."""
    t, pan = np.asarray(t, float), np.asarray(pan, float)
    ok = np.isfinite(pan)
    if ok.sum() < 10:
        return np.full(len(t), 0.5)
    u = np.interp(t, t[ok], pan[ok])
    n = max(3, int(round(2 / np.median(np.diff(t)))) | 1)
    u = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(u, n // 2, "edge"), n), -1)
    lo, hi = np.percentile(u, [2, 98])
    return np.clip((u - lo) / max(hi - lo, 1e-6), 0, 1)


def _runs(on, t, gap):
    """이어진 구간들. 사이가 gap초보다 짧으면 하나로 합친다."""
    out = []
    for i in np.where(on)[0]:
        if out and t[i] - t[out[-1][1]] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _clip(a, b, end):
    """너무 짧거나 길지 않게 맞춘 시작과 끝"""
    if b - a > LONG:
        b = a + LONG
    if b - a < SHORT:
        a, b = b - SHORT, b
    a = max(0.0, a)
    return a, min(end, max(b, a + SHORT))


def find(t, pan, loud=None) -> list[Pick]:
    """좋은 순서로 늘어놓은 추천 장면. loud는 순간마다의 소리 크기 점수(0~1)."""
    t = np.asarray(t, float)
    if len(t) < 30:
        return []
    u, end = path(t, pan), float(t[-1])
    loud = np.zeros(len(t)) if loud is None else np.asarray(loud, float)
    out = []
    for kind, v in (("left", 1 - u), ("right", u)):
        for i, j in _runs(v > 0.78, t, 5.0):
            stay = t[j] - t[i]
            if stay < 3:
                continue
            a, b = _clip(t[i] - 7, t[j] + 3, end)
            on = slice(i, j + 1)
            out.append(Pick(kind, a, b, float(v[on].max() + min(stay, 12) / 12 + 0.2 * loud[on].max()), float(t[i + int(v[on].argmax())])))
    step = max(1, int(round(12 / np.median(np.diff(t)))))
    move = np.zeros(len(t))
    move[step:] = u[step:] - u[:-step]
    for i, j in _runs(np.abs(move) > 0.5, t, 3.0):
        k = i + int(np.abs(move[i:j + 1]).argmax())
        a, b = _clip(t[max(0, i - step)] - 1, t[j] + 4, end)
        out.append(Pick("turn", a, b, float(0.6 + abs(move[k]) + 0.2 * loud[k]), float(t[k]), "right" if move[k] > 0 else "left"))
    goals, turns = [q for q in out if q.kind != "turn"], [q for q in out if q.kind == "turn"]
    alone = []
    for q in turns:  # 전환 끝에 골대 앞까지 갔으면 한 장면으로 본다
        g = next((g for g in goals if g.kind == q.toward and g.start - 6 <= q.peak <= g.end), None)
        if g is None:
            alone.append(q)
            continue
        g.toward, g.score = q.toward, g.score + 0.3
        if q.start < g.start:
            g.start, g.end = _clip(q.start, g.end, end)
    return sorted(goals + alone, key=lambda q: -q.score)


def add_plays(picks: list[Pick], plays, seconds: float) -> list[Pick]:
    """패스를 여러 번 이어 간 구간 [(시작, 끝, 팀, 패스 수)]을 추천에 더한다. 다른 추천과 겹쳐도 따로 둔다."""
    out = list(picks)  # 그림이 차례 번호로 저장되어 있으니 있던 차례는 그대로 둔다
    for a, b, team, passes in sorted(plays, key=lambda x: -x[3]):
        a, b = _clip(a - 2, b + 3, seconds)
        out.append(Pick("play", a, b, min(2.4, 1.5 + 0.12 * passes), (a + b) / 2, "", passes, team))
    return out


def choose(picks: list[Pick], n=10) -> list[Pick]:
    """많이 겹치는 것은 하나만 남기고, 한 종류로 쏠리지 않게 n개를 고른다."""
    out, count = [], {}
    left = list(picks)
    while left and len(out) < n:
        best = max(left, key=lambda q: q.score - 0.12 * count.get(q.kind, 0))
        left.remove(best)
        if any(min(best.end, q.end) - max(best.start, q.start) > 0.5 * min(best.end - best.start, q.end - q.start) for q in out):
            continue
        out.append(best)
        count[best.kind] = count.get(best.kind, 0) + 1
    return out


def attack_at(attack: str, switch: float, start: float, end: float) -> str:
    """이 구간에서 우리 팀이 공격하는 쪽. switch는 전반과 후반이 바뀐 시각(0이면 안 바뀜)"""
    if attack and switch and (start + end) / 2 >= switch:
        return {"left": "right", "right": "left"}[attack]
    return attack


def meaning(p: Pick, attack: str, switch: float = 0.0) -> tuple[str, str]:
    """우리 팀이 공격하는 쪽을 알 때의 (종류, 설명). 종류: attack, defend, play, turn"""
    if p.kind == "play":
        return "play", f"{p.team}이 패스로 풀어 간 전개"
    attack = attack_at(attack, switch, p.start, p.end)
    side = p.toward if p.kind == "turn" else p.kind
    ours = side == attack
    if p.kind == "turn":
        return "turn", ("우리 팀 공격" if ours else "우리 팀 골대") + " 쪽으로 빠른 전환"
    after = " (빠른 전환 뒤)" if p.toward else ""
    return ("attack", "우리 팀 공격" + after) if ours else ("defend", "우리 팀 수비" + after)
