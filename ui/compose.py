"""한 순간에 영상과 작전판에 무엇을 표시할지 정한다. 창과 영상 파일 저장이 같은 규칙을 쓴다."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from core.cutout import cut_key
from core.ghost import part_at
from core.edit import Placed, tag
from core.metrics import FEW, last_seen, measure, trust
from core.notes import moves_at
from core.project import Result

from .views import team_color, team_inks


@dataclass
class Look:
    """사용자가 켜고 끈 표시들"""
    trail: float = 3.0  # 지나온 길을 몇 초 보여줄지
    hull: bool = True
    box: bool = False
    line: bool = True
    space: bool = False
    manual: bool = False  # 직접 놓은 점도 수치에 넣기
    who: tuple = (0, 1)
    lines: bool = False  # 영상에 경기장 선
    selected: int | None = None
    ink: float = 1.0  # 영상 위 선의 진하기. 0이면 그리지 않음
    focus: bool = True  # 고른 선수나 팀만 또렷하게


@dataclass
class Moved:
    """발표하며 다른 자리로 옮겨 놓은 선수 한 명"""
    note: int  # 그림 번호
    color: object
    line: str  # 이어 주는 선의 색
    a: tuple  # 실제로 있는 자리
    here: bool  # 지금 화면에 실제 선수가 있는지
    b: tuple  # 옮긴 자리
    size_at: float
    label: str
    chosen: bool
    key: tuple = ()  # 오린 그림을 찾는 열쇠
    part: int = 0  # 원래 자리를 덮을 배경의 번호

    def at(self, g: float):
        """g(0~1)만큼 옮겨 간 자리"""
        return tuple(p + (q - p) * g for p, q in zip(self.a, self.b))


def compose(v, b, r: Result, i: int, look: Look, notes, fps: float, size, chosen_note=None) -> list:
    """i 장면의 v(영상)와 b(작전판)를 채우고, 팀별 (보임, 가려짐, 놓은 점, Shape)을 돌려준다."""
    v.players, v.trails, v.overlays, b.players, b.trails, b.shapes = [], [], [], [], [], []
    v.faint, b.faint, b.faint_teams, v.spot, v.ink = {}, {}, {}, None, look.ink  # 흐리게 할 것: 번호 → 남길 진하기
    q = r.squad
    me = q.find(look.selected) if look.focus and look.selected is not None else None
    colors = [team_color(r, k) for k in (0, 1)]
    b.inks = {c.name(): line for c, line in zip(colors, team_inks(colors))}
    v.cam = cam = _camera(r.cams, i)
    v.show_lines = look.lines
    span = look.trail * fps
    w, h = size
    points, by_hand, count = ([], []), ([], []), [[0, 0, 0] for _ in range(3)]
    end = last_seen(q.tracks, i, fps)
    moves, real = moves_at(notes, i), {}  # 옮겨 놓은 선수
    v.moved, b.moved = {}, {}
    here = []
    for t in [*q.tracks, *q.placed]:
        manual = isinstance(t, Placed)
        if t.id == look.selected and not manual:
            for path in t.runs():
                b.trails.append((team_color(r, t.team), path, True))
                v.trails.append((team_color(r, t.team), path, True))
        now = t.at(i if manual else end)
        if now is not None:
            here.append((t, manual, *((now, True, 90.0) if manual else now)))
    feet = cam.to_image([x[2] for x in here]) if here else ()
    for (t, manual, xy, seen, tall), foot in zip(here, feet):
        chosen, color = t.id == look.selected, team_color(r, t.team)
        on = np.isfinite(foot).all() and -40 < foot[0] < w + 40 and 0 < foot[1] < h + 200
        if not on and not manual:
            continue
        label = player_label(t)
        if manual:
            count[t.team][2] += look.manual
        else:
            count[t.team][0 if seen else 1] += 1
        move = None if manual else moves.get(t.id)
        if move:
            real[t.id] = xy, foot if on else None, tall
        if t.team < 2 and not t.keeper and (not manual or look.manual):  # 옮긴 자리도 직접 놓은 점처럼, 켰을 때만 잰다
            spot = np.array(move.b) if move and look.manual else xy
            points[t.team].append(spot)
            if manual or (move and look.manual):
                by_hand[t.team].append(spot)
        if not move:
            b.players.append((t.id, color, xy, seen, chosen, label, manual))
        if me is not None:
            if t is not me:
                v.faint[t.id], b.faint[t.id] = 0.0, 0.62 if t.team == me.team else 0.25
            elif on and not manual:
                v.spot = foot, tall
        elif look.focus and len(look.who) == 1 and t.team not in look.who:
            v.faint[t.id], b.faint[t.id] = 0.0, 0.25
        if on:
            v.players.append((t.id, color, foot, tall, seen, chosen, label, manual))
        if span and not chosen and not manual and look.selected is None and (t.team in look.who or len(look.who) > 1):
            for path in t.runs(i - span, i):
                b.trails.append((color, path, False))
    for who, n in moves.items():
        t = q.find(who)
        if t is None:
            continue
        xy, foot, tall = real.get(who, (None, None, None))  # 지금 화면에 없는 선수라면 옮긴 자리만 보인다
        color, chosen = team_color(r, t.team), n.id == chosen_note
        near = cam.depth(xy if xy is not None else n.b)
        size_at = tall * near if xy is not None else cam.f * 1.8  # 1미터 앞에서의 키. 거리로 나누면 그 자리에서의 키
        v.moved[who] = b.moved[who] = Moved(n.id, color, n.color, n.a if xy is None else tuple(xy), xy is not None, n.b, size_at, player_label(t), chosen, cut_key(n), part_at(n, i, fps))
        b.players.append((who, color, np.array(n.b), True, chosen, player_label(t), False))
    b.view_area = visible_area(cam, r.pitch)
    b.show_hull, b.show_box, b.show_line, b.show_space = look.hull, look.box, look.line, look.space
    out, sure = [], _trust(r, fps)
    for k in (0, 1):
        m = measure(points[k], r.pitch.length, q.first_left == (k == 0))
        if m is not None:
            m.line_known, m.enough, m.missing = sure.at(k, int(i))
            if by_hand[k]:  # 사용자가 놓은 점까지 넣어 재는 경우
                m.enough = m.n >= FEW
                m.line_known |= any(p[0] == m.line_x for p in by_hand[k])
        out.append((*count[k], m))
        if m is None or k not in look.who:
            continue
        color, away = team_color(r, k), me is not None and me.team != k
        if away:
            b.faint_teams[k] = 0.15
        b.shapes.append((k, color, q.teams[k].name, points[k], m))
        if look.hull and len(m.hull) > 2:
            v.overlays.append((color, np.vstack([m.hull, m.hull[:1]]), False, me is not None))
        if look.line and m.line_known:
            v.overlays.append((color, np.array([[m.line_x, 0.0], [m.line_x, r.pitch.width]]), True, me is not None))
    v.notes = b.notes = [(n, n.id == chosen_note) for n in notes if n.visible(i)]
    return out


def _camera(cams, i: float):
    """장면 i의 카메라. 영상 두 장 사이라면 그 중간"""
    a = cams[min(int(i), len(cams) - 1)]
    if i == int(i) or int(i) + 1 >= len(cams):
        return a
    b, t = cams[int(i) + 1], i - int(i)
    return replace(a, **{k: getattr(a, k) * (1 - t) + getattr(b, k) * t for k in ("x", "y", "z", "pan", "tilt", "roll", "f")})


_known: list = []  # 최근에 계산한 것. 재생하는 동안 다시 계산하지 않는다


def _trust(r: Result, fps: float):
    q = r.squad
    key = (q.first_left, fps, r.pitch.length, r.pitch.width)
    for cams, tracks, k, out in list(_known):
        if cams is r.cams and k == key and len(tracks) == len(q.tracks) and all(map(_same, tracks, q.tracks)):
            return out
    out = trust(q.tracks, r.cams, r.pitch, q.first_left, fps)
    _known[:] = [(r.cams, tuple(q.tracks), key, out), *_known[:2]]
    return out


def _same(a, b) -> bool:
    """이름만 고친 것은 다시 계산하지 않는다."""
    return a is b or (a.id, a.team, a.keeper) == (b.id, b.team, b.keeper) and a.xy is b.xy and a.frames is b.frames


def player_label(t) -> str:
    """점 안에 적는 짧은 글"""
    return t.name or ("GK" if t.keeper else tag(t.id))


def visible_area(cam, pitch):
    """카메라 화면에 들어오는 경기장 범위."""
    w, h = cam.w, cam.h
    ys = np.linspace(0, h, 120)
    far = cam.to_pitch([(0, h), (w, h), *((x, y) for x in (w, 0) for y in ys)])
    pts = [far[0], far[1]]
    for side in (far[2:122], far[122:]):  # 먼 쪽 옆줄보다 조금 뒤까지
        good = np.flatnonzero(np.isfinite(side).all(1) & (np.nan_to_num(side[:, 1], nan=-9.0) > -4))
        if len(good):
            pts.append(side[good[0]])
    return np.array(pts) if len(pts) == 4 and np.isfinite(pts).all() else None
