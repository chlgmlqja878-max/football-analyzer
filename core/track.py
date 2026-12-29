"""장면마다 찾은 선수를 이어 붙여, 같은 선수가 같은 번호를 갖게 한다."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .pitch import Camera, Pitch
from .teams import OTHER, split_teams

BODY = 1.72  # 평균 키(미터)
MAX_STEP = 12  # 장면이 이보다 많이 비면 그 사이에는 없는 것으로 본다
MARGIN = 3.0  # 경기장 밖으로 이만큼까지만 선수로 본다


@dataclass
class Track:
    id: int
    frames: np.ndarray  # 분석한 장면 번호
    xy: np.ndarray  # 경기장 위치(미터)
    seen: np.ndarray  # 실제로 보였으면 True, 잠깐 가려져 이어 붙였으면 False
    height: np.ndarray  # 화면에서의 키(픽셀)
    team: int = 2
    feat: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    name: str = ""
    keeper: bool = False

    def at(self, i: float):
        """장면 i의 (위치, 보였는지, 화면 키). 그 장면에 없으면 None."""
        f = self.frames
        if i < f[0] or i > f[-1]:
            return None
        k = int(np.searchsorted(f, i))
        if f[k] == i:
            return self.xy[k], bool(self.seen[k]), float(self.height[k])
        if f[k] - f[k - 1] > MAX_STEP:
            return None
        t = (i - f[k - 1]) / (f[k] - f[k - 1])
        mix = lambda a: a[k - 1] * (1 - t) + a[k] * t
        return mix(self.xy), bool(self.seen[k - 1] or self.seen[k]), float(mix(self.height))

    def runs(self, start=0, end=10 ** 9) -> list[np.ndarray]:
        """start~end 장면의 경로. 화면에서 사라졌던 곳에서는 끊는다."""
        a, b = np.searchsorted(self.frames, start), np.searchsorted(self.frames, end, "right")
        if a >= b:
            return []
        gaps = np.flatnonzero(np.diff(self.frames[a:b]) > MAX_STEP) + 1
        return np.split(self.xy[a:b], gaps) if len(gaps) else [self.xy[a:b]]


def assign(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """전체 비용이 가장 작은 짝짓기(헝가리안 방법). limit보다 큰 짝은 버린다."""
    if 0 in cost.shape:
        return []
    flip = cost.shape[0] > cost.shape[1]
    a = np.minimum(cost.T if flip else cost, limit * 4)
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            cur = a[p[j0] - 1] - u[p[j0]] - v[1:]
            better = ~used[1:] & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            j1 = int(np.where(used, np.inf, minv).argmin())
            delta = minv[j1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0] = p[way[j0]]
            j0 = way[j0]
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    pairs = [(j, i) if flip else (i, j) for i, j in pairs]
    return [(i, j) for i, j in pairs if cost[i, j] < limit]


def _px_per_m(cam: Camera, xy: np.ndarray) -> np.ndarray:
    """그 위치에 선 사람 1미터가 화면에서 몇 픽셀인지."""
    fwd = cam.rotation()[2]
    depth = (np.column_stack([xy, np.zeros(len(xy))]) - [cam.x, cam.y, cam.z]) @ fwd
    return cam.f / np.maximum(depth, 0.5)


def _place(cam: Camera, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """상자 → (발 위치 미터, 발 위치 픽셀, 다리가 가려졌는지)"""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    foot = np.column_stack([cx, boxes[:, 3]])
    hidden = np.zeros(len(boxes), bool)
    for i, b in enumerate(boxes):  # 앞사람 상자가 내 발을 덮고 있으면 다리가 가려진 것
        o = (boxes[:, 0] < cx[i]) & (boxes[:, 2] > cx[i]) & (boxes[:, 1] < b[3]) & (boxes[:, 3] > b[3] + 0.08 * (b[3] - b[1]))
        hidden[i] = o.any()
    if hidden.any():  # 머리 위치에 평균 키를 더해 발 위치를 짐작한다
        f = foot.copy()
        for _ in range(6):
            xy = cam.to_pitch(f)
            s = np.where(np.isfinite(xy[:, 0]), _px_per_m(cam, np.nan_to_num(xy)), 0)
            f[:, 1] = np.where(hidden, np.maximum(boxes[:, 3], boxes[:, 1] + BODY * s), foot[:, 1])
        limit = boxes[:, 3] + 1.2 * (boxes[:, 3] - boxes[:, 1])
        foot[:, 1] = np.minimum(f[:, 1], limit)
    return cam.to_pitch(foot), foot, hidden


def _noise(cam: Camera, xy: np.ndarray, sigma_px: float) -> np.ndarray:
    """화면에서 sigma_px 틀렸을 때 경기장에서 얼마나 틀리는지(공분산)."""
    p = cam.to_image([xy])[0]
    q = cam.to_pitch([p + [1, 0], p + [0, 1], p])
    J = np.nan_to_num(np.column_stack([q[0] - q[2], q[1] - q[2]]), nan=5.0)
    return J @ J.T * sigma_px ** 2 + np.eye(2) * 0.02


def _motion(dt: float) -> tuple[np.ndarray, np.ndarray]:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = 3.0 ** 2  # 사람의 가속 정도
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    return F, G @ G.T * q


class _Live:
    def __init__(self, frame, xy, R, h, feat, score):
        self.x = np.array([*xy, 0, 0], float)
        self.P = np.diag([R[0, 0] + .1, R[1, 1] + .1, 9, 9])
        self.last = frame
        self.obs = [(frame, xy, R, h, feat, score)]
        self.feat = feat

    def predict(self, dt):
        F, Q = _motion(dt)
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q
        sp = np.hypot(*self.x[2:])
        if sp > 8.5:
            self.x[2:] *= 8.5 / sp

    def update(self, frame, xy, R, h, feat, score):
        S = self.P[:2, :2] + R
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ (xy - self.x[:2])
        self.P = self.P - K @ self.P[:2]
        self.last = frame
        self.obs.append((frame, xy, R, h, feat, score))
        if np.isfinite(feat).all():
            self.feat = feat if not np.isfinite(self.feat).all() else 0.9 * self.feat + 0.1 * feat


def _color_gap(a, b) -> np.ndarray:
    return np.nan_to_num(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1), nan=0.15)


def _link(dets, cams, pitch: Pitch, fps: float) -> list[list[tuple]]:
    live, done = [], []
    prev = None
    for f in sorted(dets):
        cam = cams[f]
        boxes, score, feat = dets[f]
        dt = (f - prev) / fps if prev is not None else 0.1
        prev = f
        xy, foot, hidden = _place(cam, boxes) if len(boxes) else (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool))
        h = boxes[:, 3] - boxes[:, 1] if len(boxes) else np.zeros(0)
        good = np.isfinite(xy).all(1) & (xy[:, 0] > -MARGIN) & (xy[:, 0] < pitch.length + MARGIN) \
            & (xy[:, 1] > -MARGIN) & (xy[:, 1] < pitch.width + MARGIN)
        if good.any():  # 위치에 비해 너무 작거나 큰 사람(관중, 잘못 찾은 것)은 뺀다
            ratio = h / (BODY * _px_per_m(cam, np.nan_to_num(xy)))
            good &= (ratio < 1.8) & ((ratio > 0.45) | hidden)
        idx = np.flatnonzero(good)
        for t in live:
            t.predict(dt)
        rest = idx
        pool = live
        for lo, hi in ((0.45, 2.0), (0.0, 0.45)):  # 확실한 상자부터 짝짓고, 흐릿한 상자로 끊긴 곳을 메운다
            part = np.array([i for i in rest if lo <= score[i] < hi], int)
            if not len(part) or not pool:
                continue
            exp = cam.to_image([t.x[:2] for t in pool])
            wait = np.array([(f - t.last) / fps for t in pool])
            d = np.linalg.norm(exp[:, None] - foot[part][None], axis=2) / h[part][None]
            d = np.nan_to_num(d, nan=9.0)
            c = _color_gap(np.array([t.feat for t in pool])[:, None], feat[part][None])
            gate = np.minimum(0.45 + 0.6 * wait, 1.3)[:, None]
            cost = np.where((d < gate) & (c < 0.75), d + 0.8 * c, 9.0)
            pairs = assign(cost, 2.0)
            for a, b in pairs:
                i = part[b]
                R = _noise(cam, xy[i], h[i] * (0.18 if hidden[i] else 0.05) + 1.5)
                pool[a].update(f, xy[i], R, h[i], feat[i], score[i])
            hit_t, hit_d = {a for a, _ in pairs}, {part[b] for _, b in pairs}
            pool = [t for k, t in enumerate(pool) if k not in hit_t]
            rest = np.array([i for i in rest if i not in hit_d], int)
        for i in rest:
            if score[i] >= 0.5:
                live.append(_Live(f, xy[i], _noise(cam, xy[i], h[i] * 0.05 + 1.5), h[i], feat[i], score[i]))
        keep = []
        for t in live:
            limit = 1.0 if len(t.obs) >= 5 else 0.25
            (keep if (f - t.last) / fps <= limit else done).append(t)
        live = keep
    return [t.obs for t in done + live if len(t.obs) >= 4]


def _med_feat(obs):
    F = np.array([o[4] for o in obs])
    F = F[np.isfinite(F).all(1)]
    return np.median(F, 0) if len(F) else np.full(3, np.nan)


def _vel(obs, end: bool):
    o = obs[-6:] if end else obs[:6]
    dt = o[-1][0] - o[0][0]
    return (o[-1][1] - o[0][1]) / dt if dt else np.zeros(2)


def _stitch(parts: list[list[tuple]], fps: float) -> list[list[tuple]]:
    """잠깐 놓쳐서 끊긴 조각을 같은 선수로 잇는다."""
    parts = sorted(parts, key=lambda o: o[0][0])
    while True:
        n = len(parts)
        feats = [_med_feat(o) for o in parts]
        best = (1.0, None)
        for i in range(n):
            for j in range(n):
                gap = (parts[j][0][0] - parts[i][-1][0]) / fps
                if i == j or not 0 < gap < 3.0:
                    continue
                a, b = parts[i][-1], parts[j][0]
                g = gap * fps
                go = np.minimum(1.0, 1.0 / max(gap, 1e-6))  # 1초 넘게는 같은 속도로 갔다고 믿지 않는다
                miss = min(np.linalg.norm(a[1] + _vel(parts[i], True) * g * go - b[1]), np.linalg.norm(a[1] - b[1]))
                slack = 1.5 + 2.5 * gap + 2 * np.sqrt(a[2].trace() + b[2].trace())
                color = float(_color_gap(feats[i], feats[j]))
                cost = miss / slack + 1.5 * color + 0.1 * gap
                if color < 0.3 and cost < best[0]:
                    best = (cost, (i, j))
        if best[1] is None:
            return parts
        i, j = best[1]
        parts[i] = parts[i] + parts[j]
        del parts[j]


def _smooth(obs, all_frames: np.ndarray, fps: float):
    """앞뒤 장면을 함께 봐서 떨림을 없앤다(칼만 평활)."""
    fr = all_frames[(all_frames >= obs[0][0]) & (all_frames <= obs[-1][0])]
    by = {o[0]: o for o in obs}
    x, P = np.array([*obs[0][1], 0, 0], float), np.diag([4.0, 4.0, 9.0, 9.0])
    xs, Ps, xp, Pp, Fs = [], [], [], [], []
    for k, f in enumerate(fr):
        F, Q = _motion((f - fr[k - 1]) / fps if k else 0.0)
        x, P = F @ x, F @ P @ F.T + Q + np.eye(4) * 1e-9
        xp.append(x); Pp.append(P); Fs.append(F)
        if f in by:
            _, z, R, *_ = by[f]
            r = z - x[:2]
            S = P[:2, :2] + R
            m2 = r @ np.linalg.solve(S, r)
            if k > 3 and m2 > 9:  # 갑자기 튄 값은 덜 믿는다
                S = P[:2, :2] + R * (m2 / 9)
            K = P[:, :2] @ np.linalg.inv(S)
            x, P = x + K @ r, P - K @ P[:2]
        xs.append(x); Ps.append(P)
    for k in range(len(fr) - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
    seen = np.array([f in by for f in fr])
    h = np.interp(fr, [o[0] for o in obs], [o[3] for o in obs])
    return fr, np.array(xs)[:, :2], seen, h


def _drop_twins(tracks: list[Track]) -> list[Track]:
    """한 사람에게 이름표가 둘 붙은 것을 하나로. 짧은 쪽이 내내 긴 쪽과 같은 자리에 있으면 뺀다."""
    out = []
    for t in sorted(tracks, key=lambda t: -len(t.frames)):
        for o in out:
            both, a, b = np.intersect1d(t.frames, o.frames, return_indices=True)
            if len(both) < 0.8 * len(t.frames) or (t.team != o.team and OTHER not in (t.team, o.team)):
                continue  # 상대 팀 선수는 내내 붙어 다니며 막을 수도 있다
            d = np.linalg.norm(t.xy[a] - o.xy[b], axis=1)
            if np.median(d) < 0.6 and np.quantile(d, 0.9) < 1.0:
                break
        else:
            out.append(t)
    return out


def _is_player(t: Track, pitch: Pitch, center: np.ndarray, fps: float) -> bool:
    """팀 색과 비슷한 옷을 입은 구경꾼, 몸 푸는 사람, 부심이 아닌지"""
    x, y = t.xy.T
    out = np.maximum(np.maximum(-x, x - pitch.length), np.maximum(-y, y - pitch.width))
    if np.mean(out > 0.3) > 0.8:  # 나오는 내내 선 밖에 있다
        return False
    # 부심은 옆줄만 따라다니고 옷 색이 팀과 조금 다르다. 색이 같으면 윙어일 수 있어 빼지 않는다
    beside = np.quantile(np.minimum(np.abs(y), np.abs(pitch.width - y)), 0.9) < 3.0
    return not (beside and t.frames[-1] - t.frames[0] >= 3 * fps and _color_gap(t.feat, center) > 0.35)


def _side(cam: Camera, xy: np.ndarray) -> str:
    """화면 가장자리에 있으면 어느 쪽인지. 가운데면 빈 글"""
    x, y = cam.to_image([xy])[0]
    return "왼쪽" if x < 0.08 * cam.w else "오른쪽" if x > 0.92 * cam.w else "아래" if y > 0.92 * cam.h else ""


def _rejoin(tracks: list[Track], cams: list[Camera], fps: float) -> list[Track]:
    """화면 밖으로 나갔다 같은 쪽으로 돌아온 선수를 잇는다. 헷갈릴 만한 동료가 있으면 잇지 않는다.

    나가 있던 동안의 자리는 짐작하지 않고 비워 둔다.
    """
    def far(a, b):
        """a가 나간 뒤 b 자리에 나타나려면 얼마나 어긋나는지(미터). 이을 수 없는 사이면 무한대"""
        gap = (b.frames[0] - a.frames[-1]) / fps
        if a.team != b.team or not 0 < gap < 12:
            return np.inf
        k = max(0, int(np.searchsorted(a.frames, a.frames[-1] - 0.6 * fps)))
        dt = (a.frames[-1] - a.frames[k]) / fps
        v = (a.xy[-1] - a.xy[k]) / dt if dt else np.zeros(2)
        return float(np.linalg.norm(a.xy[-1] + v * min(1.0, gap) - b.xy[0]))

    tracks = list(tracks)
    while True:
        n, best = len(tracks), None
        d = np.array([[far(a, b) for b in tracks] for a in tracks]).reshape(n, n)
        for i, j in zip(*np.nonzero(np.isfinite(d))):
            a, b = tracks[i], tracks[j]
            gap = (b.frames[0] - a.frames[-1]) / fps
            side = _side(cams[a.frames[-1]], a.xy[-1])
            if gap > 5 or d[i, j] > 3 + 1.5 * gap or _color_gap(a.feat, b.feat) > 0.3 \
                    or not side or side != _side(cams[b.frames[0]], b.xy[0]):
                continue
            rival = min(np.delete(d[i], j).min(initial=np.inf), np.delete(d[:, j], i).min(initial=np.inf))
            if rival - d[i, j] > 4 and (best is None or d[i, j] < best[0]):
                best = d[i, j], i, j
        if best is None:
            return tracks
        _, i, j = best
        a, b = tracks[i], tracks[j]
        join = lambda k: np.concatenate([getattr(a, k), getattr(b, k)])
        feat = np.average([a.feat, b.feat], axis=0, weights=[len(a.frames), len(b.frames)])
        tracks[i] = replace(a, frames=join("frames"), xy=join("xy"), seen=join("seen"), height=join("height"), feat=feat)
        del tracks[j]


def build_tracks(dets: dict, cams: list[Camera], pitch: Pitch, fps: float) -> tuple[list[Track], np.ndarray]:
    """dets: {장면: (상자 Nx4, 점수 N, 색 Nx3)} → 선수 목록과 두 팀의 대표 색"""
    parts = _stitch(_link(dets, cams, pitch, fps), fps)
    parts = [o for o in parts if o[-1][0] - o[0][0] >= 0.7 * fps]
    if not parts:
        return [], np.zeros((2, 3))
    feats = np.array([_med_feat(o) for o in parts])
    team, colors = split_teams(feats, np.array([len(o) for o in parts]))
    frames = np.array(sorted(dets))
    out = []
    for o, k, feat in zip(parts, team, feats):
        t = Track(0, *_smooth(o, frames, fps), int(k), feat)
        out.append(t if k == OTHER or _is_player(t, pitch, colors[k], fps) else replace(t, team=OTHER))
    out = _rejoin(_drop_twins(out), cams, fps)
    out.sort(key=lambda t: (t.team, -len(t.frames)))
    return [replace(t, id=n) for n, t in enumerate(out, 1)], colors
