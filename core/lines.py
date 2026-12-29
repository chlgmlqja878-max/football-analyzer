"""경기장 선 자동 맞추기.

영상 전체에서 고른 여러 화면의 흰 선을 한꺼번에 놓고, 그 선들을 가장 많이 설명하는 카메라 자리와 경기장 크기를 찾는다.
화면 하나로는 답이 여러 개지만, 양쪽 골대까지 본 화면들을 함께 쓰면 답이 하나로 모인다.
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import cv2
import numpy as np

from .pitch import CIRCLE_R, Camera, Pitch

W0 = 640  # 이 너비로 맞춰서 선을 찾는다


def turf(img: np.ndarray) -> np.ndarray:
    """잔디로 보이는 곳. 조명 때문에 하얗게 뜬 잔디도 초록 기운이 조금은 남아 있다."""
    b, g, r = (cv2.boxFilter(img[..., k].astype(np.float32), -1, (9, 9)) for k in range(3))
    green = (g > r + 1) & (g > b + 1) & (g > 25)
    return cv2.boxFilter(green.astype(np.float32), -1, (25, 13)) > 0.55


def find_lines(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """잔디 위의 가늘고 긴 흰 선: (조각들 (x1, y1, x2, y2) 원래 크기 기준, 가장 가까운 선까지의 거리 그림 640 너비)"""
    k = W0 / img.shape[1]
    if abs(k - 1) > 0.01:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.7)
    ridge = np.zeros_like(gray)
    for w in (3, 5):  # 양옆보다 밝은 가느다란 줄
        for dx, dy in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a, b = np.roll(gray, (dy * w, dx * w), (0, 1)), np.roll(gray, (-dy * w, -dx * w), (0, 1))
            ridge = np.maximum(ridge, gray - np.maximum(a, b))
    noise = cv2.boxFilter(ridge, -1, (61, 31))
    mask = ((ridge > 5) & (ridge > 2.2 * noise) & turf(img)).astype(np.uint8)
    mask[:6] = mask[-6:] = 0
    mask[:, :6] = mask[:, -6:] = 0
    n, label, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    long = np.hypot(stat[:, cv2.CC_STAT_WIDTH], stat[:, cv2.CC_STAT_HEIGHT]) >= 28  # 잔디 무늬 같은 부스러기 버리기
    long[0] = False
    clean = long[label].astype(np.uint8)
    seg = [np.asarray(q, float).reshape(-1, 4) for q in (
        cv2.HoughLinesP(mask * 255, 1, np.pi / 360, 22, minLineLength=30, maxLineGap=5),
        cv2.HoughLinesP(clean * 255, 1, np.pi / 180, 10, minLineLength=12, maxLineGap=2)) if q is not None]
    away = cv2.distanceTransform(1 - clean, cv2.DIST_L2, 5)
    return (np.concatenate(seg) if seg else np.zeros((0, 4))) / k, np.minimum(away, 40).astype(np.float32)


# 전체 맞추기 -------------------------------------------------------------
HALF_BOX, HALF_SMALL = 20.16, 9.16


class Marks:
    """여러 화면에서 찾은 선 조각 모음. 카메라 방향(rel)은 첫 화면 기준의 상대 방향이다."""

    def __init__(self, found, keep=60):
        view, seg = [], []
        for k, (_, s, _) in enumerate(found):
            size = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
            for i in size.argsort()[::-1][:keep]:
                view.append(k)
                seg.append(s[i])
        self.cams = [c for c, *_ in found]
        self.away = [a for *_, a in found]
        self.view = np.array(view, int)
        self.seg = np.array(seg, float).reshape(-1, 2, 2)
        w = self.cams[0].w if self.cams else W0
        self.k = W0 / w  # 화면 크기와 상관없이 640 너비의 픽셀로 잰다
        self.weight = np.minimum(np.hypot(*(self.seg[:, 1] - self.seg[:, 0]).T) * self.k, 160)

        self.mid = np.array([(c.w / 2, c.h / 2) for c in self.cams])
        self.f_all = np.array([c.f for c in self.cams])
        self._R = {}

    def turns(self, stretch=1.0) -> np.ndarray:
        """화면마다의 자세 (화면, 3, 3). stretch는 확대 정도를 고칠 때 쓴다."""
        if stretch not in self._R:
            if len(self._R) > 50:
                self._R.clear()
            self._R[stretch] = np.array([replace(c, pan=c.pan / stretch).rotation() for c in self.cams])
        return self._R[stretch]

    def rays(self, stretch=1.0, some=slice(None), tweak=None) -> np.ndarray:
        """조각 양 끝이 가리키는 방향 (조각, 2, 3). tweak은 화면마다 바로잡는 값(화면, 4)."""
        v = self.view[some]
        f = self.f_all[v] * stretch
        R = self.turns(stretch)
        if tweak is not None:
            f = f * np.exp(tweak[v, 3])
            R = np.einsum("kji,kjl->kil", _spins(tweak[:, :3]), R)
        uv = (self.seg[some] - self.mid[v][:, None]) / f[:, None, None]
        q = np.concatenate([uv, np.ones((*uv.shape[:2], 1))], -1)
        d = np.einsum("nej,njk->nek", q, R[v])
        self.f = f * self.k
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _lines(W, L):
    """(세로 방향 선인지, 위치, 시작, 끝) — 값은 경기장 크기마다 하나씩"""
    c, z = W / 2, 0 * W
    out = [(0, W, z, L), (0, z, z, L), (1, L / 2, z, W)]
    for x0, s in ((z, 1), (L, -1)):
        out.append((1, x0, z, W))
        for d, h in ((16.5, HALF_BOX), (5.5, HALF_SMALL)):
            a, b = np.minimum(x0, x0 + s * d), np.maximum(x0, x0 + s * d)
            out += [(1, x0 + s * d, c - h, c + h), (0, c - h, a, b), (0, c + h, a, b)]
    return out


def misses(d, f, C, W, L, sides=True):
    """조각마다 경기장 선 각각과의 차이(픽셀): (답 후보, 조각, 선). d는 경기장 방향으로 돌린 (답, 조각, 2, 3)."""
    x, y, z = (C[:, k, None, None] for k in range(3))
    down = np.where(d[..., 2] < -1e-4, -d[..., 2], np.nan)
    gx, gy = x + d[..., 0] * z / down, y + d[..., 1] * z / down
    out = []
    todo = _lines(W, L)
    for upright, at, a, b in todo if sides else todo[:3]:
        at, a, b = (np.broadcast_to(np.asarray(q, float), W.shape)[:, None, None] for q in (at, a, b))
        if upright:  # x = at 인 선: 카메라와 선이 이루는 평면과의 각도
            e = np.abs((at - x) * d[..., 2] + z * d[..., 0]) / np.hypot(at - x, z)
            far = np.maximum(a - gy, gy - b)
        else:
            e = np.abs((at - y) * d[..., 2] + z * d[..., 1]) / np.hypot(at - y, z)
            far = np.maximum(a - gx, gx - b)
        e = np.where(far > 1.0, np.inf, e)  # 선이 끝난 곳 너머
        out.append(e.max(-1))
    mid = W[:, None, None] / 2
    rounds = [(L / 2, None)] + ([(0 * L + 11, 1), (L - 11, -1)] if sides else [])
    for cx, side in rounds:
        cx = cx[:, None, None]
        rx, ry = gx - cx, gy - mid
        r = np.hypot(rx, ry)
        qx, qy = cx + rx / r * CIRCLE_R, mid + ry / r * CIRCLE_R
        v = np.stack([qx - x, qy - y, np.broadcast_to(-z, qx.shape)], -1)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        e = np.linalg.norm(np.cross(v, d), axis=-1)
        if side:  # 박스 밖으로 나온 부분만 그려져 있다
            e = np.where((qx - cx) * side < 5.5 - 0.5, np.inf, e)
        out.append(e.max(-1))
    return np.nan_to_num(np.stack(out, -1), nan=1e6, posinf=1e6) * f[None, :, None]


# 선마다의 중요도: 가까운 옆줄, 하프라인, 센터서클이 먼저다. 먼 옆줄은 벽 아래 경계와 헷갈리기 쉬워 낮게 본다
KEY = np.array([1, 0.3, 1] + [0.4, 0.5, 0.2, 0.4, 0.1, 0.1, 0.1] * 2 + [1.5, 0.2, 0.2])


def credit(e, weight, tol, cap):
    """선마다 설명되는 조각 길이의 합. 한도(cap)를 두어, 긴 옆줄 하나가 점수를 독차지하지 못하게 한다. (답, 조각, 선) → (답, 선)"""
    best = e.argmin(-1)
    got = np.maximum(0, 1 - (e.min(-1) / tol) ** 2) * weight
    return np.minimum(np.stack([(got * (best == k)).sum(1) for k in range(e.shape[-1])], -1), cap)


def _score(marks, rays, G, C, W, L, tol, cap, sides=True, block=400, tick=lambda u: None):
    out = []
    for i in range(0, len(G), block):
        tick(i / len(G))
        g = slice(i, i + block)
        d = np.einsum("hij,nej->hnei", G[g], rays)
        out.append(credit(misses(d, marks.f, C[g], W[g], L[g], sides), marks.weight, tol, cap) @ (KEY if sides else KEY[[0, 1, 2, 17]]))
    return np.concatenate(out)


def _bundles(rays, weight, f, tol=2.5, top=8):
    """같은 선으로 보이는 조각끼리 묶는다. 결과: 카메라와 그 선이 이루는 평면의 방향들(긴 것부터)"""
    n = np.cross(rays[:, 0], rays[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.where(n[:, 2:] > 0, -1, 1)
    left, out = weight.copy(), []
    e = np.abs(np.einsum("nej,mj->nme", rays, n)).max(-1) * f[:, None]  # 조각 n이 평면 m에 드는가
    for _ in range(top):
        gain = ((e < tol) * left[:, None]).sum(0)
        m = int(gain.argmax())
        if gain[m] < 60:
            break
        inside = e[:, m] < tol
        _, _, vt = np.linalg.svd((rays[inside] * np.sqrt(left[inside])[:, None, None]).reshape(-1, 3), full_matrices=False)
        v = vt[2] * (-1 if vt[2][2] > 0 else 1)
        out.append((v, float(gain[m])))
        left = np.where(inside, 0, left)
    return out


def _triad(a, b):
    """두 방향으로 자세를 정한다"""
    u = a / np.linalg.norm(a)
    w = np.cross(a, b)
    w /= np.linalg.norm(w)
    return np.stack([u, w, np.cross(u, w)], 1)


def _guesses(marks, rays):
    """가까운 옆줄과 하프라인으로 보이는 묶음 짝마다, 가능한 카메라 자세를 늘어놓는다."""
    groups = _bundles(rays, marks.weight, marks.f)
    out = []
    for n, _ in groups[:4]:
        for m, _ in groups:
            for sign in (1, -1):
                c = float(n @ m) * sign
                if abs(c) > 0.75:
                    continue
                for a in np.geomspace(0.4, 9, 26):  # 옆줄에서 떨어진 거리 / 높이
                    s = c * np.sqrt(1 + a * a) / a
                    if abs(s) > 0.995:
                        continue
                    b = s / np.sqrt(1 - s * s)  # 하프라인까지 옆으로 떨어진 거리 / 높이
                    G = _triad(np.array([0, 1, -a]), np.array([-1, 0, -b])) @ _triad(n, m * sign).T
                    if G[2, 2] > 0.93 and abs(b) < 12:
                        out.append((G, a, b))
    return out


def _parallels(marks, rays, pick, top=12):
    """중앙선과 나란한 선(골라인, 큰 네모 앞선)으로 짐작한다: [(자세 G, b, 높이, 길이)]

    카메라가 높으면 가까운 옆줄은 구석에만 잠깐 보이고, 가로지르는 선들이 가장 길게 보인다.
    나란한 두 선이 만나는 방향이 경기장의 세로 방향이고, 그 둘레로 얼마나 기울었는지는 하나씩 넣어 본다.
    """
    groups = [n for n, _ in _bundles(rays, marks.weight, marks.f)[:7]]
    look = marks.turns()[:, 2].mean(0)  # 화면들이 바라본 방향. 카메라는 경기장 안쪽을 본다
    G, B, Z, Ls = [], [], [], []
    for i, n in enumerate(groups):
        for m in groups[i + 1:]:
            y = np.cross(n, m)
            if np.linalg.norm(y) < 0.12:
                continue
            y /= np.linalg.norm(y)
            y = -y if y @ look > 0 else y
            if abs(y[2]) > 0.37:
                continue
            up = np.array([0, 0, 1.0]) - y[2] * y
            up /= np.linalg.norm(up)
            for a in np.radians(np.arange(-20, 20.1, 1.25)):
                z = np.cos(a) * up + np.sin(a) * np.cross(y, up)
                g = np.stack([np.cross(y, z), y, z])
                (p, _, q), (r, _, s) = g @ n, g @ m
                if min(abs(p), abs(r)) < 0.02:
                    continue
                for half, other in ((q / p, s / r), (s / r, q / p)):  # 높이의 몇 배만큼 옆에 있는 선인지
                    for L in (92.0, 98.0, 104.0, 110.0):
                        for far in (L / 2, L / 2 - 16.5):
                            h = far / max(abs(other - half), 1e-6)
                            if 1.2 < h < 16 and abs(half * h) < 0.45 * L:
                                G.append(g), B.append(half), Z.append(h), Ls.append(L)
    if not G:
        return []
    G, B, Z, Ls = (np.array(q) for q in (G, B, Z, Ls))
    seg, f, weight, score = rays[pick], marks.f[pick], marks.weight[pick], []
    for i in range(0, len(G), 800):
        k = slice(i, i + 800)
        d = np.einsum("hij,nej->hnei", G[k], seg)
        x, z = -B[k] * Z[k], Z[k]  # 가운데를 0으로 본 카메라 자리
        e = np.stack([(np.abs((at - x)[:, None, None] * d[..., 2] + z[:, None, None] * d[..., 0]) / np.hypot(at - x, z)[:, None, None]).max(-1)
                      for at in (0 * x, -Ls[k] / 2, Ls[k] / 2, 16.5 - Ls[k] / 2, Ls[k] / 2 - 16.5)], -1) * f[None, :, None]
        score.append(credit(e, weight, 8.0, 0.12 * weight.sum()).sum(-1))
    out = []
    for i in np.concatenate(score).argsort()[::-1]:
        if all(abs(Z[i] - z) > 0.6 or abs(B[i] * Z[i] - b * z) > 3 or abs(Ls[i] - L) > 7 or np.trace(G[i] @ g.T) < 2.998 for g, b, z, L in out):
            out.append((G[i], B[i], Z[i], Ls[i]))
            if len(out) >= top:
                break
    return out


def _turn(r):
    return cv2.Rodrigues(np.asarray(r, float))[0]


def _spins(r):
    """돌림 여러 개를 한꺼번에 (n, 3) → (n, 3, 3)"""
    a = np.linalg.norm(r, axis=1)
    x, y, z = (r / np.maximum(a, 1e-12)[:, None]).T
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


# 화면마다 바로잡을 수 있는 폭: 위아래, 좌우, 기울임(라디안), 확대(비율)
TWEAK = np.array([1.5e-3, 3e-3, 3e-3, 0.004])
# 옆으로 돌수록 쌓이는 밀림의 폭 (1라디안 돌았을 때). 배경이 어두운 쪽은 방향과 확대가 함께 밀린다
DRIFT = np.array([0.04, 0.06, 0.03, 0.15])
CALM = np.radians(20)  # 가운데에서 이만큼까지는 밀림이 없다고 본다


class Bend(NamedTuple):
    own: np.ndarray  # 화면마다의 보정 (화면, 4)
    ramp: np.ndarray  # 왼쪽·오른쪽으로 얼마나 돌았는지 (화면, 2)
    drift: np.ndarray  # 왼쪽·오른쪽 밀림 (2, 4)

    @property
    def whole(self):
        return self.own + self.ramp @ self.drift


def ramps(pan) -> np.ndarray:
    pan = np.atleast_1d(pan)
    return np.stack([np.maximum(0, -pan - CALM), np.maximum(0, pan - CALM)], -1)


def _start(marks, G, C, W, L, stretch=1.0) -> Bend:
    return Bend(np.zeros((len(marks.cams), 4)), ramps([c.pan for c in poses(marks, G, C, W, L, stretch)]), np.zeros((2, 4)))


def refine(marks, G, C, W, L, stretch=1.0, tols=(9, 7, 5, 4, 3, 2.5, 2.5, 2.5), known=None, even=False, tweak=None):
    """가까운 선에 짝지어 조금씩 다듬기를 되풀이한다. 결과: (자세, 자리, 너비, 길이, 확대 보정, 화면별 보정)"""
    base, nv = G, len(marks.cams)
    bend = tweak or _start(marks, G, C, W, L, stretch)
    ramp, N = bend.ramp, 17  # 앞의 17개는 모두가 함께 쓰는 값
    whole = lambda q: q[N:].reshape(-1, 4) + ramp @ q[9:N].reshape(2, 4)
    p = np.concatenate([[*C, 0, 0, 0, W, L, np.log(stretch)], bend.drift.ravel(), bend.own.ravel()])
    soft = np.concatenate([[1 / 40, 1 / 40, 1 / 8, 0, 0, 0, 1 / 25, 1 / 25, 1 / 0.15], np.tile(1 / DRIFT, 2), np.tile(1 / TWEAK, nv)])
    if known is not None:
        soft[6:8] = 1e3
    p0 = np.concatenate([[L / 2, W + 6, 3, 0, 0, 0, 64 if known is None else W, 102 if known is None else L, 0.0], np.zeros(8 + 4 * nv)])

    def all_misses(ps, some=slice(None)):
        """여러 답을 한 번에 계산한다: (답, 조각, 선)"""
        ps = np.atleast_2d(ps)
        d = np.stack([np.einsum("ij,nej->nei", _turn(q[3:6]) @ base, marks.rays(float(np.exp(q[8])), some, whole(q)))
                      for q in ps])
        return misses(d, marks.f, ps[:, :3], ps[:, 6], ps[:, 7])

    # 화면별 보정은 자기 화면의 조각에만 영향을 주므로 모든 화면을 한꺼번에 흔들어 본다
    shake = np.concatenate([np.eye(len(p))[:9], [np.concatenate([np.zeros(N), np.tile(np.eye(4)[k], nv)]) for k in range(4)]])
    size = np.array([1e-4] * 9 + [1e-6] * 4)
    shake *= size[:, None]
    for tol in tols:
        e = all_misses(p)[0]
        pair = e.argmin(1)
        near = np.where(e.min(1) < tol)[0]
        if len(near) < 12:
            return None
        heavy = marks.weight[near]
        if even:  # 선 종류마다 힘을 고르게 나눈다
            total = np.bincount(pair[near], heavy, minlength=e.shape[1])
            heavy = heavy * 1500 / np.maximum(total, 300)[pair[near]]
        rays_at = lambda q: np.minimum(all_misses(q, near)[:, np.arange(len(near)), pair[near]], 1e3)
        for _ in range(3):
            r, *side = rays_at(np.concatenate([p[None], p + shake, p - shake]))
            wt = np.sqrt(heavy / 40) / np.sqrt(np.maximum(1, r))
            D = ((np.array(side[:13]) - side[13:]) / (2 * size[:, None])).T
            J = np.zeros((len(near), len(p)))
            J[:, :9] = D[:, :9]
            at = marks.view[near]
            for k in range(4):
                J[np.arange(len(near)), N + 4 * at + k] = D[:, 9 + k]
                J[:, 9 + k], J[:, 13 + k] = (D[:, 9 + k] * ramp[at, side] for side in (0, 1))
            J = np.where(np.abs(J) > 1e6, 0, J) * wt[:, None]
            step = -np.linalg.solve(J.T @ J + np.diag(soft ** 2 + 1e-9), J.T @ (r * wt) + soft ** 2 * (p - p0))
            tries = [q for q in (p + step * k for k in (1, 0.4, 0.1)) if q[2] > 0.4]
            if not tries:
                break
            bind = lambda q: ((q - p0) ** 2 * soft ** 2).sum(-1)
            cost = (np.minimum(rays_at(np.array(tries)), 2 * tol) ** 2 * wt ** 2).sum(1) + bind(np.array(tries))
            if cost.min() >= (np.minimum(r, 2 * tol) ** 2 * wt ** 2).sum() + bind(p):
                break
            p = tries[int(cost.argmin())]
    marks.rays()
    return _turn(p[3:6]) @ base, p[:3], float(p[6]), float(p[7]), float(np.exp(p[8])), Bend(p[N:].reshape(-1, 4), ramp, p[9:N].reshape(2, 4))


def _shapes(W, L):
    """경기장 선 모양을 1m 간격의 점으로"""
    pitch, out = Pitch(L, W), []
    for x1, y1, x2, y2 in pitch.lines().values():
        t = np.linspace(0, 1, max(6, int(np.hypot(x2 - x1, y2 - y1))))[:, None]
        out.append(np.array([x1, y1]) + t * np.array([x2 - x1, y2 - y1]))
    a = np.linspace(0, 2 * np.pi, 72)
    out.append(np.column_stack([L / 2 + CIRCLE_R * np.cos(a), W / 2 + CIRCLE_R * np.sin(a)]))
    a = np.arccos(5.5 / CIRCLE_R) * np.linspace(-1, 1, 16)
    for x0, s in ((11, 1), (L - 11, -1)):
        out.append(np.column_stack([x0 + s * CIRCLE_R * np.cos(a), W / 2 + CIRCLE_R * np.sin(a)]))
    return out


def poses(marks, G, C, W, L, stretch=1.0, tweak=None) -> list[Camera]:
    """화면마다 경기장 기준의 카메라"""
    out, w = [], None if tweak is None else tweak.whole
    for k, (cam, R) in enumerate(zip(marks.cams, marks.turns(stretch))):
        f = cam.f * stretch
        if tweak is not None:
            R, f = _turn(w[k, :3]).T @ R, f * np.exp(w[k, 3])
        out.append(as_camera(R @ G.T, C, f, cam.w, cam.h))
    return out


def as_camera(R, C, f, w, h) -> Camera:
    pan, tilt = np.arctan2(R[2, 0], -R[2, 1]), np.arcsin(np.clip(-R[2, 2], -1, 1))
    flat = Camera(0, 0, 0, pan, tilt, 0, 1).rotation()
    return Camera(*map(float, C), float(pan), float(tilt), float(np.arctan2(R[0] @ flat[1], R[0] @ flat[0])), float(f), w, h)


def covered(marks, G, C, W, L, stretch=1.0, tweak=None, tol=3.0) -> tuple[float, np.ndarray]:
    """그려져야 할 선마다 실제로 흰 선이 있는 정도. 긴 옆줄이나 작은 원이나 똑같이 한 몫으로 친다."""
    shapes = _shapes(W, L)
    cut = np.cumsum([0] + [len(q) for q in shapes])
    pts = np.column_stack([np.concatenate(shapes), np.ones(cut[-1])])
    hit, size = np.zeros(len(shapes)), np.zeros(len(shapes))
    for cam, away in zip(poses(marks, G, C, W, L, stretch, tweak), marks.away):
        q = pts @ cam.H().T
        ok = q[:, 2] > 0.3
        uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None] * marks.k
        h, w = away.shape
        ok &= (uv[:, 0] > 8) & (uv[:, 0] < w - 8) & (uv[:, 1] > 8) & (uv[:, 1] < h - 8)
        near = np.zeros(len(pts))
        near[ok] = np.maximum(0, 1 - (away[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] / tol) ** 2)
        for i, (a, b) in enumerate(zip(cut, cut[1:])):
            o = ok[a:b]
            if o.sum() < 5:
                continue
            u = uv[a:b][o]
            long = min(1.0, np.hypot(*(u.max(0) - u.min(0))) / 120)
            hit[i] += long * near[a:b][o].mean()
            size[i] += long
    each = np.where(size > 0.5, hit / np.maximum(size, 1e-6), np.nan)
    share = np.minimum(size, 4) / 4
    return float(np.nansum(each * share) / max(np.nansum(share * ~np.isnan(each)), 1e-6)), each


def _varied(marks, n):
    """긴 조각만 고르면 원이 빠지므로, 화면마다 긴 것 절반과 나머지 절반을 섞는다."""
    out = []
    each = max(4, n // max(1, len(marks.cams)))
    for k in range(len(marks.cams)):
        at = np.where(marks.view == k)[0]
        at = at[marks.weight[at].argsort()[::-1]]
        rest = at[each // 2:]
        out += [*at[:each // 2], *rest[np.linspace(0, len(rest) - 1, min(len(rest), each - each // 2)).astype(int)]]
    return np.unique(np.array(out, int))


def quality(marks, *answer) -> float:
    """0~1. 그려져야 할 자리에 실제로 선이 있는 정도를 중요도에 따라 평균한다."""
    each = covered(marks, *answer)[1]
    seen = ~np.isnan(each)
    if not seen[[0, 2, 17]].all():
        return 0.0
    return float((each[seen] * KEY[seen]).sum() / KEY[seen].sum())


def apart(C, W, L, D, V, M) -> float:
    """두 답이 얼마나 다른지(m). 가운데에서 잰 자리로 비교해, 너비만 다른 답은 같은 답으로 본다.
    저화질로는 너비를 가리기 어려워서 나중에 선명한 화면으로 따로 찾는다."""
    return float(np.linalg.norm(np.subtract(C, D) - ((L - M) / 2, (W - V) / 2, 0)) + abs(L - M))


def _apart(s, G, C, W, L, most):
    """점수가 높은 순서로, 서로 다른 답만"""
    out = []
    for i in s.argsort()[::-1]:
        if any(apart(C[i], W[i], L[i], *q[2:5]) < 6 for q in out):
            continue
        out.append((s[i], G[i], C[i], W[i], L[i]))
        if len(out) >= most:
            break
    return out


def _by_touchline(marks, rays, pick, few, cap, tell):
    """가까운 옆줄과 중앙선이 길게 보일 때 (낮은 카메라)"""
    guess = _guesses(marks, rays)
    if not guess:
        return []
    seg = rays[pick].astype(np.float32)
    zs, Ws = np.geomspace(1.2, 9, 30), np.arange(44, 78, 3.0)
    G = np.array([g for g, *_ in guess])
    a, b = np.array([g[1] for g in guess]), np.array([g[2] for g in guess])
    H, Z, V = (q.ravel() for q in np.meshgrid(np.arange(len(G)), zs, Ws, indexing="ij"))
    ok = (a[H] * Z > 0.3) & (a[H] * Z < 25) & (np.abs(b[H] * Z) < 25)
    H, Z, V = H[ok], Z[ok], V[ok]
    L0 = np.full(len(H), 104.0)
    C = np.stack([L0 / 2 - b[H] * Z, V + a[H] * Z, Z], 1)
    s = _score(few, seg, G[H], C, V, L0, 8.0, cap, False, tick=lambda u: tell(0.7 * u))
    top = s.argsort()[::-1][:160]
    H, Z, V = H[top], Z[top], V[top]
    Ls = np.arange(88, 122, 4.0)
    H, Z, V, L1 = np.repeat(H, len(Ls)), np.repeat(Z, len(Ls)), np.repeat(V, len(Ls)), np.tile(Ls, len(top))
    C = np.stack([L1 / 2 - b[H] * Z, V + a[H] * Z, Z], 1)
    s = _score(few, seg, G[H], C, V, L1, 7.0, cap, tick=lambda u: tell(0.7 + 0.3 * u))
    return _apart(s, G[H], C, V, L1, 10)


def _by_parallels(marks, rays, pick, few, cap, tell):
    """가로지르는 선들이 길게 보일 때 (높은 카메라). 세로 자리와 너비는 하나씩 넣어 본다."""
    guess = _parallels(marks, rays, pick)
    if not guess:
        return []
    H, A, V = (q.ravel() for q in np.meshgrid(np.arange(len(guess)), np.geomspace(0.5, 25, 16), np.arange(44, 78, 3.0), indexing="ij"))
    G, b, Z, L = (np.array(q) for q in zip(*guess))
    C = np.stack([(L / 2 - b * Z)[H], V + A, Z[H]], 1)
    s = _score(few, rays[pick].astype(np.float32), G[H], C, V, L[H], 7.0, cap, tick=tell)
    return _apart(s, G[H], C, V, L[H], 8)


def fit(found, tell=lambda p: None):
    """결과: 답 후보들을 좋은 순서로 [(점수, 자세 G, 자리 C, 너비, 길이, 확대 보정, 화면별 보정)]"""
    marks = Marks(found)
    if len(marks.view) < 20:
        return marks, []
    rays = marks.rays()
    pick = _varied(marks, 320)
    cap = 0.03 * marks.weight[pick].sum()
    few = Marks.__new__(Marks)
    few.f, few.weight = marks.f[pick], marks.weight[pick]
    out = _by_touchline(marks, rays, pick, few, cap, lambda u: tell(0.45 * u)) + _by_parallels(marks, rays, pick, few, cap, lambda u: tell(0.45 + 0.2 * u))
    # 첫 점수가 뚜렷이 낮은 답은 다듬어 볼 것도 없다
    out = [q for q in sorted(out, key=lambda q: -q[0]) if q[0] > 0.85 * max(p[0] for p in out)][:6]
    tell(0.65)
    best = []
    for k, (_, g, c, w, l) in enumerate(out):
        r = refine(marks, g, c, w, l)
        if r and np.isfinite(covered(marks, *r)[1][17]):
            r = refine(marks, *r[:5], (4, 3, 2.5, 2.5, 2), even=True, tweak=r[5])
            if r:
                best.append((quality(marks, *r), *r))
        tell(0.65 + 0.35 * (k + 1) / len(out))
    best.sort(key=lambda q: -q[0])
    return marks, best
