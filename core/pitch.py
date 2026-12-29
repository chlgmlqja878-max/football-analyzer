"""경기장 규격과, 화면 위치 ↔ 경기장 위치(미터) 변환.

좌표: x = 왼쪽 골라인(0) → 오른쪽 골라인(length), y = 먼 옆줄(0) → 카메라 쪽 옆줄(width).
카메라는 한 자리에서 좌우·위아래로 돌고 확대만 한다고 본다(삼각대 촬영).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

CIRCLE_R = 9.15


@dataclass(frozen=True)
class Pitch:
    length: float = 105.0
    width: float = 68.0

    def lines(self) -> dict[str, tuple]:
        """이름 -> (x1, y1, x2, y2)"""
        L, W, c = self.length, self.width, self.width / 2
        out = {"near_touch": (0, W, L, W), "far_touch": (0, 0, L, 0), "halfway": (L / 2, 0, L / 2, W)}
        for side, x0, s in (("left", 0, 1), ("right", L, -1)):
            out[f"{side}_goal"] = (x0, 0, x0, W)
            for box, d, h in (("box", 16.5, 20.16), ("small", 5.5, 9.16)):
                out[f"{side}_{box}_front"] = (x0 + s * d, c - h, x0 + s * d, c + h)
                out[f"{side}_{box}_far"] = (x0, c - h, x0 + s * d, c - h)
                out[f"{side}_{box}_near"] = (x0, c + h, x0 + s * d, c + h)
        return out

    def circles(self) -> dict[str, tuple]:
        c = self.width / 2
        return {"center_circle": (self.length / 2, c, CIRCLE_R), "left_arc": (11, c, CIRCLE_R),
                "right_arc": (self.length - 11, c, CIRCLE_R)}


@dataclass(frozen=True)
class Camera:
    x: float
    y: float
    z: float
    pan: float
    tilt: float
    roll: float
    f: float
    w: int = 1920
    h: int = 1080

    def rotation(self) -> np.ndarray:
        cp, sp, ct, st = np.cos(self.pan), np.sin(self.pan), np.cos(self.tilt), np.sin(self.tilt)
        fwd = np.array([sp * ct, -cp * ct, -st])
        right = np.array([cp, sp, 0.0])
        down = np.cross(right, fwd)
        cr, sr = np.cos(self.roll), np.sin(self.roll)
        return np.stack([cr * right + sr * down, -sr * right + cr * down, fwd])

    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1.0]])

    @lru_cache(256)
    def H(self) -> np.ndarray:
        """경기장 바닥(미터) -> 화면(픽셀)"""
        R = self.rotation()
        t = -R @ np.array([self.x, self.y, self.z])
        out = self.K() @ np.column_stack([R[:, 0], R[:, 1], t])
        out.setflags(write=False)  # 같은 카메라면 계산해 둔 것을 함께 쓴다
        return out

    def to_image(self, pts) -> np.ndarray:
        p = np.column_stack([np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.reshape(pts, (-1, 2))))]) @ self.H().T
        out = p[:, :2] / np.where(np.abs(p[:, 2:]) < 1e-9, 1e-9, p[:, 2:])
        out[p[:, 2] < 0.3] = np.nan  # 카메라 뒤쪽
        return out

    def depth(self, xy) -> float:
        """경기장 위 한 곳까지의 거리(미터, 카메라가 보는 방향으로). 멀수록 작게 보인다."""
        return float((np.array([xy[0], xy[1], 1.0]) @ self.H().T)[2])

    def to_pitch(self, pts) -> np.ndarray:
        """화면 점 -> 경기장 미터. 지평선 위쪽은 nan."""
        a = np.asarray(pts, float).reshape(-1, 2)
        p = np.column_stack([a, np.ones(len(a))]) @ np.linalg.inv(self.H()).T
        out = p[:, :2] / np.where(np.abs(p[:, 2:]) < 1e-12, 1e-12, p[:, 2:])
        depth = (np.column_stack([out, np.ones(len(a))]) @ self.H().T)[:, 2]
        out[~(depth > 0.3)] = np.nan
        return out


def _lm(fun, p0, iters=60, huber=6.0):
    """작은 문제용 최소제곱 맞춤 (튀는 값은 영향을 줄임)."""
    p, lam = np.array(p0, float), 1e-2

    def weighted(q):
        r = np.nan_to_num(fun(q), nan=1e4, posinf=1e4, neginf=-1e4)
        a = np.abs(r)
        return np.where(a <= huber, r, np.sign(r) * np.sqrt(np.maximum(2 * huber * a - huber ** 2, 0)))

    r = weighted(p)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for i in range(len(p)):
            h = 1e-6 * max(1.0, abs(p[i]))
            q = p.copy()
            q[i] += h
            J[:, i] = (weighted(q) - r) / h
        A, g = J.T @ J, J.T @ r
        for _ in range(8):
            step = np.linalg.lstsq(A + lam * np.diag(np.diag(A) + 1e-9), -g, rcond=None)[0]
            r2 = weighted(p + step)
            c2 = r2 @ r2
            if c2 < cost:
                break
            lam *= 5
        else:
            break
        done = cost - c2 < 1e-9 * (cost + 1e-9)
        p, r, cost, lam = p + step, r2, c2, max(lam / 5, 1e-9)
        if done:
            break
    return p, cost


def _mark_residuals(cam: Camera, pitch: Pitch, marks: list[dict]) -> list[float]:
    H = cam.H()
    Hi = np.linalg.inv(H)
    lines, circles = pitch.lines(), pitch.circles()
    res = []
    for m in marks:
        x = np.array([*m["image"], 1.0])
        if "pitch" in m:
            q = H @ np.array([*m["pitch"], 1.0])
            res += [q[0] / q[2] - x[0], q[1] / q[2] - x[1]] if q[2] > 0.1 else [1e3, 1e3]
        elif m["on"] in lines:
            x1, y1, x2, y2 = lines[m["on"]]
            ln = Hi.T @ np.cross([x1, y1, 1.0], [x2, y2, 1.0])
            res.append(ln @ x / (np.hypot(ln[0], ln[1]) + 1e-12))
        else:
            cx, cy, r = circles[m["on"]]
            C = np.array([[1, 0, -cx], [0, 1, -cy], [-cx, -cy, cx * cx + cy * cy - r * r]], float)
            C = Hi.T @ C @ Hi
            v = C @ x
            res.append((x @ v) / (2 * np.hypot(v[0], v[1]) + 1e-12))
    return res


def solve_views(views: list[list[dict]], pitch: Pitch, size=(1920, 1080), fit_size=False, start=None, links=()):
    """여러 장면의 기준 표시로 카메라를 구한다. 카메라 자리는 모든 장면이 공유한다.

    marks: {"image": (u, v), "pitch": (x, y)} 또는 {"image": (u, v), "on": "near_touch"/"center_circle"/...}
    links: (i, j, 좌우 이동 픽셀, 위아래 이동 픽셀, log 확대 차이) - 배경 추적으로 알아낸 장면 사이의 관계
    start: 이전에 구한 (카메라 목록, 경기장)에서 이어서 다듬을 때
    결과: (카메라 목록, 경기장, 평균 오차 픽셀)
    """
    w, h = size
    n = len(views)
    L, W = pitch.length, pitch.width

    def unpack(p):
        pt = replace(pitch, width=p[3], length=p[4]) if fit_size else pitch
        k = 5 if fit_size else 3
        return [Camera(p[0], p[1], max(p[2], 0.5), *q[:3], np.exp(np.clip(q[3], 5.5, 10)), w, h) for q in p[k:].reshape(n, 4)], pt

    def fun(p):
        cams, pt = unpack(p)
        res = [r for c, v in zip(cams, views) for r in _mark_residuals(c, pt, v)]
        # 상식 밖의 값으로 달아나지 않게 아주 약하게 잡아준다 (높이 5m, 옆줄 뒤, 기울임 없음)
        res += [(p[2] - 5) * 0.05, (p[1] - W - 6) * 0.03, min(p[2] - 0.5, 0) * 100] + [c.roll * 30 for c in cams]
        for i, j, dp, dt, df in links:
            a, b = cams[i], cams[j]
            res += [0.3 * (b.f * (b.pan - a.pan) - dp), 0.3 * (b.f * (b.tilt - a.tilt) - dt),
                    100 * (np.log(b.f / a.f) - df)]
        if fit_size:
            res += [(p[3] - W) * 0.05, (p[4] - L) * 0.05]
        return np.array(res)

    def target(v):
        lines, circles, pts = pitch.lines(), pitch.circles(), []
        for m in v:
            if "pitch" in m:
                pts.append(m["pitch"])
            elif m["on"] in lines:
                a = lines[m["on"]]
                if abs(a[0] - a[2]) < 60:
                    pts.append(((a[0] + a[2]) / 2, (a[1] + a[3]) / 2))
            else:
                pts.append(circles[m["on"]][:2])
        return np.mean(pts, 0) if pts else np.array([L / 2, W / 2])

    if start:
        cams0, pt0 = start
        c = cams0[0]
        p = [c.x, c.y, c.z] + ([pt0.width, pt0.length] if fit_size else [])
        for c in cams0:
            p += [c.pan, c.tilt, c.roll, np.log(c.f)]
        q, _ = _lm(fun, p, 100)
        cams, pt = unpack(q)
        res = [r for c, v in zip(cams, views) for r in _mark_residuals(c, pt, v)]
        return cams, pt, float(np.sqrt(np.mean(np.square(res))))

    best = None
    starts = [(x, W + d, z) for x in (L * .3, L * .5, L * .7) for d, z in ((4, 3), (10, 7))]
    for cx, cy, cz in starts:
        for f in (0.6 * w, 1.1 * w):
            p = [cx, cy, cz] + ([W, L] if fit_size else [])
            for v in views:
                t = target(v)
                dist = np.hypot(t[0] - cx, t[1] - cy)
                p += [np.arctan2(t[0] - cx, cy - t[1]), np.arctan2(cz, dist), 0.0, np.log(f)]
            q, cost = _lm(fun, p, 25)
            if best is None or cost < best[1]:
                best = (q, cost)
    q, _ = _lm(fun, best[0], 100)
    cams, pt = unpack(q)
    res = [r for c, v in zip(cams, views) for r in _mark_residuals(c, pt, v)]
    return cams, pt, float(np.sqrt(np.mean(np.square(res))))



def position_doubt(cam: Camera, pitch: Pitch, marks: list[dict]) -> float:
    """이 표시들로 정한 위치가 몇 m쯤 흔들릴 수 있는지. 선이 모자라면 점이 딱 맞아도 값이 커진다.

    점을 3픽셀쯤 잘못 찍었다고 보고, 화면에 보이는 경기장 곳곳의 위치가 얼마나 달라지는지 잰다.
    """
    if not (0.5 < cam.z < 25 and -0.05 < cam.tilt < 0.7 and abs(cam.roll) < 0.2):
        return float("inf")
    names = ("x", "y", "z", "pan", "tilt", "roll", "f")
    p0 = np.array([getattr(cam, n) for n in names], float)
    step = np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-3 * cam.f])
    make = lambda p: replace(cam, **dict(zip(names, map(float, p))))
    u, v = np.meshgrid(np.linspace(0.1, 0.9, 7) * cam.w, np.linspace(0.3, 0.95, 9) * cam.h)
    spots = np.column_stack([u.ravel(), v.ravel()])
    at = cam.to_pitch(spots)
    inside = (at[:, 0] > 0) & (at[:, 0] < pitch.length) & (at[:, 1] > 0) & (at[:, 1] < pitch.width)
    if inside.sum() < 4:
        return float("inf")
    spots = spots[inside]
    J, G = [], []
    for i, h in enumerate(step):
        a, b = p0.copy(), p0.copy()
        a[i] += h
        b[i] -= h
        a, b = make(a), make(b)
        J.append((np.array(_mark_residuals(a, pitch, marks)) - _mark_residuals(b, pitch, marks)) / (2 * h))
        G.append((a.to_pitch(spots) - b.to_pitch(spots)) / (2 * h))
    J, G = np.array(J).T, np.moveaxis(np.array(G), 0, -1)  # G: (자리, xy, 변수)
    # 촬영 자리에 대해 미리 아는 것은 아주 느슨하게만 넣는다: 앞뒤좌우 15m, 높이 4m, 기울임 3도
    known = np.diag([1 / 15, 1 / 15, 1 / 4, 0, 0, 1 / 0.05, 0]) ** 2
    cov = np.linalg.pinv(J.T @ J / 9.0 + known + np.diag(1e-9 / step ** 2) * 1e-6, hermitian=True)
    spread = np.sqrt(np.maximum(np.einsum("nai,ij,naj->n", G, cov, G), 0))
    return float(np.median(spread))


DOUBT_LIMIT = 2.5  # 이보다 많이 흔들리면 선이 모자란 것으로 본다(m)


def lines_enough(views: list[list[dict]], pitch: Pitch, size=(1920, 1080)) -> bool:
    """맞춘 장면 가운데 하나라도, 위치가 하나로 정해질 만큼 선이 충분한가."""
    for marks in views:
        (cam,), pt, _ = solve_views([marks], pitch, size)
        if position_doubt(cam, pt, marks) < DOUBT_LIMIT:
            return True
    return False


def follow(cam: Camera, src: np.ndarray, dst: np.ndarray, guess: Camera | None = None) -> tuple[Camera, float]:
    """두 화면의 같은 배경 점(src→dst)으로, 자리는 그대로 두고 회전·확대만 새로 구한다."""
    if len(src) > 90:  # 이만큼이면 충분하고 훨씬 빠르다
        pick = np.linspace(0, len(src) - 1, 90).astype(int)
        src, dst = src[pick], dst[pick]
    rays = np.column_stack([src, np.ones(len(src))]) @ np.linalg.inv(cam.K()).T @ cam.rotation()
    g = guess or cam

    def project(p):
        c = replace(cam, pan=p[0], tilt=p[1], roll=p[2], f=float(np.exp(p[3])))
        q = rays @ c.rotation().T @ c.K().T
        return c, q[:, :2] / q[:, 2:]

    def res(p):
        return (project(p)[1] - dst).ravel()

    p, _ = _lm(res, [g.pan, g.tilt, g.roll, np.log(g.f)], 4, huber=1e6)
    p, _ = _lm(res, p, 5, huber=2.0)
    c, q = project(p)
    return c, float(np.median(np.hypot(*(q - dst).T)))
