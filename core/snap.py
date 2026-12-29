"""대략 맞은 카메라를 화면 속 흰 선에 딱 붙인다.

카메라 자리와 경기장 크기는 이미 안다고 보고, 방향·기울임·확대만 고친다. 선이 모자라거나 결과가 미심쩍으면 고치지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .pitch import Camera, Pitch


@dataclass
class Snap:
    cam: Camera
    error: float  # 달라붙은 점들의 남은 차이(픽셀)
    names: tuple[str, ...]  # 실제로 달라붙은 선
    share: float  # 화면에 보여야 할 선 가운데 실제로 찾은 비율
    marks: list  # 달라붙은 자리들. 사용자가 찍은 점과 같은 모양


def whiteness(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """둘레보다 밝은 것만 남긴 그림 둘: (가는 선용, 굵은 선용). 카메라 바로 앞의 선은 40픽셀까지 굵어진다."""
    k = frame.shape[1] / 1920
    n = lambda px: max(3, int(px * k)) | 1
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[..., 2], (3, 3), 0)
    thin = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((n(19), n(19)), np.uint8)).astype(np.float32)
    half = cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    wide = cv2.morphologyEx(half, cv2.MORPH_TOPHAT, np.ones((n(35), n(35)), np.uint8)).astype(np.float32)
    wide = cv2.resize(wide, (v.shape[1], v.shape[0]))
    # 잔디 위인지: 둘레가 대체로 초록이어야 한다 (벽, 펜스, 골대를 빼려고)
    small = cv2.resize(hsv, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    green = ((small[..., 0] > 22) & (small[..., 0] < 95) & (small[..., 1] > 35)).astype(np.float32)
    green = cv2.boxFilter(green, -1, (n(60) // 4 | 1, n(28) // 4 | 1))
    green = cv2.resize(green, (frame.shape[1], frame.shape[0])) > 0.45
    return thin * green, wide * green


def _points(pitch: Pitch):
    """선마다 40cm 간격의 점과, 선을 따라가는 방향"""
    names, at, along = [], [], []
    for name, (x1, y1, x2, y2) in pitch.lines().items():
        d = np.array([x2 - x1, y2 - y1], float)
        t = np.linspace(0, 1, max(8, int(np.hypot(*d) / 0.4)))[:, None]
        at.append(np.array([x1, y1]) + t * d)
        along.append(np.tile(d / np.hypot(*d), (len(t), 1)))
        names += [name] * len(t)
    for name, (cx, cy, r) in pitch.circles().items():
        a = np.linspace(0, 2 * np.pi, 140, endpoint=False)
        if name != "center_circle":  # 박스 바깥으로 나온 부분만
            a = a[(np.cos(a) if name == "left_arc" else -np.cos(a)) * r > 5.6]
        at.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
        along.append(np.column_stack([-np.sin(a), np.cos(a)]))
        names += [name] * len(a)
    return np.array(names), np.concatenate(at), np.concatenate(along)


def snap(frame: np.ndarray, cam: Camera, pitch: Pitch, reach=(40, 22, 10, 6, 5), white=None) -> Snap | None:
    """못 붙이면 None. reach는 선을 찾아볼 거리(1920 너비 기준 픽셀)로, 점점 좁힌다."""
    white = whiteness(frame) if white is None else white
    k = cam.w / 1920
    names, at, along = _points(pitch)
    first = np.array([cam.pan, cam.tilt, cam.roll, np.log(cam.f)])
    make = lambda p: replace(cam, pan=float(p[0]), tilt=float(p[1]), roll=float(p[2]), f=float(np.exp(p[3])))
    loose = np.array([np.radians(3), np.radians(1.0), np.radians(1.2), 0.12])  # 처음 값에서 이만큼 벗어나는 건 흔하다고 본다
    p = first.copy()
    for r in reach:
        r = r * k
        for _ in range(3):
            c = make(p)
            uv, ahead = c.to_image(at), c.to_image(at + 0.2 * along)
            beside = c.to_image(at + 0.12 * np.column_stack([-along[:, 1], along[:, 0]]))  # 선 하나의 굵기만큼 옆
            ok = np.isfinite(uv).all(1) & np.isfinite(ahead).all(1) & np.isfinite(beside).all(1)
            ok &= (uv[:, 0] > 4) & (uv[:, 0] < cam.w - 5) & (uv[:, 1] > 4) & (uv[:, 1] < cam.h - 5)
            if ok.sum() < 12:
                return None
            i = np.where(ok)[0]
            d = ahead[i] - uv[i]
            d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
            nrm = np.column_stack([-d[:, 1], d[:, 0]])
            s = np.linspace(-r, r, max(9, int(2 * r / k) | 1))
            thick = np.abs(((beside[i] - uv[i]) * nrm).sum(1))
            grow = np.maximum(1, 1.6 * thick / r)  # 굵은 선은 선 바깥까지 보아야 한가운데를 안다
            q = uv[i][:, None] + (grow[:, None] * s)[..., None] * nrm[:, None]
            mx, my = q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)
            g = np.where((thick > 11 * k)[:, None], *(cv2.remap(white[m], mx, my, cv2.INTER_LINEAR) for m in (1, 0))).astype(np.float32)
            # 선을 따라 이웃한 점끼리, 그리고 선 굵기만큼 평균 내어 반짝이는 잔디나 양말에 속지 않는다
            for n in np.unique(names[i]):
                m = names[i] == n
                span = max(1, int(np.median(thick[m] / grow[m]) / (s[1] - s[0]))) | 1
                g[m] = cv2.blur(g[m], (min(span, len(s) // 2 | 1), 7 if m.sum() > 6 else 1))
            best = g.argmax(1)
            top = g[np.arange(len(g)), best]
            clear = (top > 7) & (top > 2.2 * np.median(g, 1) + 3) & (best > 0) & (best < len(s) - 1)
            if clear.sum() < 12:
                return None
            j, off = i[clear], (s[best] * grow)[clear]
            # 화면에서 길게 보이는 선이 결과를 혼자 정하지 않게, 선마다 힘을 고르게 한다
            _, back, count = np.unique(names[j], return_inverse=True, return_counts=True)
            w = 1 / np.sqrt(np.maximum(count[back], 15))
            n2 = nrm[clear]
            J = np.column_stack([((make(p + h).to_image(at[j]) - make(p - h).to_image(at[j])) * n2).sum(1) / 2e-6
                                 for h in np.eye(4) * 1e-6])
            good = np.isfinite(J).all(1)
            q = p.copy()
            for _ in range(8):  # 튀는 점의 힘을 줄이며 푼다
                left = off - J @ (q - p)
                soft = w / (1 + (left / (0.35 * r + k)) ** 2) * good
                M = np.nan_to_num(J) * soft[:, None]
                hold = np.diag((3.0 * k / loose) ** 2) * 0.02
                q = p + np.linalg.solve(M.T @ M + hold, M.T @ (off * soft) - hold @ (p - first))
            p = q
    c = make(p)
    left = np.abs(off)
    near = left < np.maximum(4 * k, 0.4 * thick[clear])
    seen = {n: int((names[i] == n).sum()) for n in np.unique(names[i])}
    got = {n: int((names[j][near] == n).sum()) for n in seen}
    held = tuple(str(n) for n in seen if got[n] >= 8 and got[n] > 0.35 * seen[n])
    move = np.abs(p - first) / loose
    if not _fixed(held) or move.max() > 3 or near.sum() < 25:
        return None
    spot = uv[j] + off[:, None] * nrm[clear]
    marks = []
    for n in held:
        m = np.where((names[j] == n) & near)[0]
        for q in m[np.linspace(0, len(m) - 1, min(len(m), 6)).round().astype(int)]:
            marks.append({"image": [round(float(v), 1) for v in spot[q]], "on": n, "auto": True})  # 사용자가 이 선을 다시 찍으면 지워진다
    return Snap(c, float(np.median(left[near])), held, sum(got.values()) / sum(seen.values()), marks)


def _fixed(held) -> bool:
    """방향이 다른 선이 충분히 붙었는지. 나란한 선만으로는 좌우 위치가 정해지지 않는다."""
    across = [n for n in held if n == "halfway" or n.endswith("goal") or n.endswith("front")]  # 골라인과 나란한 선
    along = [n for n in held if n.endswith("touch") or n.endswith("_far") or n.endswith("_near")]
    return bool(across and along) or any(n in ("center_circle", "left_arc", "right_arc") for n in held) and len(held) >= 2
