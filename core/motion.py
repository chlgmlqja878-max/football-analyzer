"""배경(벽, 울타리, 선)을 따라가며 카메라가 얼마나 돌았는지 구한다.

1단계(MotionReader): 영상을 한 번 훑으며 장면 사이의 배경 움직임을 모은다.
2단계(solve_cameras): 사용자가 선을 맞춘 장면에서 출발해 앞뒤 모든 장면의 카메라를 구한다.
   기준을 고쳐도 1단계는 다시 하지 않아도 된다.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .pitch import Camera, Pitch, follow, solve_views

SCALE = 0.5
VIEW_EVERY = 5


def _ransac(src: np.ndarray, dst: np.ndarray, thr=3.0):
    if len(src) < 12:
        return src[:0], dst[:0]
    _, ok = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, thr, maxIters=1500, confidence=0.999)
    ok = np.zeros(len(src), bool) if ok is None else ok.ravel().astype(bool)
    return src[ok], dst[ok]


class MotionReader:
    def __init__(self):
        self.flows: list[tuple[np.ndarray, np.ndarray]] = []  # flows[i]: i-1 → i 장면의 같은 점들
        self.views: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # 특징점 위치와 모양
        self._prev = None
        self._shift = np.zeros(2, np.float32)
        self._clahe = cv2.createCLAHE(3.0, (8, 8))
        self._sift = cv2.SIFT_create(900, contrastThreshold=0.02)

    def add(self, frame: np.ndarray) -> None:
        i = len(self.flows)
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        empty = np.zeros((0, 2), np.float32)
        pair = (empty, empty)
        if self._prev is not None:
            p = cv2.goodFeaturesToTrack(self._prev, 350, 0.01, 12)
            if p is not None:
                win = dict(winSize=(25, 25), maxLevel=4)
                q, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, p, p + self._shift, **win,
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev, q, q - self._shift, **win,
                                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(back - p).reshape(-1, 2).max(1) < 1.0)
                pair = _ransac(p.reshape(-1, 2)[ok], q.reshape(-1, 2)[ok], 1.5)
                self._shift = np.median(pair[1] - pair[0], 0).astype(np.float32) if len(pair[0]) else self._shift * 0
        self.flows.append((pair[0] / SCALE, pair[1] / SCALE))
        if i % VIEW_EVERY == 0:
            kp, desc = self._sift.detectAndCompute(gray, None)
            if desc is not None:
                self.views[i] = (np.array([k.pt for k in kp], np.float32) / SCALE, desc.astype(np.uint8))
        self._prev = gray

    # 저장과 불러오기 ----------------------------------------------------
    def to_arrays(self) -> dict:
        n = [len(a) for a, _ in self.flows]
        ids = sorted(self.views)
        cat = lambda xs, d, t: np.concatenate(xs).astype(t) if xs else np.zeros((0, d), t)
        return {"flow_n": np.array(n), "flow_a": cat([a for a, _ in self.flows], 2, np.float32),
                "flow_b": cat([b for _, b in self.flows], 2, np.float32), "view_id": np.array(ids, int),
                "view_n": np.array([len(self.views[i][0]) for i in ids], int),
                "view_p": cat([self.views[i][0] for i in ids], 2, np.float32),
                "view_d": cat([self.views[i][1] for i in ids], 128, np.uint8)}

    @classmethod
    def from_arrays(cls, z) -> "MotionReader":
        m = cls()
        cut = np.cumsum(z["flow_n"])[:-1]
        m.flows = list(zip(np.split(z["flow_a"], cut), np.split(z["flow_b"], cut)))
        cut = np.cumsum(z["view_n"])[:-1]
        m.views = {int(i): v for i, *v in zip(z["view_id"], np.split(z["view_p"], cut), np.split(z["view_d"], cut))}
        return m


def _match_near(a, b, expect, radius):
    """a의 특징점을 b의 예상 위치 근처에서만 찾는다(벽 무늬가 반복돼 옆 칸과 헷갈리는 것 방지)."""
    (pa, da), (pb, db) = a, b
    near = np.hypot(expect[:, 0:1] - pb[None, :, 0], expect[:, 1:2] - pb[None, :, 1]) < radius
    fa, fb = da.astype(np.float32), db.astype(np.float32)
    d2 = (fa ** 2).sum(1)[:, None] + (fb ** 2).sum(1)[None] - 2 * fa @ fb.T
    d2 = np.where(near, d2, np.inf)
    j = d2.argmin(1)
    keep = d2[np.arange(len(j)), j] < 230.0 ** 2
    return _ransac(pa[keep], pb[j[keep]])


def _project(a: Camera, b: Camera, pts: np.ndarray) -> np.ndarray:
    M = b.K() @ b.rotation() @ a.rotation().T @ np.linalg.inv(a.K())
    q = np.column_stack([pts, np.ones(len(pts))]) @ M.T
    return q[:, :2] / q[:, 2:]


def _walk(motion: MotionReader, start: int, cam: Camera, order, tick=lambda: None) -> dict[int, tuple[Camera, float]]:
    """start 장면에서 한 방향으로 걸어가며 카메라를 구한다. 값: (카메라, 못 믿는 정도)"""
    out, bank = {}, []
    nearest = min(motion.views, key=lambda k: abs(k - start), default=None)
    if nearest is not None and nearest == start:
        bank.append((cam, motion.views[start]))
    prev, doubt = start, 0.0
    for i in order:
        tick()
        a, b = motion.flows[i] if i > prev else motion.flows[prev][::-1]
        if len(a) >= 15:
            new, err = follow(cam, a, b)
            if err < 4 and 0.8 < new.f / cam.f < 1.25:
                cam, doubt = new, doubt + 0.002
            else:
                doubt += 0.1
        else:
            doubt += 0.1
        if i in motion.views:
            view = motion.views[i]
            fov = cam.w / cam.f
            close = sorted(bank, key=lambda k: abs(k[0].pan - cam.pan))[:2]
            for ref, rv in close:
                if abs(ref.pan - cam.pan) > 0.6 * fov:
                    continue
                s, d = _match_near(rv, view, _project(ref, cam, rv[0]), 25 + 60 * min(doubt, 1.5))
                if len(s) >= 40:
                    new, err = follow(ref, s, d, cam)
                    if err < 4 and 0.7 < new.f / cam.f < 1.4:
                        cam, doubt = new, min(doubt, 0.02)
                        break
            if doubt < 0.1 and all(abs(k[0].pan - cam.pan) > 0.25 * fov for k in bank):
                bank.append((cam, view))
        out[i] = (cam, doubt)
        prev = i
    return out


def solve_cameras(motion: MotionReader, anchors: dict[int, Camera],
                  tick=lambda: None) -> tuple[list[Camera], np.ndarray]:
    """anchors: 사용자가 선을 맞춘 장면들. 두 기준 사이는 양쪽 결과를 거리에 따라 섞는다."""
    n = len(motion.flows)
    keys = sorted(anchors)
    cams: list = [None] * n
    doubt = np.zeros(n)
    for k in keys:
        cams[k] = anchors[k]
    fwd = {k: _walk(motion, k, anchors[k], range(k + 1, e), tick) for k, e in zip(keys, keys[1:] + [n])}
    bwd = {k: _walk(motion, k, anchors[k], range(k - 1, s, -1), tick) for k, s in zip(keys, [-1] + keys[:-1])}
    for i in range(n):
        if cams[i] is not None:
            continue
        left = max((k for k in keys if k < i), default=None)
        right = min((k for k in keys if k > i), default=None)
        a = fwd[left][i] if left is not None else None
        b = bwd[right][i] if right is not None else None
        if a is None or b is None:
            cams[i], doubt[i] = a or b
            continue
        wa = (right - i) / (right - left) / (0.05 + a[1])
        wb = (i - left) / (right - left) / (0.05 + b[1])
        t = wb / (wa + wb)
        mix = lambda name: getattr(a[0], name) * (1 - t) + getattr(b[0], name) * t
        cams[i] = replace(a[0], **{m: mix(m) for m in ("x", "y", "z", "pan", "tilt", "roll", "f")})
        doubt[i] = min(a[1], b[1])
    return cams, doubt


def calibrate(motion: MotionReader, marks: dict[int, list[dict]], pitch: Pitch, size=(1920, 1080),
              fit_size=False, rounds=3, tick=lambda: None):
    """사용자의 기준 표시와 배경 추적을 함께 써서 모든 장면의 카메라를 구한다.

    결과: (장면별 카메라, 장면별 못 믿는 정도, 경기장, 기준 표시 오차 픽셀)
    tick은 장면마다 불리며, 여기서 예외를 내면 계산을 멈춘다.
    """
    keys = sorted(marks)
    views = [marks[k] for k in keys]
    fit_size = fit_size and len(keys) > 1
    cams, pt, err = solve_views(views, pitch, size, fit_size)
    links = []
    for _ in range(rounds if len(keys) > 1 else 0):
        before, links = links, []
        for i, (a, b) in enumerate(zip(keys, keys[1:])):
            end, doubt = _walk(motion, a, cams[i], range(a + 1, b + 1), tick)[b]
            if doubt < 1:
                links.append((i, i + 1, end.f * (end.pan - cams[i].pan), end.f * (end.tilt - cams[i].tilt),
                              np.log(end.f / cams[i].f)))
        cams, pt, err = solve_views(views, pitch, size, fit_size, (cams, pt), links)
        if len(before) == len(links) and all(abs(x[2] - y[2]) < 5 for x, y in zip(before, links)):
            break
    all_cams, doubt = solve_cameras(motion, dict(zip(keys, cams)), tick)
    return all_cams, doubt, pt, err
