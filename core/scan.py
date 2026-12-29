"""영상 전체를 저화질로 한 번 훑어, 카메라가 순간마다 어느 쪽을 보고 있었는지 구한다.

배경(벽, 울타리, 선)의 무늬를 '무늬 창고'와 비교한다. 이미 본 방향이면 창고와 바로 맞춰서 오차가 쌓이지 않는다.
결과의 방향은 첫 화면을 기준으로 한 값이고, 경기장 위치로 바꾸는 일은 lines.py가 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np

from .motion import _ransac
from .pitch import Camera, follow

HZ = 3
MIN_SAME = 22
LOOK_W = 448  # 이 너비로 줄여서 본다. 더 크면 느리기만 하고 압축 얼룩까지 무늬로 센다


@dataclass
class View:
    cam: Camera
    pts: np.ndarray
    desc: np.ndarray
    t: float = 0.0  # 영상에서 몇 초 화면인지


@dataclass
class Scan:
    size: tuple[int, int]
    seconds: float
    t: list[float] = field(default_factory=list)
    cams: list[Camera | None] = field(default_factory=list)  # None: 어디를 보는지 알 수 없는 순간
    bank: list[View] = field(default_factory=list)
    error: float = 0.0


class Eye:
    """화면에서 무늬를 찾고 서로 맞춘다. 점 위치는 원래 화면 크기로 돌려준다."""

    def __init__(self, count=700):
        self.sift = cv2.SIFT_create(count, contrastThreshold=0.015)
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.match = cv2.BFMatcher()

    def look(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = LOOK_W / gray.shape[1]
        if k < 0.99:
            gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        kp, desc = self.sift.detectAndCompute(self.clahe.apply(gray), None)
        if desc is None or len(kp) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.array([p.pt for p in kp], np.float32) / min(k, 1.0), desc

    def same(self, a, b, thr=2.0) -> tuple[np.ndarray, np.ndarray]:
        if len(a[0]) < 12 or len(b[0]) < 12:
            return a[0][:0], b[0][:0]
        pairs = [p[0] for p in self.match.knnMatch(a[1], b[1], 2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        return _ransac(a[0][[p.queryIdx for p in pairs]], b[0][[p.trainIdx for p in pairs]], thr)


def looks(path, hz=HZ, start=0.0, end=None):
    """(초, 무늬)를 순서대로. 무늬 찾기가 가장 느려서 네 갈래로 나눠 한다."""
    own = threading.local()

    def work(gray):
        if not hasattr(own, "eye"):
            own.eye = Eye()
        return own.eye.look(gray)

    with ThreadPoolExecutor(4) as pool:
        wait = deque()
        for t, f in frames(path, hz, start, end):
            wait.append((t, pool.submit(work, f.to_ndarray(format="gray"))))
            if len(wait) > 12:
                t, job = wait.popleft()
                yield t, job.result()
        for t, job in wait:
            yield t, job.result()


def frames(path, hz=HZ, start=0.0, end=None):
    """(초, 흑백 화면)을 초당 hz장씩."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        t0, tb = s.start_time or 0, float(s.time_base)
        if start:
            c.seek(t0 + int(start / tb), stream=s, backward=True)
        due = start
        for f in c.decode(s):
            t = (f.pts - t0) * tb
            if end is not None and t > end:
                return
            if t + 1e-6 >= due:
                due = max(due + 1 / hz, t)
                yield t, f


def overlaps(eye: Eye, bank: list[View], w: int) -> list[tuple]:
    """창고 무늬끼리 겹치는 짝: (번호, 번호, 같은 점들)"""
    out = []
    for j, b in enumerate(bank):
        for i, a in enumerate(bank[:j]):
            if abs(a.cam.pan - b.cam.pan) < w / min(a.cam.f, b.cam.f):
                p, q = eye.same((a.pts, a.desc), (b.pts, b.desc), 3.0)
                if len(p) >= 30:
                    pick = np.linspace(0, len(p) - 1, min(len(p), 40)).astype(int)
                    out.append((i, j, p[pick], q[pick]))
    return out


def tidy(bank: list[View], pairs: list[tuple], scales=np.geomspace(0.45, 2.2, 15)) -> float:
    """창고의 모든 방향을 한꺼번에 다듬는다. 확대 정도(f)는 겹치는 화면이 가장 잘 맞는 값으로 정한다.

    첫 화면의 방향은 그대로 둔다. 결과: 같은 점들의 남은 차이(픽셀, 가운데값)
    """
    if not pairs:
        return float("inf")
    w, h = bank[0].cam.w, bank[0].cam.h
    n = len(bank)
    p0 = np.array([[b.cam.pan, b.cam.tilt, b.cam.roll, np.log(b.cam.f)] for b in bank])
    I = np.concatenate([np.full(len(a), i) for i, _, a, _ in pairs])
    J = np.concatenate([np.full(len(a), j) for _, j, a, _ in pairs])
    A = np.concatenate([a for *_, a, _ in pairs]).astype(float) - (w / 2, h / 2)
    B = np.concatenate([b for *_, b in pairs]).astype(float) - (w / 2, h / 2)

    def rot(p):
        cp, sp, ct, st, cr, sr = (g(p[:, k]) for k in range(3) for g in (np.cos, np.sin))
        z = np.zeros(len(p))
        fwd = np.stack([sp * ct, -cp * ct, -st], -1)
        right = np.stack([cp, sp, z], -1)
        down = np.cross(right, fwd)
        return np.stack([cr[:, None] * right + sr[:, None] * down, -sr[:, None] * right + cr[:, None] * down, fwd], 1)

    def res(p, pick=slice(None)):
        R, f = rot(p), np.exp(p[:, 3])
        i, j, a, b = I[pick], J[pick], A[pick], B[pick]
        ray = np.einsum("nij,ni->nj", R[i], np.column_stack([a / f[i, None], np.ones(len(a))]))
        q = np.einsum("nij,nj->ni", R[j], ray)
        return q[:, :2] / np.maximum(q[:, 2:], 0.05) * f[j, None] - b

    def polish(p, rounds):
        lam = 1e-3
        use = [np.where((I == k) | (J == k))[0] for k in range(n)]
        cost = lambda r: np.minimum(np.hypot(*r.T), 6).sum()
        r = res(p)
        for _ in range(rounds):
            wt = 1 / np.maximum(np.hypot(*r.T), 0.7)  # 튀는 점의 영향을 줄인다
            H, g = np.zeros((4 * n, 4 * n)), np.zeros(4 * n)
            cols = {}
            for k in range(n):
                for m in range(4):
                    if len(use[k]):
                        q = p.copy()
                        q[k, m] += 1e-6
                        cols[4 * k + m] = np.zeros((len(r), 2))
                        cols[4 * k + m][use[k]] = (res(q, use[k]) - r[use[k]]) / 1e-6
            ids = sorted(cols)
            M = np.stack([cols[c].ravel() for c in ids], 1)
            W = np.repeat(wt, 2)
            H = M.T @ (M * W[:, None])
            g = M.T @ (r.ravel() * W)
            fix = np.array([1e9 if c < 3 else 1e-3 + (1e2 if c % 4 == 2 else 0) for c in ids])  # 첫 화면의 방향 고정
            g += np.array([1e2 * p[c // 4, 2] if c % 4 == 2 and c > 3 else 0 for c in ids])
            for _ in range(6):
                step = np.linalg.solve(H + np.diag(np.diag(H) * lam + fix), -g)
                q = p.copy()
                for c, d in zip(ids, step):
                    q[c // 4, c % 4] += d
                r2 = res(q)
                if cost(r2) < cost(r):
                    gain = cost(r) - cost(r2)
                    p, r, lam = q, r2, max(lam / 5, 1e-7)
                    break
                lam *= 6
            else:
                break
            if gain < 1e-4 * cost(r):
                break
        return p, r

    tried = []
    for k in scales:
        q = p0.copy()
        q[:, 3] += np.log(k)
        q[:, :2] = q[0, :2] + (q[:, :2] - q[0, :2]) / k  # 확대를 줄이면 같은 이동이 더 큰 각도가 된다
        q, r = polish(q, 4)
        tried.append((float(np.minimum(np.hypot(*r.T), 6).sum()), q))
    p, r = polish(min(tried, key=lambda x: x[0])[1], 25)
    for b, q in zip(bank, p):
        b.cam = Camera(b.cam.x, b.cam.y, b.cam.z, float(q[0]), float(q[1]), float(q[2]), float(np.exp(q[3])), w, h)
    return float(np.median(np.hypot(*r.T)))


def _locate(eye: Eye, bank: list[View], prev: View | None, prev_ref: int, v) -> tuple[Camera | None, int]:
    """가까운 방향의 창고 무늬 → 바로 앞 화면 → 창고 전체 순서로 맞춰 본다. 결과: (방향, 기댄 창고 번호)"""
    if not bank:
        return None, 0
    order = list(range(len(bank)))
    if prev:
        order.sort(key=lambda i: abs(bank[i].cam.pan - prev.cam.pan) + 0.1 * abs(np.log(bank[i].cam.f / prev.cam.f)))
    tries = [(bank[i], i) for i in order[:2]] + ([(prev, prev_ref)] if prev else []) + [(bank[i], i) for i in order[2:]]
    for ref, i in tries:
        a, b = eye.same((ref.pts, ref.desc), v)
        if len(a) < MIN_SAME:
            continue
        cam, err = follow(ref.cam, a, b)
        if err < 2.0 and 0.4 < cam.f / ref.cam.f < 2.5 and abs(cam.roll) < 0.3:
            return cam, i
    return None, 0


def _follow_all(eye, stream, f0, w, h, tell, cancelled):
    """화면을 차례로 보며 방향을 구한다. 결과: 시각, 방향, 기댄 창고 번호, 창고"""
    times, cams, refs, bank = [], [], [], []
    prev, prev_ref = None, 0
    for t, v in stream:
        if cancelled():
            break
        cam, ref = _locate(eye, bank, prev, prev_ref, v)
        if cam is None and not bank:
            cam = Camera(0, 0, 1, 0, 0.1, 0, f0, w, h)
        if cam is not None:
            if len(v[0]) >= 80 and all(abs(b.cam.pan - cam.pan) > 0.22 * w / cam.f or abs(np.log(b.cam.f / cam.f)) > 0.35
                                       for b in bank):
                bank.append(View(cam, *v, t))
                ref = len(bank) - 1
            prev, prev_ref = View(cam, *v, t), ref
        times.append(t)
        cams.append(cam)
        refs.append(ref)
        tell(t)
    return times, cams, refs, bank


def scan(path, on_progress=lambda p: None, cancelled=lambda: False) -> Scan:
    eye = Eye()
    with av.open(str(path)) as c:
        ctx = c.streams.video[0].codec_context
        w, h, seconds = ctx.width, ctx.height, (c.duration or 0) / 1e6
    # 확대 정도를 먼저 알아낸다: 앞부분만 대충 훑고, 겹치는 화면이 가장 잘 맞는 값을 고른다
    f0, probe = 1.2 * w, min(seconds, 180)
    bank = _follow_all(eye, looks(path, 2, 0, probe), f0, w, h, lambda t: on_progress(0.1 * t / max(probe, 1)), cancelled)[3]
    if len(bank) > 2 and not cancelled():
        tidy(bank[:14], overlaps(eye, bank[:14], w))
        f0 = bank[0].cam.f
    t, cams, refs, bank = _follow_all(eye, looks(path), f0, w, h,
                                      lambda t: on_progress(0.1 + 0.85 * min(1, t / max(seconds, 1))), cancelled)
    out = Scan((w, h), seconds, t, cams, bank)
    if len(bank) > 2 and not cancelled():
        old = [b.cam for b in bank]
        out.error = tidy(bank, overlaps(eye, bank, w), [1.0])
        for i, (c, k) in enumerate(zip(cams, refs)):  # 창고가 다듬어진 만큼 각 순간도 옮긴다
            if c is not None:
                a, b = old[k], bank[k].cam
                cams[i] = replace(c, pan=c.pan + b.pan - a.pan, tilt=c.tilt + b.tilt - a.tilt,
                                  roll=c.roll + b.roll - a.roll, f=c.f * b.f / a.f)
    on_progress(1.0)
    return out
