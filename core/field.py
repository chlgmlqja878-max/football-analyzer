"""영상 하나의 경기장 기억.

영상마다 왼쪽 골대·가운데·오른쪽 골대 세 곳의 선을 한 번만 맞추면, 저화질로 훑어 둔 카메라 방향(scan)과 합쳐
같은 영상의 어느 장면이든 카메라를 구한다. 마지막에는 선명한 화면의 흰 선에 붙여(snap) 남은 밀림을 없앤다.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import lines as line_finder
from .highlights import Pick, path as pan_path
from .motion import MotionReader, solve_cameras
from .pitch import Camera, Pitch, _mark_residuals, solve_views
from .scan import Scan, frames
from .snap import snap, whiteness

SIZE = (1920, 1080)  # 세 곳의 점은 이 크기를 기준으로 적는다
PLACES = {"left": "왼쪽 골대", "center": "가운데", "right": "오른쪽 골대"}


@dataclass
class Spot:
    place: str
    t: float
    marks: list = field(default_factory=list)
    cam: Camera | None = None
    ok: bool = False  # 사용자가 맞다고 확인했는지


@dataclass
class Field:
    folder: Path
    source: str
    title: str = ""
    seconds: float = 0.0
    size: tuple = (640, 360)
    t: list = field(default_factory=list)
    rel: list = field(default_factory=list)  # 순간마다의 [좌우, 위아래, 기울임, 확대] 또는 None
    spots: list = field(default_factory=list)
    picks: list = field(default_factory=list)
    length: float = 105.0
    width: float = 68.0
    ready: bool = False
    attack: str = ""  # 우리 팀이 공격하는 쪽: left/right
    played: bool = False  # 패스로 풀어 간 전개까지 찾아봤는지
    switch: float = 0.0  # 공격 방향이 바뀐 시각(초). 0이면 안 바뀜

    pitch = property(lambda s: Pitch(s.length, s.width))

    def image(self, name) -> Path:
        return self.folder / f"{name}.jpg"

    # 저장 ---------------------------------------------------------------
    def save(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("folder", "spots", "picks")}
        d["spots"] = [{**asdict(s), "cam": None if s.cam is None else list(asdict(s.cam).values())} for s in self.spots]
        d["picks"] = [asdict(p) for p in self.picks]
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / "field.tmp"
        tmp.write_text(json.dumps(d, ensure_ascii=False, default=float), encoding="utf-8")
        tmp.replace(self.folder / "field.json")

    @classmethod
    def load(cls, folder: Path) -> "Field | None":
        try:
            d = json.loads((Path(folder) / "field.json").read_text(encoding="utf-8"))
            d["spots"] = [Spot(**{**s, "cam": s["cam"] and Camera(*s["cam"])}) for s in d["spots"]]
            d["picks"] = [Pick(**p) for p in d["picks"]]
            return cls(folder=Path(folder), **{**d, "size": tuple(d["size"])})
        except (OSError, ValueError, KeyError, TypeError):
            return None  # 없거나 예전 형식이면 다시 찾으면 된다

    def put_scan(self, s: Scan):
        self.size, self.seconds, self.t = s.size, s.seconds, [round(float(t), 3) for t in s.t]
        self.rel = [None if c is None else [round(float(v), 6) for v in (c.pan, c.tilt, c.roll, c.f)] for c in s.cams]

    # 이어 쓰기 ------------------------------------------------------------
    def look(self, t: float) -> Camera | None:
        """훑어 둔 방향 가운데 이 시각에 가장 가까운 것(양옆을 이어 채운다). 1초 넘게 비어 있으면 None"""
        at = np.array(self.t)
        k = int(np.searchsorted(at, t))
        a = next((i for i in range(min(k, len(at) - 1), -1, -1) if self.rel[i] and at[i] <= t + 1e-6), None)
        b = next((i for i in range(k, len(at)) if self.rel[i] and at[i] >= t - 1e-6), None)
        near = [i for i in (a, b) if i is not None and abs(at[i] - t) < 1.0]
        if not near:
            return None
        if len(near) == 1 or near[0] == near[1]:
            v = self.rel[near[0]]
        else:
            u = (t - at[near[0]]) / (at[near[1]] - at[near[0]])
            v = np.array(self.rel[near[0]]) * (1 - u) + np.array(self.rel[near[1]]) * u
        return Camera(0, 0, 1, *map(float, v), *self.size)

    def _bridges(self):
        """세 곳에서 알아낸, 훑은 방향 → 경기장 방향의 관계. 옆으로 돌수록 조금씩 다르다."""
        out = []
        for s in self.spots:
            a = self.look(s.t)
            if s.ok and s.cam and a:
                out.append((a.pan, s.cam.rotation().T @ a.rotation(), np.log(s.cam.f / s.cam.w / (a.f / a.w))))
        out.sort(key=lambda q: q[0])
        if not out:
            return None
        base = out[len(out) // 2][1]
        return base, [q[0] for q in out], np.array([[*cv2.Rodrigues(q[1] @ base.T)[0].ravel(), q[2]] for q in out])

    def camera(self, t: float, size=SIZE) -> Camera | None:
        """이 시각의 카메라(대략). 세 곳을 확인하기 전이면 None"""
        a, link = self.look(t), self._bridges()
        if a is None or link is None:
            return None
        base, x, v = link
        d = np.array([np.interp(a.pan, x, v[:, j]) for j in range(4)])
        world = cv2.Rodrigues(d[:3])[0] @ base
        c = next(s.cam for s in self.spots if s.ok and s.cam)
        return line_finder.as_camera(a.rotation() @ world.T, (c.x, c.y, c.z), a.f / a.w * size[0] * np.exp(d[3]), *size)

    def solve(self) -> float:
        """확인한 세 곳의 점으로 카메라 자리와 경기장 크기까지 함께 푼다. 결과: 평균 오차(픽셀)"""
        use = [s for s in self.spots if s.ok and len(s.marks) >= 6]
        if not use:
            return 0.0
        views, many = [s.marks for s in use], len(use) > 1
        err = 99.0
        if all(s.cam for s in use):  # 이미 거의 맞으면 거기서 이어 푸는 편이 훨씬 빠르다
            cams, pt, err = solve_views(views, self.pitch, SIZE, fit_size=many, start=([s.cam for s in use], self.pitch))
        if err > 8:
            cams, pt, err = solve_views(views, self.pitch, SIZE, fit_size=many)
        for s, c in zip(use, cams):
            s.cam = replace(c, x=float(c.x), y=float(c.y), z=float(c.z), pan=float(c.pan), tilt=float(c.tilt),
                            roll=float(c.roll), f=float(c.f))
        self.length, self.width = float(pt.length), float(pt.width)
        return err


def miss(cam: Camera, pitch: Pitch, marks: list) -> float:
    """찍은 점이 그려진 선에서 얼마나 떨어져 있는지(1920 너비 기준 픽셀). 몇 점만 틀려도 드러나게 나쁜 쪽을 본다."""
    return float(np.percentile(np.abs(_mark_residuals(cam, pitch, marks)), 80)) * 1920 / cam.w


def key(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]


# 세 곳 고르기 ----------------------------------------------------------------
def sample_lines(video, s: Scan, tell=lambda p: None, cancelled=lambda: False) -> list:
    """방향별로 천천히 움직인 순간을 골고루 골라 흰 선을 찾는다: [(방향, 선 조각, 거리 그림)]"""
    pan = np.array([np.nan if c is None else c.pan for c in s.cams])
    f = np.array([np.nan if c is None else c.f for c in s.cams])
    ok, speed = np.isfinite(pan), np.abs(np.gradient(pan)) * f
    if ok.sum() < 30:
        return []
    edge = np.linspace(*np.percentile(pan[ok], [0.5, 99.5]), 13)
    at = set()
    for lo, hi in zip(edge, edge[1:]):
        j = np.where(ok & (pan >= lo) & (pan <= hi))[0]
        j = np.sort(j[np.nan_to_num(speed[j], nan=1e9).argsort()][:max(8, len(j) // 4)])
        at |= set(j[np.linspace(0, len(j) - 1, 3).astype(int)].tolist()) if len(j) else set()
    out = []
    for n, i in enumerate(sorted(at)):
        if cancelled():
            return []
        img = still(video, s.t[i])
        if img is not None:
            out.append((s.cams[i], *line_finder.find_lines(img)))
        tell((n + 1) / len(at))
    return out


def still(video, t):
    got = next(frames(video, 3, max(0.0, t - 0.01), t + 0.6), None)
    return None if got is None else got[1].to_ndarray(format="bgr24")


def rough(found, tell=lambda p: None, cancelled=lambda: False):
    """선만 보고 대략 맞춘 경기장 (G, 자리, 너비, 길이, 확대 보정) 몇 가지, 좋은 것부터.

    골대 쪽은 몇 m씩 틀리고 너비가 여러 가지로 나올 수 있다. 미리 그리는 데만 쓰고, 어느 것이 맞는지는 선명한 화면으로 가린다.
    """
    if len(found) < 6:
        return []
    class Stop(Exception):
        pass

    def step(p):
        if cancelled():
            raise Stop
        tell(p)

    try:
        best = line_finder.fit(found, step)[1]
    except Stop:
        return []
    out = []
    for _, G, C, W, L, stretch, _ in best:
        if all(line_finder.apart(C, W, L, *q[1:4]) > 5 for q in out):
            out.append((G, C, W, L, stretch))
    return out[:2]


def _pose(c: Camera, base, size=SIZE) -> Camera:
    G, C, _, _, stretch = base
    return line_finder.as_camera(replace(c, pan=c.pan / stretch).rotation() @ G.T, C, c.f / c.w * size[0] * stretch, *size)


def choose_spots(video, s: Scan, base=None, each=9, cancelled=lambda: False) -> list[Spot]:
    """왼쪽·가운데·오른쪽에서 선이 가장 길고 또렷하게 보이는 순간"""
    t = np.array(s.t)
    u = pan_path(t, [np.nan if c is None else c.pan for c in s.cams])
    f = np.array([np.nan if c is None else c.f for c in s.cams])
    speed = np.abs(np.gradient(u, t))
    half = np.abs(u - 0.5) < 0.08
    if base:  # 하프라인을 가운데에 둔 순간
        turn = np.array([np.nan if c is None else _pose(c, base).pan for c in s.cams])
        to = np.arctan2(base[3] / 2 - base[1][0], base[1][1] - base[2] / 2)
        half = np.abs(turn - to) < 0.2
    out = []
    for place, zone in (("left", u < 0.14), ("center", half), ("right", u > 0.86)):
        at = np.where(zone & np.isfinite(f) & (speed < 0.03))[0]
        if len(at) < 3:
            continue
        at = at[f[at] <= np.percentile(f[at], 50)]  # 넓게 잡힌 화면일수록 선이 많이 보인다
        best = None
        for i in at[np.linspace(0, len(at) - 1, min(each, len(at))).astype(int)]:
            img = None if cancelled() else still(video, t[i])
            if img is None:
                continue
            seg, _ = line_finder.find_lines(img)
            size = np.sort(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))[::-1][:14]
            score = float(np.minimum(size, 0.3 * s.size[0]).sum())
            if best is None or score > best[0]:
                best = (score, float(t[i]))
        if best:
            out.append(Spot(place, best[1]))
    return out


# 선 미리 그리기 -----------------------------------------------------------------
NEED = {"left": ("left_box_front", "left_goal", "left_arc"), "center": ("center_circle",),
        "right": ("right_box_front", "right_goal", "right_arc")}


def draw_ahead(f: Field, images: dict, bases, tell=lambda p: None, cancelled=lambda: False) -> None:
    """세 곳의 선을 미리 맞춰 본다. 자신 없는 곳은 빈칸으로 남긴다(틀린 선을 맞다고 하지 않기 위해)."""
    todo = [s for s in f.spots if images.get(s.place) is not None and f.look(s.t)]
    if not bases or not todo:
        return
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(lambda s: _search(images[s.place], f.look(s.t), bases, cancelled), todo))
    tell(0.7)
    got = [(s, *g) for s, g in zip(todo, got) if g]
    # 세 곳은 카메라 자리와 경기장이 같아야 한다. 함께 풀고, 그 답으로 다시 붙이기를 되풀이한다
    got.sort(key=lambda g: -g[1].share)
    err = 99.0
    for turn in range(3):
        if cancelled() or not got:
            return
        cams, pt, err = solve_views([g[1].marks for g in got], got[0][2], SIZE, fit_size=len(got) > 1,
                                    start=([g[1].cam for g in got], got[0][2]))
        new = [(s, snap(images[s.place], c, pt, (22, 10, 6, 5) if turn == 0 else (12, 6, 5)), pt) for (s, *_), c in zip(got, cams)]
        got = [g for g in new if g[1]]
        tell(0.8 + 0.1 * turn)
    if err > 6:
        return
    sure = lambda s, g: len(g.names) >= 3 and g.share > 0.4 and any(n in g.names for n in NEED[s.place])
    good = [(s, g) for s, g, _ in got if sure(s, g)]
    for s, g in good:
        s.marks, s.cam = g.marks, g.cam
        f.length, f.width = float(pt.length), float(pt.width)
    # 못 맞춘 곳은 맞춘 곳에서 이어 온 방향으로 다시 붙여 본다
    known = Field(f.folder, f.source, size=f.size, t=f.t, rel=f.rel, spots=[Spot(s.place, s.t, cam=g.cam, ok=True) for s, g in good])
    for s in todo if good else []:
        c = None if s.marks else known.camera(s.t)
        g = c and snap(images[s.place], c, pt, (60, 30, 12, 6, 5))
        if g and g.share > 0.4 and sum(n in g.names for n in ("near_touch", "halfway", "center_circle", "far_touch")) >= 2:
            s.marks, s.cam = g.marks, g.cam


def _search(img, look: Camera, bases, cancelled=lambda: False):
    """대략 답마다 방향, 확대, 경기장 크기를 조금씩 바꿔 가며 붙여 보고, 보여야 할 선을 가장 많이 찾은 답을 고른다."""
    k = 0.5
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    white, best = whiteness(small), None
    for big, base in [(1, b) for b in bases] + [(x, bases[0]) for x in (1.06, 1.12, 0.94)]:
        c0, pitch = _pose(look, base), Pitch(base[3] * big, base[2] * big)
        for zoom in (0, -0.08, 0.08, -0.16, 0.16, 0.24):
            for turn in np.radians([0, 3, -3, 6, -6, 9, -9, 12, -12]):
                if cancelled():
                    return None
                c = replace(c0, x=c0.x * big, y=c0.y * big, z=c0.z * big, pan=c0.pan + turn,
                            f=c0.f * k * np.exp(zoom), w=int(c0.w * k), h=int(c0.h * k))
                got = snap(small, c, pitch, (40, 22, 10, 6), white)
                if got:
                    score = got.share + 0.05 * len(got.names)
                    if best is None or score > best[0]:
                        best = (score, got, pitch)
        if best and best[1].share > 0.75 and len(best[1].names) >= 4:
            break  # 이만큼 붙었으면 다른 크기는 볼 것도 없다
    if best is None:
        return None
    score, got, pitch = best
    # 너비만 바꿔 본다. 가운데에서 잰 카메라 자리는 그대로 두므로 옆줄만 움직인다
    mid, old = got.cam, pitch
    for wide in np.arange(45, 80, 1.5):
        if cancelled():
            return None
        pt = replace(old, width=float(wide))
        new = snap(small, replace(mid, y=mid.y + (wide - old.width) / 2), pt, (22, 10, 6), white)
        if new and new.share + 0.05 * len(new.names) > score:
            score, got, pitch = new.share + 0.05 * len(new.names), new, pt
    got = snap(img, replace(got.cam, f=got.cam.f / k, w=SIZE[0], h=SIZE[1]), pitch, (16, 8, 5))
    return (got, pitch) if got else None


# 새 장면에 이어 쓰기 --------------------------------------------------------------
@dataclass
class Carried:
    cams: list
    doubt: np.ndarray
    held: int  # 선에 붙은 화면 수
    seen: int  # 살펴본 화면 수
    marks: dict  # 붙은 자리 몇 장. '선 맞추기' 화면에서 보고 고칠 수 있다
    error: float


def carry(f: Field, clip, start: float, motion: MotionReader, tick=lambda: None, every=0.7) -> Carried | None:
    """장면 전체의 카메라. 이어 쓸 수 없으면 None"""
    step = max(1, round(every * clip.fps))
    seen, white = {}, {}
    for i in range(0, clip.count, step):
        tick()
        c = f.camera(start + i / clip.fps, clip.size)
        if c is not None:
            seen[i] = c
            white[i] = [w.astype(np.uint8) for w in whiteness(clip.frame(i).to_ndarray(format="bgr24"))]  # 메모리를 아끼려고
    if not seen:
        return None

    def attach(near, reach):
        out = {}
        for i, c in near.items():
            tick()
            got = snap(None, c, f.pitch, reach, white[i])
            if got and got.share > 0.25:
                out[i], last[i] = got.cam, got
        return out

    last = {}

    held = _steady(seen, attach(seen, (40, 22, 10, 6, 5)))
    cams, doubt = solve_cameras(motion, held or {k: seen[k] for k in list(seen)[::3]}, tick)
    if held:  # 앞뒤 화면과 이어진 결과에서 한 번 더 붙이면, 처음에 놓친 화면도 붙는다
        held = _steady({i: cams[i] for i in seen}, attach({i: cams[i] for i in seen}, (26, 14, 7, 5))) or held
        cams, doubt = solve_cameras(motion, held, tick)
    else:
        doubt = np.maximum(doubt, 0.5)  # 선에 붙지 못했으면 위치를 믿기 어렵다고 표시한다
    keys = sorted(held)
    best = [max(keys[a:b], key=lambda k: last[k].share) for a, b in _parts(len(keys), 5)]
    return Carried(cams, np.asarray(doubt), len(held), len(seen), {k: last[k].marks for k in best if len(last[k].marks) >= 6},
                   float(np.median([last[k].error for k in keys])) if keys else 0.0)


def _parts(n, k):
    edge = np.linspace(0, n, min(n, k) + 1).astype(int)
    return list(zip(edge, edge[1:]))


def _steady(rough, held):
    """고친 정도가 이웃과 크게 다르면 엉뚱한 선에 붙은 것이므로 버린다."""
    keys = sorted(held)
    if len(keys) < 3:
        return held
    fix = np.array([[held[k].pan - rough[k].pan, held[k].tilt - rough[k].tilt, np.log(held[k].f / rough[k].f)] for k in keys])
    out = {}
    for n, k in enumerate(keys):
        a = max(0, min(n - 3, len(keys) - 7))
        off = np.abs(fix[n] - np.median(fix[a:a + 7], 0))
        if off[0] < np.radians(1.2) and off[1] < np.radians(0.5) and off[2] < 0.07:
            out[k] = held[k]
    return out
