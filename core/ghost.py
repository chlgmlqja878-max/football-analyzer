"""옮긴 선수가 원래 있던 자리를 투명하게 보이게 하기. 선수가 없는 배경을 만들어 그 위에 비치게 덮는다.

카메라가 제자리에서 돌고 확대만 하므로, 앞뒤 화면에서 사람이 없던 곳만 모으면 그 자리의 빈 잔디가 된다.
완전히 지우지 않고 흐릿하게 남긴다. 실제로는 거기 있었다는 것이 보여야 하기 때문이다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cutout import STEP, _turn, cut_key, keeper
from .metrics import last_seen

LEFT = 0.22  # 원래 모습을 이만큼 남긴다
PART = 1.8  # 배경 하나를 이만큼의 시간(초)에 쓴다
AROUND = (0, 1, 2, 3, 5, 7, 9)  # 앞뒤로 살펴볼 화면(STEP의 몇 배)
WIDE, HIGH = 0.46, 0.66  # 투명하게 할 둥근 자리(키의 몇 배)


@dataclass
class Plate:
    """선수가 없는 배경 한 조각"""
    pic: np.ndarray  # RGB
    at: tuple[float, float]  # cam 화면에서 왼쪽 위 자리
    cam: object


def parts(n, count: int, fps: float) -> range:
    """그림 n이 보이는 동안 필요한 배경의 번호들"""
    return range(int(max(0, min(n.end, count - 1) - n.start) / (PART * fps)) + 1)


def part_at(n, i: float, fps: float) -> int:
    return int(max(0, i - n.start) / (PART * fps))


def missing(notes, have: dict, count: int, fps: float) -> list[tuple]:
    """아직 만들지 않은 (그림, 배경 번호). 앞선 것부터"""
    return sorted(((n, k) for n in notes for k in parts(n, count, fps) if (*cut_key(n), k) not in have),
                  key=lambda x: x[0].start + x[1] * PART * fps)


def _body(cam, track, i) -> tuple | None:
    """i 화면에서 이 사람의 (발, 키)"""
    now = track.at(i)
    if now is None:
        return None
    foot = cam.to_image([now[0]])[0]
    return (foot, now[2]) if np.isfinite(foot).all() else None


def plate(clip, r, n, k: int, cancelled=lambda: False, memo: dict | None = None) -> Plate | None:
    """그림 n의 k번째 배경. memo: 풀어 둔 화면들"""
    fps, tracks = clip.fps, r.squad.tracks
    count = min(clip.count, len(r.cams))
    first = n.start + round(k * PART * fps)
    mid = min(count - 1, first + round(PART * fps / 2))
    me = next((t for t in tracks if t.id == n.who), None)
    if me is None or first >= count:
        return None
    base, box = r.cams[mid], []
    for i in range(first, min(count, first + round(PART * fps) + 1), max(1, round(fps / 10))):
        b = _body(r.cams[i], me, last_seen(tracks, i, fps))
        if b is not None:
            (x, y), t = b
            q = _turn(r.cams[i], base) @ np.array([[x - 0.6 * t, x + 0.6 * t] * 2, [y - 1.25 * t] * 2 + [y + 0.25 * t] * 2, [1.0] * 4])
            box.append((q[:2] / q[2]).T)
    if not box:
        return None
    box = np.concatenate(box)
    x0, y0 = np.floor(box.min(0))
    w, h = np.ceil(box.max(0) - (x0, y0)).astype(int)
    if w > 2 * base.w or h > 2 * base.h:
        return None
    move = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    layers, holes = [], []
    middle, frame_at = round((mid - n.start) / (STEP * fps)), keeper(clip, mid, memo)
    for s in sorted({s * a for a in AROUND for s in (-1, 1)}):
        j = n.start + round((middle + s) * STEP * fps)  # 오릴 때 푼 화면과 같은 것을 고른다
        if not 0 <= j < count:
            continue
        if cancelled():
            return None
        cam, img = r.cams[j], frame_at(j)
        free = np.full(img.shape[:2], 255, np.uint8)
        for t in tracks:  # 사람이 있던 곳은 배경이 아니다
            b = _body(cam, t, last_seen(tracks, j, fps))
            if b is not None and abs(b[0]).max() < 1e4:
                (x, y), tall = b
                cv2.ellipse(free, (round(x), round(y - 0.5 * tall)), (round(0.42 * tall), round(0.68 * tall)), 0, 0, 360, 0, -1)
        M = move @ _turn(cam, base)
        layers.append(cv2.warpPerspective(img, M, (int(w), int(h)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        holes.append(cv2.warpPerspective(free, M, (int(w), int(h)), flags=cv2.INTER_NEAREST) == 0)
    if len(layers) < 3:
        return None
    stack, gone = np.stack(layers), np.stack(holes)
    pic = np.ma.median(np.ma.masked_array(stack, np.repeat(gone[..., None], 3, -1)), 0)
    never = gone.all(0)
    pic = np.ma.filled(pic, 0).round().astype(np.uint8)
    if never.any():  # 내내 누군가 서 있던 곳은 둘레의 잔디로 메운다
        pic = cv2.inpaint(pic, never.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return Plate(np.ascontiguousarray(pic), (float(x0), float(y0)), base)


def cover(p: Plate, cam, foot, tall: float, scale: float, others=()) -> tuple[np.ndarray, float, float] | None:
    """지금 화면(cam)에서 foot에 선 키 tall의 선수를 덮을 그림. 결과: (RGBA, 왼쪽, 위). 자리는 화면의 점에 scale을 곱한 값

    others: 가까이 있는 다른 선수들의 (발, 키). 그 선수들은 덮지 않는다.
    """
    a, b = WIDE * tall * scale, HIGH * tall * scale
    cx, cy = foot[0] * scale, (foot[1] - 0.5 * tall) * scale
    x0, y0, w, h = int(cx - a) - 1, int(cy - b) - 1, int(2 * a) + 3, int(2 * b) + 3
    if w < 6 or w * h > 4e6:
        return None
    M = np.array([[scale, 0, -x0], [0, scale, -y0], [0, 0, 1.0]]) @ _turn(p.cam, cam) @ np.array([[1, 0, p.at[0]], [0, 1, p.at[1]], [0, 0, 1.0]])
    pic = cv2.warpPerspective(p.pic, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    few = 4 if w > 40 else 1  # 투명한 정도는 부드럽게 변하므로 성기게 셈하고 늘린다
    xs, ys = ((np.arange(-(-n // few), dtype=np.float32) + 0.5) * few - 0.5 for n in (w, h))
    xs, ys = xs + x0, ys[:, None] + y0
    keep = _dome(xs, ys, cx, cy, a, b)
    for (ox, oy), t in others:
        near = _dome(xs, ys, ox * scale, (oy - 0.5 * t) * scale, 0.36 * t * scale, 0.62 * t * scale)
        if oy < foot[1]:  # 뒤에 선 선수는 내 몸에 가려진 곳을 빼고 남긴다
            near = near * (1 - _dome(xs, ys, cx, cy, 0.24 * tall * scale, 0.58 * tall * scale))
        keep = keep * (1 - near)
    out = cv2.cvtColor(pic, cv2.COLOR_RGB2RGBA)
    keep = cv2.resize(keep.astype(np.float32), (keep.shape[1] * few, keep.shape[0] * few), interpolation=cv2.INTER_LINEAR)[:h, :w]
    out[..., 3] = keep * (255 * (1 - LEFT))
    return out, x0, y0


def _dome(xs, ys, cx, cy, a, b) -> np.ndarray:
    """가운데는 1, 가장자리로 갈수록 부드럽게 0"""
    d = np.sqrt(((xs - cx) / a) ** 2 + ((ys - cy) / b) ** 2)
    return np.clip((1 - d) / 0.22, 0, 1)
