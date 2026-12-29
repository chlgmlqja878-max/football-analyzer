"""영상에서 선수 한 명을 오려 내기(누끼). 발표하며 옮긴 자리에 세워 보여 줄 때만 쓴다.

카메라는 제자리에서 돌고 확대만 하므로, 앞뒤 화면을 지금 화면에 겹쳐 선수가 없는 빈 배경을 만들 수 있다.
그 배경과 다른 곳이 선수다. 가장자리는 색으로 한 번 더 다듬는다(OpenCV GrabCut). 새 AI는 쓰지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .metrics import last_seen

TALL = 300  # 오릴 때의 키(점). 이 크기로 맞춰 놓고 오린다
EDGE = 7  # 둘레에 두르는 흰 테(점). 실제 장면이 아니라 옮겨 놓은 것임을 알 수 있게 한다
SLACK = 7  # 배경이 어긋나도 봐 주는 만큼(점)
STEP = 0.6  # 빈 배경을 만들려고 살펴볼 화면의 간격(초)
AWAY = (1, 2, 3, 5, 7, 10)  # 앞뒤로 살펴볼 화면(STEP의 몇 배)


@dataclass
class Cutout:
    pic: np.ndarray  # 투명도가 있는 그림 (RGBA)
    tall: float  # 그림 안에서의 키(점)
    foot: tuple[float, float]  # 그림 안에서 발의 자리
    drawn: object = None  # 화면에 빨리 그릴 수 있게 바꿔 둔 그림(views가 채운다)


def _turn(a, b) -> np.ndarray:
    """화면 a의 점이 화면 b의 어디인지. 카메라가 제자리에서 돌고 확대만 했을 때 멀고 가까운 모든 것에 맞는다."""
    return b.K() @ b.rotation() @ a.rotation().T @ np.linalg.inv(a.K())


def cut_player(frame_at, cams, i: int, fps: float, foot, tall: float, others=(), cancelled=lambda: False) -> Cutout | None:
    """i번째 화면에서 foot에 선 키 tall의 선수를 오린다. 깔끔하게 오리지 못하면 None

    frame_at(번호) → RGB 화면, others: 가까이 있는 다른 선수들의 (발, 키)
    """
    cam = cams[i]
    if tall < 24 or not 0.3 * tall < foot[0] < cam.w - 0.3 * tall or foot[1] - tall < 0 or foot[1] > cam.h:
        return None  # 너무 작거나 몸이 화면 끝에 잘렸다
    k = TALL / tall
    w, h, fx, fy = round(1.5 * TALL), round(1.42 * TALL), 0.75 * TALL, 1.25 * TALL
    here = np.array([[k, 0, fx - foot[0] * k], [0, k, fy - foot[1] * k], [0, 0, 1.0]])  # 원래 화면 → 오릴 상자
    part = cv2.warpPerspective(frame_at(i), here, (w, h), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    look = _soft(part)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    oval = lambda cx, cy, a, b: ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 < 1
    calm = ~oval(fx, fy - 0.5 * TALL, 0.36 * TALL, 0.7 * TALL)  # 맞춰 보기에 쓸 배경
    layers = []
    for s in sorted([*AWAY, *(-a for a in AWAY)]):  # 시간 순서대로 읽어야 영상을 빨리 푼다
        j = i + round(s * STEP * fps)
        if not 0 <= j < len(cams) or cancelled():
            continue
        M = _turn(cams[j], cams[i])
        corner = np.linalg.inv(here @ M) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1.0]])
        corner = corner[:2] / corner[2]
        if corner[0].min() < 0 or corner[1].min() < 0 or corner[0].max() > cams[j].w or corner[1].max() > cams[j].h:
            continue
        old = _soft(cv2.warpPerspective(frame_at(j), here @ M, (w, h), flags=cv2.INTER_LINEAR))
        layers.append(_settle(old, look, calm))
    if cancelled() or len(layers) < 3:
        return None
    empty = np.median(np.stack(layers), 0).astype(np.float32)
    far = _differ(look, empty)
    noise = float(np.median(far[calm]))
    sure, maybe = far > max(26.0, 4 * noise), far > max(13.0, 2.2 * noise)

    body, wide = oval(fx, fy - 0.52 * TALL, 0.30 * TALL, 0.6 * TALL), oval(fx, fy - 0.5 * TALL, 0.52 * TALL, 0.68 * TALL)
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[wide] = cv2.GC_PR_BGD
    mask[wide & maybe] = cv2.GC_PR_FGD
    mask[body & sure] = cv2.GC_FGD
    mask[wide & ~maybe & (far < max(7.0, 1.3 * noise))] = cv2.GC_BGD
    for (ox, oy), ot in others:  # 옆 선수의 몸은 뺀다
        cx, cy, ot = fx + (ox - foot[0]) * k, fy + (oy - foot[1]) * k, ot * k
        near = oval(cx, cy - 0.54 * ot, 0.27 * ot, 0.6 * ot)
        if oy < foot[1]:  # 뒤에 선 선수는 내 몸에 가려진 곳을 남겨 둔다
            near &= ~oval(fx, fy - 0.52 * TALL, 0.15 * TALL, 0.54 * TALL)
        mask[near] = cv2.GC_BGD
    if (mask == cv2.GC_FGD).sum() < 0.02 * TALL * TALL:
        return None
    try:
        cv2.setRNGSeed(1)
        cv2.grabCut(look.astype(np.uint8), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    return _finish(part, np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)), (fx, fy))


def _soft(rgb: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (0, 0), 1.6).astype(np.float32)


def _differ(look: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """빈 배경과 얼마나 다른지. 배경이 몇 점 어긋나거나 흐려진 것은 다르다고 보지 않는다(흰 선이나 벽 끝이 딸려 오지 않게)."""
    h, w = look.shape[:2]
    big = cv2.copyMakeBorder(empty, SLACK, SLACK, SLACK, SLACK, cv2.BORDER_REPLICATE)
    scale, best = np.array((0.7, 1.3, 1.3), np.float32), None
    for dy in (0, -4, 4, -SLACK, SLACK):
        for dx in (0, -4, 4):
            d = (look - big[SLACK + dy:SLACK + dy + h, SLACK + dx:SLACK + dx + w]) * scale
            d = (d * d).sum(2)
            best = d if best is None else np.minimum(best, d)
    return cv2.GaussianBlur(np.sqrt(best), (0, 0), 2)


def _settle(old: np.ndarray, look: np.ndarray, calm: np.ndarray) -> np.ndarray:
    """카메라 계산이 조금 어긋난 만큼 옮겨 맞춘다."""
    a, b = (np.where(calm, x[..., 0], 0).astype(np.float32) for x in (old, look))
    (dx, dy), good = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    if good < 0.05 or abs(dx) > 25 or abs(dy) > 25:
        return old
    return cv2.warpAffine(old, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def _finish(part, body, foot) -> Cutout | None:
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((15, 1), np.uint8))  # 옆으로 뻗은 가는 것은 경기장 선이다
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(body)
    if n > 1:  # 떨어져 있는 조각은 뒤에 있던 다른 선수다
        body = (label == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, label, stats, _ = cv2.connectedComponentsWithStats(body)
    if n < 2:
        return None
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    body = (label == main).astype(np.uint8)
    top = int(stats[main, cv2.CC_STAT_TOP])
    gap = top - (foot[1] - TALL)
    if 0.05 * TALL < gap < 0.2 * TALL:  # 어두운 벽 앞의 검은 머리는 배경과 구별되지 않는다. 어깨 위 머리 자리를 채운다
        xs = np.flatnonzero(body[top:top + 12].any(0))
        c = (int(xs.mean()), int(foot[1] - 0.915 * TALL))
        cv2.ellipse(body, c, (round(0.062 * TALL), round(0.085 * TALL)), 0, 0, 360, 1, -1)
        cv2.rectangle(body, (c[0] - round(0.03 * TALL), c[1]), (c[0] + round(0.03 * TALL), top + 6), 1, -1)
    n, label, stats, _ = cv2.connectedComponentsWithStats(body)
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    top, high, area = (stats[main, c] for c in (cv2.CC_STAT_TOP, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
    # 사람 모양이 아니거나, 머리나 다리가 잘렸다
    if high < 0.8 * TALL or top > foot[1] - 0.9 * TALL or top + high < foot[1] - 0.14 * TALL or not 0.09 < area / TALL ** 2 < 0.42:
        return None
    body = (label == main).astype(np.uint8) * 255
    wide = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE + 1, 2 * EDGE + 1)))
    soft, edge = (cv2.GaussianBlur(x, (0, 0), 1.8) for x in (body, wide))
    a = soft[..., None] / 255.0
    pic = np.dstack([(part * a + 255 * (1 - a)).round().astype(np.uint8), edge])
    return Cutout(np.ascontiguousarray(pic), float(TALL), (float(foot[0]), float(foot[1])))


def cut_key(n) -> tuple:
    """옮긴 선수(notes.MOVE)의 오린 그림을 찾는 열쇠. 그때 그 자리에 있던 사람이라, 번호나 이름을 고쳐도 그대로다."""
    return n.start, round(n.a[0], 1), round(n.a[1], 1)


def keeper(clip, i: int, memo: dict | None):
    """화면을 꺼내 주는 함수. 푼 화면은 memo에 두고 다시 쓰고, i에서 먼 것은 버린다."""
    memo = {} if memo is None else memo
    for j in [j for j in memo if abs(j - i) > 13 * STEP * clip.fps]:
        del memo[j]

    def frame_at(j):
        if j not in memo:
            memo[j] = clip.frame(j).to_ndarray(format="rgb24")
        return memo[j]

    return frame_at


def cut_note(clip, r, n, cancelled=lambda: False, memo: dict | None = None) -> Cutout | None:
    """옮긴 선수 n을, 옮기기 시작한 화면에서 오린다.

    memo: 풀어 둔 화면들. 같은 순간에 여러 명을 옮길 때 두 번째 선수부터는 훨씬 빨리 끝난다.
    """
    i, tracks = min(n.start, clip.count - 1, len(r.cams) - 1), r.squad.tracks
    me, others = None, []
    for t in tracks:
        now = t.at(last_seen(tracks, i, clip.fps))
        if now is None:
            continue
        foot = r.cams[i].to_image([now[0]])[0]
        if not np.isfinite(foot).all():
            continue
        if t.id == n.who:
            me = foot, now[2]
        else:
            others.append((foot, now[2]))
    if me is None:
        return None
    (x, _), tall = me
    return cut_player(keeper(clip, i, memo), r.cams, i, clip.fps, *me,
                      [o for o in others if abs(o[0][0] - x) < tall], cancelled)
