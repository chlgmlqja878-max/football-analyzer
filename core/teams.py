"""상의 색으로 팀을 나눈다."""
from __future__ import annotations

import cv2
import numpy as np

OTHER = 2  # 심판, 골키퍼, 그 밖의 사람
DARK = np.array([0.0, 0.0, -0.6])  # 검은 옷 팀의 대표 색


def shirt_feature(frame: np.ndarray, box) -> np.ndarray:
    """[빨강/초록, 파랑/초록, 밝기] - 조명이 어두워도 색감이 남도록 비율로 본다. 못 구하면 nan."""
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    crop = frame[max(0, y1 + int(h * .20)):y1 + int(h * .48), max(0, x1 + int(w * .25)):x2 - int(w * .25) + 1]
    if crop.size < 60:
        return np.full(3, np.nan, np.float32)
    px = cv2.blur(crop, (3, 3)).reshape(-1, 3).astype(np.float32) + 12  # 아주 어두운 점의 잡음을 줄임
    rg, bg = np.log(px[:, 2] / px[:, 1]), np.log(px[:, 0] / px[:, 1])
    lum = np.log(px.mean(1) / 100)
    grass = (rg < -0.05) & (bg < -0.12)
    if (~grass).sum() > 0.25 * len(px):
        rg, bg, lum = rg[~grass], bg[~grass], lum[~grass]
    # 색이 진한 쪽을 대표로: 흰 등번호나 팔이 섞여도 유니폼 색이 남는다
    sat = np.hypot(rg, bg)
    top = sat >= np.quantile(sat, 0.4)
    return np.array([np.median(rg[top]), np.median(bg[top]), 0.35 * np.median(lum)], np.float32)


def _by_light(light: np.ndarray, w: np.ndarray):
    """밝은 옷과 어두운 옷 사이의 경계 밝기. 뚜렷이 갈리지 않으면 None

    어두운 옷은 멀리 있을수록 잔디가 섞여 밝기가 넓게 퍼지므로, 가운데가 아니라 두 무리의 퍼진 정도까지 보고 나눈다.
    """
    order, best = light.argsort(), None
    x, w = light[order], w[order] / w.sum()
    for i in range(1, len(x)):
        a, b = w[:i].sum(), w[i:].sum()
        if min(a, b) < 0.2:
            continue
        ma, mb = np.average(x[:i], weights=w[:i]), np.average(x[i:], weights=w[i:])
        sa = max(0.03, np.sqrt(np.average((x[:i] - ma) ** 2, weights=w[:i])))
        sb = max(0.03, np.sqrt(np.average((x[i:] - mb) ** 2, weights=w[i:])))
        cost = a * np.log(sa / a) + b * np.log(sb / b)
        if best is None or cost < best[0]:
            best = (cost, (x[i - 1] + x[i]) / 2, mb - ma)
    return best[1] if best and best[2] > 0.18 else None


def split_teams(feats: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """선수별 대표 색 → 팀 번호(0, 1, OTHER)와 두 팀의 중심 색."""
    n = len(feats)
    team = np.full(n, OTHER)
    ok = np.isfinite(feats).all(1)
    if ok.sum() < 2:
        return team, np.zeros((2, 3))
    X, w = feats[ok], weights[ok].astype(float)
    best = None
    for i in range(len(X)):  # 모든 두 사람 조합에서 시작해 가장 잘 나뉘는 두 색을 고른다
        for j in range(i):
            c = np.stack([X[i], X[j]])
            for _ in range(12):
                d = np.linalg.norm(X[:, None] - c[None], axis=2)
                k = d.argmin(1)
                near = d.min(1) < 0.35  # 두 팀 색과 먼 사람은 중심 계산에서 뺀다
                new = np.stack([np.average(X[(k == t) & near], axis=0, weights=w[(k == t) & near])
                                if ((k == t) & near).any() else c[t] for t in (0, 1)])
                if np.allclose(new, c, atol=1e-4):
                    break
                c = new
            d = np.linalg.norm(X[:, None] - c[None], axis=2)
            cost = (np.minimum(d.min(1), 0.35) ** 2 * w).sum()
            if best is None or cost < best[0]:
                best = (cost, c, d)
    _, c, d = best
    lab = d.argmin(1)
    lab[d.min(1) > 0.38] = OTHER
    for i in np.flatnonzero(lab == OTHER):  # 조명이 밝은 곳에서는 같은 유니폼도 색이 진해지므로 색의 방향으로 한 번 더 본다
        for t in (0, 1):
            a, b = X[i, :2], c[t, :2]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if nb > 0.3 and 0.5 < na / nb < 2.5 and a @ b / (na * nb) > 0.97:
                lab[i] = t
    # 두 팀의 색감이 비슷하면(하늘색과 검은색, 흰색과 검은색) 밝기로 다시 나눈다. 어두운 옷의 색감은 거의 잡음이다
    ours = lab != OTHER
    edge = _by_light(X[ours, 2], w[ours]) if ours.sum() > 3 and np.linalg.norm(c[0, :2] - c[1, :2]) < 0.35 else None
    if edge is not None:
        lab[ours] = X[ours, 2] < edge
        c = np.stack([np.average(X[lab == 0], axis=0, weights=w[lab == 0]), DARK])
    if np.hypot(*c[1, :2]) > np.hypot(*c[0, :2]):  # 색이 진한 팀을 0번으로. 같은 영상이면 장면이 달라도 순서가 같다
        lab = np.where(lab == 0, 1, np.where(lab == 1, 0, lab))
        c = c[::-1]
    team[ok] = lab
    return team, c


def feature_to_rgb(f) -> tuple[int, int, int]:
    """대표 색을 화면에서 잘 보이는 색으로 바꾼다."""
    v = np.array([np.exp(f[0]), 1.0, np.exp(f[1])])
    v = v / v.max()
    if v.min() > 0.72:  # 무채색 유니폼: 밝기로 흰색/검정 구분
        return (245, 245, 245) if f[2] > -0.45 else (45, 45, 50)
    v = (v - v.min() * 0.8) / (1 - v.min() * 0.8)  # 진하게
    return tuple(int(40 + 200 * x) for x in v)
