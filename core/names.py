"""영상마다 두 팀의 이름과, 어느 쪽이 우리 팀인지 기억한다. 같은 영상의 다른 장면에서는 옷 색이 가까운 쪽에 붙인다."""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

from .edit import Squad

DEFAULTS = ("첫째 팀", "둘째 팀")  # 저장 파일에서 "아직 이름이 없음"을 뜻한다. 화면에는 옷 색으로 바꿔 보여준다


def shirt(rgb) -> str:
    """옷 색을 부르는 말. 애매하면 빈 글"""
    h, light, sat = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
    if light > 0.75:
        return "흰"
    if light < 0.2:
        return "검은"
    if sat < 0.25:
        return "회색"
    names = (18, "빨간"), (42, "주황"), (70, "노란"), (165, "초록"), (207, "하늘색"), (255, "파란"), (290, "보라"), (335, "분홍"), (361, "빨간")
    return next(n for top, n in names if h * 360 < top)


def by_color(colors) -> tuple[str, str]:
    """이름을 적기 전에 부를 말: 빨간 팀, 흰 팀. 두 팀이 같은 말로 불리면 밝기로 나눈다."""
    a, b = map(shirt, colors)
    if a and b and a != b:
        return f"{a} 팀", f"{b} 팀"
    names = "밝은 옷 팀", "어두운 옷 팀"
    return names if sum(colors[0]) >= sum(colors[1]) else names[::-1]


def fill(squad: Squad, colors) -> None:
    """아직 이름이 없는 팀을 옷 색으로 부른다."""
    for t, d, name in zip(squad.teams, DEFAULTS, by_color(colors)):
        if t.name in (d, ""):
            t.name = name


def unnamed(squad: Squad, colors) -> bool:
    return all(t.name in (d, auto) for t, d, auto in zip(squad.teams, DEFAULTS, by_color(colors)))


def _read(file: Path) -> dict:
    try:
        d = json.loads(file.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(file: Path, key: str, squad: Squad, colors, sure=False) -> None:
    """sure: 옷 색으로 부르는 이름이어도 사용자가 그렇게 적은 것"""
    names = [t.name for t in squad.teams]
    if unnamed(squad, colors) and not sure:
        if squad.ours is None:
            return
        names = recall(file, key, colors) or ("", "")  # 우리 팀만 고르고 이름은 아직 안 적었다
    d = _read(file)
    d[key] = [[n, [int(v) for v in c], t.ours] for n, t, c in zip(names, squad.teams, colors)]
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(file)


def _pair(file: Path, key: str, colors):
    """기억해 둔 두 팀 [이름, 색, 우리 팀인지]을 이 장면의 순서로. 예전 기록에는 셋째 것이 없다"""
    try:
        a, b = _read(file)[key]
        far = lambda x, y: sum((p - q) ** 2 for p, q in zip(x, y))
        straight, crossed = far(a[1], colors[0]) + far(b[1], colors[1]), far(a[1], colors[1]) + far(b[1], colors[0])
        return (a, b) if straight <= crossed else (b, a)
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def recall(file: Path, key: str, colors) -> tuple[str, str] | None:
    """기억해 둔 이름을 이 장면의 (첫째 팀, 둘째 팀) 순서로. 없으면 None"""
    pair = _pair(file, key, colors)
    return (str(pair[0][0]), str(pair[1][0])) if pair and pair[0][0] and pair[1][0] else None


def recall_ours(file: Path, key: str, colors) -> int | None:
    """기억해 둔 우리 팀이 이 장면에서 몇째 팀인지. 고른 적이 없으면 None"""
    return next((k for k, t in enumerate(_pair(file, key, colors) or ()) if len(t) > 2 and t[2]), None)
