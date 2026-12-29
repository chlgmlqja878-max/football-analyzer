"""영상과 작전판에 직접 그린 화살표·구역·메모와 옮긴 선수. 경기장 좌표로 기억해 카메라가 움직여도 제자리에 있다."""
from __future__ import annotations

from dataclasses import dataclass, replace

ARROW, PASS, ZONE, TEXT, MOVE = "arrow", "pass", "zone", "text", "move"
KINDS = (ARROW, PASS, ZONE, TEXT, MOVE)
COLORS = ("#ffe14d", "#ffffff", "#ff5c5c", "#4cc9f0")
SMALLEST = 1.0  # 이보다 짧게 끌면(m) 잘못 누른 것으로 본다


@dataclass(frozen=True)
class Note:
    id: int
    kind: str
    a: tuple[float, float]
    b: tuple[float, float]
    start: int  # 보이기 시작하는 장면 번호
    end: int
    color: str = COLORS[0]
    text: str = ""
    who: int | None = None  # 옮긴 선수(MOVE)의 번호. a는 옮길 때 실제로 있던 자리, b는 옮긴 자리

    def visible(self, i: int) -> bool:
        return self.start <= i <= self.end

    def moved(self, dx: float, dy: float) -> "Note":
        return replace(self, a=(self.a[0] + dx, self.a[1] + dy), b=(self.b[0] + dx, self.b[1] + dy))

    @property
    def big_enough(self) -> bool:
        w, h = abs(self.a[0] - self.b[0]), abs(self.a[1] - self.b[1])
        return self.kind == TEXT or (min(w, h) >= SMALLEST if self.kind == ZONE else (w * w + h * h) ** .5 >= SMALLEST)


def moves_at(notes, i: float) -> dict[int, Note]:
    """그 순간에 옮겨 놓은 선수들: 번호 → 그림. 한 선수를 여러 번 옮겼으면 나중 것"""
    return {n.who: n for n in sorted(notes, key=lambda n: n.start) if n.kind == MOVE and n.visible(i)}


def follow(notes, spot, tracks, near=0.3, same=False) -> list[Note]:
    """선수를 합치거나 나누면 번호가 달라진다. 옮긴 선수의 번호를, 그때 그 자리에 있던 선수의 것으로 맞춘다.

    spot(선수, 장면) → 위치나 None. same이면 번호는 그대로이고 자리만 다시 계산된 것이다. 찾지 못한 것은 뺀다.
    """
    out = []
    for n in notes:
        if n.kind != MOVE:
            out.append(n)
            continue
        at = {t.id: p for t in tracks if (p := spot(t, n.start)) is not None}
        if same:
            if n.who in at:
                out.append(replace(n, a=tuple(map(float, at[n.who]))))
            continue
        far = {who: ((p[0] - n.a[0]) ** 2 + (p[1] - n.a[1]) ** 2) ** .5 for who, p in at.items()}
        who = n.who if far.get(n.who, 1e9) <= near else min(far, key=far.get, default=None)
        if who is not None and far[who] <= near:
            out.append(replace(n, who=who))
    return out


def starts(notes) -> list[int]:
    """그림이 나타나는 시점들"""
    return sorted({n.start for n in notes})


def next_id(notes) -> int:
    return max((n.id for n in notes), default=0) + 1


def from_dict(d: dict) -> Note:
    n = Note(**{**d, "a": tuple(map(float, d["a"])), "b": tuple(map(float, d["b"]))})
    if n.kind not in KINDS:
        raise ValueError(n.kind)
    return n
