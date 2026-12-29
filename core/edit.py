"""사용자가 고치는 일: 번호 합치기·나누기·맞바꾸기, 화면 밖 선수 놓기, 되돌리기.

Track은 고치지 않고 늘 새로 만들어 바꿔 끼운다. 그래서 되돌리기는 목록만 기억해 두면 된다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .track import MAX_STEP, Track

FILL = 3.0  # 이보다 짧게(초) 끊긴 곳은 이어서 보여주고, 더 길면 비워 둔다


class EditError(ValueError):
    """사용자에게 그대로 보여줄 수 있는 쉬운 말의 안내."""


@dataclass
class Placed:
    """화면 밖 선수를 사용자가 직접 놓은 점. 놓은 시점들 사이는 곧게 이어서 움직인다."""
    id: int
    team: int
    keys: dict[int, tuple[float, float]]  # 장면 번호 → 위치(미터)
    name: str = ""
    keeper: bool = False
    start: int = 0
    end: int | None = None

    def at(self, i: int):
        if i < self.start or (self.end is not None and i > self.end):
            return None
        k = sorted(self.keys)
        return np.array([np.interp(i, k, [self.keys[f][a] for f in k]) for a in (0, 1)])


@dataclass
class Team:
    name: str
    formation: str = ""
    ours: bool = False  # 우리 팀인지. 사용자가 고르기 전에는 둘 다 False

    @property
    def about(self) -> str:
        """이름 뒤에 붙이는 말: (우리 팀, 4-4-2)"""
        words = [w for w in ("우리 팀" if self.ours and self.name != "우리 팀" else "", self.formation) if w]
        return f" ({', '.join(words)})" if words else ""


@dataclass
class Squad:
    """사용자가 고칠 수 있는 것 전부."""
    tracks: list[Track]
    placed: list[Placed] = field(default_factory=list)
    teams: list[Team] = field(default_factory=lambda: [Team("첫째 팀"), Team("둘째 팀")])
    first_left: bool = True  # 첫째 팀이 왼쪽 골대를 지키는가
    edited: bool = False

    def copy(self) -> "Squad":
        return Squad(list(self.tracks), [replace(p, keys=dict(p.keys)) for p in self.placed],
                     [replace(t) for t in self.teams], self.first_left, self.edited)

    @property
    def ours(self) -> int | None:
        """우리 팀이 몇째 팀인지(0, 1). 아직 고르지 않았으면 None"""
        return next((k for k, t in enumerate(self.teams) if t.ours), None)

    def set_ours(self, team: int | None, attack: str = "") -> None:
        """우리 팀을 정한다. attack: 우리 팀이 공격하는 쪽(left/right). 알면 지키는 골대도 짐작 대신 그것으로 정한다."""
        for k, t in enumerate(self.teams):
            t.ours = k == team
        if team is not None and attack:
            self.first_left = (attack == "right") == (team == 0)

    def find(self, who: int):
        return next((p for p in [*self.tracks, *self.placed] if p.id == who), None)

    def new_id(self) -> int:
        return max((p.id for p in [*self.tracks, *self.placed]), default=0) + 1

    def _track(self, who: int) -> Track:
        t = self.find(who)
        if not isinstance(t, Track):
            raise EditError("직접 놓은 점은 합치거나 나눌 수 없어요.")
        return t

    def _swap_in(self, old: list[int], new: list[Track]) -> None:
        self.tracks = [t for t in self.tracks if t.id not in old] + [t for t in new if t is not None]
        self.tracks.sort(key=lambda t: t.id)
        self.edited = True

    def update(self, who: int, **changes) -> None:
        for group in (self.tracks, self.placed):
            for k, t in enumerate(group):
                if t.id == who:
                    group[k] = replace(t, **changes)
        self.edited = True

    def remove(self, who: int) -> None:
        self.tracks = [t for t in self.tracks if t.id != who]
        self.placed = [p for p in self.placed if p.id != who]
        self.edited = True

    def merge(self, keep: int, other: int, fps: float) -> None:
        """other를 keep에 합친다. 번호, 이름, 팀은 keep의 것을 쓴다."""
        a, b = self._track(keep), self._track(other)
        both = np.intersect1d(a.frames[a.seen], b.frames[b.seen])
        together = len(both) * _step(a) / fps
        if together > 1.0:
            raise EditError(f"두 선수가 함께 보이는 시간이 {together:.0f}초 있어서 같은 선수로 합칠 수 없어요. "
                            "두 선수가 중간에 서로 바뀐 것이라면 '다른 선수와 맞바꾸기'를 써 주세요.")
        first, last = (a, b) if a.frames[0] <= b.frames[0] else (b, a)
        middle = both.mean() if len(both) else np.inf
        rows = {}
        for t in (last, first):
            for k, f in enumerate(t.frames):
                old = rows.get(f)
                prefer = t.seen[k] if old is None or old[0].seen[old[1]] != t.seen[k] else (t is first) == (f <= middle)
                if old is None or prefer:
                    rows[f] = (t, k)
        self._swap_in([keep, other], [_build(replace(a, name=a.name or b.name), rows, fps)])

    def split(self, who: int, frame: int, fps: float) -> int:
        """frame부터는 다른 선수로 나눈다. 새 번호를 돌려준다."""
        t = self._track(who)
        head, tail = _rows(t, end=frame), _rows(t, start=frame)
        if not head or not tail:
            raise EditError("이 선수가 나오는 구간의 중간에서 나눠 주세요. 시간 막대의 색 띠가 나오는 구간이에요.")
        new = self.new_id()
        self._swap_in([who], [_build(t, head, fps), _build(replace(t, id=new, name="", keeper=False), tail, fps)])
        return new

    def swap(self, a: int, b: int, frame: int, fps: float) -> None:
        """frame부터 두 선수의 번호를 맞바꾼다(겹친 뒤 번호가 서로 바뀐 경우)."""
        x, y = self._track(a), self._track(b)
        tail_x, tail_y = _rows(x, start=frame), _rows(y, start=frame)
        if not tail_x and not tail_y:
            raise EditError("이 시점 뒤에는 두 선수가 모두 나오지 않아요. 두 선수가 서로 바뀌기 시작한 장면으로 가 주세요.")
        head_x, head_y = _rows(x, end=frame), _rows(y, end=frame)
        if not head_x and not head_y:
            raise EditError("이 시점 앞에는 두 선수가 모두 나오지 않아요. 두 선수가 서로 바뀐 장면으로 가 주세요.")
        self._swap_in([a, b], [_build(x, head_x | tail_y, fps), _build(y, head_y | tail_x, fps)])

    def suggest(self, who: int, fps: float, limit: int = 3) -> list[tuple[int, float, float]]:
        """합칠 만한 번호: (번호, 몇 초 뒤(-면 앞), 떨어진 거리)"""
        t, out = self.find(who), []
        if not isinstance(t, Track):
            return out
        for o in self.tracks:
            if o.id == who or _rivals(t, o):
                continue
            if len(np.intersect1d(t.frames[t.seen], o.frames[o.seen])) * _step(t) / fps > 0.5:
                continue
            for first, last, sign in ((t, o, 1), (o, t, -1)):
                gap = (last.frames[0] - first.frames[-1]) / fps
                if not -0.6 < gap < 15:
                    continue
                far = float(np.linalg.norm(last.xy[0] - first.xy[-1]))
                if far > min(18.0, 3 + 6 * max(gap, 0)):
                    continue
                color = float(np.nan_to_num(np.linalg.norm(t.feat - o.feat), nan=0.2))
                out.append((far / (3 + 2 * abs(gap)) + 1.5 * color + 0.08 * abs(gap), (o.id, float(sign * max(gap, 0.0)), far)))
        return [x for _, x in sorted(out)[:limit]]

    def place(self, team: int, frame: int, xy) -> int:
        new = self.new_id()
        self.placed.append(Placed(new, team, {int(frame): (float(xy[0]), float(xy[1]))}))
        self.edited = True
        return new

    def move(self, who: int, frame: int, xy) -> None:
        p = self.find(who)
        self.update(who, keys={**p.keys, int(frame): (float(xy[0]), float(xy[1]))})


def tag(who: int) -> str:
    """프로그램이 붙이는 임시 이름: A, B ... Z, A2, B2 ... 등번호와 헷갈리지 않게 숫자로 시작하지 않는다."""
    n, k = divmod(who - 1, 26)
    return chr(65 + k) + (str(n + 1) if n else "")


def called(p) -> str:
    """글에서 선수를 부르는 말: 이름, 15번, 골키퍼, 선수 B"""
    return (f"{p.name}번" if p.name.isdigit() else p.name) or ("골키퍼" if p.keeper else f"선수 {tag(p.id)}")


def _rivals(a: Track, b: Track) -> bool:
    return a.team != b.team and 2 not in (a.team, b.team)


def _step(t: Track) -> int:
    return int(np.median(np.diff(t.frames))) if len(t.frames) > 1 else 1


def _rows(t: Track, start=-1, end=10 ** 9) -> dict:
    return {f: (t, k) for k, f in enumerate(t.frames) if start <= f < end}


def _build(base: Track, rows: dict, fps: float) -> Track | None:
    """장면별로 고른 (원래 선수, 몇 번째)를 모아 한 선수로 만든다. 짧은 빈 곳은 메운다."""
    if not rows:
        return None
    fr = np.array(sorted(rows))
    pick = lambda name: np.array([getattr(rows[f][0], name)[rows[f][1]] for f in fr])
    xy, seen, height = pick("xy"), pick("seen"), pick("height").astype(float)
    step = max(1, _step(rows[fr[0]][0]))
    extra = [np.arange(a + step, b, step) for a, b in zip(fr, fr[1:]) if MAX_STEP < b - a <= FILL * fps]
    if extra:
        add = np.concatenate(extra)
        al = np.concatenate([fr, add])
        o = al.argsort()
        xy = np.column_stack([np.interp(al, fr, xy[:, k]) for k in (0, 1)])[o]
        height, seen, fr = np.interp(al, fr, height)[o], np.concatenate([seen, np.zeros(len(add), bool)])[o], al[o]
    return replace(base, frames=fr, xy=xy, seen=seen.astype(bool), height=height)


def relocate(tracks: list[Track], old_cams, new_cams) -> list[Track]:
    """선을 다시 맞췄을 때: 고친 번호와 이름은 두고, 화면에서 서 있던 자리로 위치만 다시 계산한다."""
    out = []
    for t in tracks:
        xy = np.array([new_cams[f].to_pitch(old_cams[f].to_image([p]))[0] for f, p in zip(t.frames, t.xy)])
        ok = np.isfinite(xy).all(1)
        if ok.sum() >= 2:
            out.append(replace(t, frames=t.frames[ok], xy=xy[ok], seen=t.seen[ok], height=t.height[ok]))
    return out


def guess_first_left(tracks: list[Track]) -> bool:
    """두 팀 중 평균 위치가 왼쪽인 팀이 왼쪽 골대를 지킨다고 본다(사용자가 바꿀 수 있음)."""
    mean = [np.concatenate([t.xy[:, 0] for t in tracks if t.team == k] or [[np.nan]]).mean() for k in (0, 1)]
    return not mean[0] > mean[1]
