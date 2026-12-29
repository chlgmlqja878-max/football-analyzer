"""장면 저장 폴더. 폴더 하나에 구간 영상, 분석 결과, 기준 표시가 모두 들어간다."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np

from . import notes as note_book
from .edit import Placed, Squad, Team, guess_first_left
from .pitch import Camera, Pitch
from .track import Track


def parse_time(text: str) -> float:
    """'2:05', '1:02:05', '125' → 초"""
    text = text.strip()
    if not re.fullmatch(r"\d+(:\d{1,2}){0,2}(\.\d+)?", text):
        raise ValueError("시간은 2:05처럼 '분:초'로 적어 주세요.")
    out = 0.0
    for part in text.split(":"):
        out = out * 60 + float(part)
    return out


def show_time(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


@dataclass
class Result:
    cams: list[Camera]
    doubt: np.ndarray
    pitch: Pitch
    error: float
    squad: Squad
    colors: list[tuple[int, int, int]]


@dataclass
class Scene:
    folder: Path
    title: str
    source: str = ""
    start: float = 0.0
    end: float = 0.0
    created: str = ""
    length: float = 105.0
    width: float = 68.0
    auto_size: bool = True
    marks: dict[int, list[dict]] = field(default_factory=dict)
    trouble: ClassVar[str] = ""  # 기록을 읽다가 생긴 일. 화면에 한 번 알린다

    clip = property(lambda s: s.folder / "clip.mp4")
    analysis = property(lambda s: s.folder / "analysis.npz")
    result_file = property(lambda s: s.folder / "result.json")
    players_file = property(lambda s: s.folder / "players.json")
    notes_file = property(lambda s: s.folder / "notes.json")

    def save(self) -> None:
        d = asdict(self)
        d.pop("folder")
        d["marks"] = {str(k): v for k, v in self.marks.items() if v}
        _write(self.folder / "scene.json", d)

    @classmethod
    def load(cls, folder: Path) -> "Scene":
        d = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        d["marks"] = {int(k): v for k, v in d["marks"].items()}
        return cls(folder=folder, **d)

    def save_result(self, r: Result) -> None:
        _write(self.result_file, {
            "pitch": asdict(r.pitch), "error": r.error, "doubt": np.round(r.doubt, 3).tolist(),
            "colors": r.colors, "cams": [list(asdict(c).values()) for c in r.cams]})
        self.save_players(r.squad)
        self.keep_copies()  # 카메라 계산과 선수 기록의 사본이 서로 다른 때의 것이 되지 않게

    def save_players(self, s: Squad) -> None:
        """사용자가 고칠 때마다 저장한다(카메라 계산 결과와 따로 두어 빠르다)."""
        _write(self.players_file, {
            "teams": [asdict(t) for t in s.teams], "first_left": s.first_left, "edited": s.edited,
            "placed": [asdict(p) for p in s.placed],
            "tracks": [{"id": t.id, "team": t.team, "name": t.name, "keeper": t.keeper, "frames": t.frames.tolist(), "xy": np.round(t.xy, 2).tolist(),
                        "seen": t.seen.astype(int).tolist(), "height": np.round(t.height).tolist(),
                        "feat": [None if np.isnan(v) else float(v) for v in t.feat]} for t in s.tracks]})

    def keep_copies(self) -> None:
        """장면을 닫을 때, 고친 내용까지 사본에 담는다."""
        for f in (self.result_file, self.players_file, self.notes_file):
            _keep_copy(f)

    def save_notes(self, notes) -> None:
        _write(self.notes_file, [asdict(n) for n in notes])

    def load_notes(self) -> list:
        """직접 그린 그림. load_result 다음에 부른다(알릴 말을 이어 적는다)."""
        read = lambda f: [note_book.from_dict(d) for d in json.loads(f.read_text(encoding="utf-8"))]
        try:
            notes = read(self.notes_file)
            _keep_copy(self.notes_file)
            return notes
        except FileNotFoundError:
            return []
        except (AttributeError, KeyError, TypeError, ValueError):
            _set_aside(self.notes_file)
        try:
            notes, end = read(_copy_of(self.notes_file)), "마지막으로 남겨 둔 사본으로 되돌렸어요."
            _copy(_copy_of(self.notes_file), self.notes_file)
        except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError):
            notes, end = [], "읽지 못한 파일은 장면 폴더에 따로 남겨 두었어요."
        self.trouble = f"{self.trouble}\n직접 그린 그림의 기록이 망가져 있어요. {end}".strip()
        return notes

    def load_result(self) -> Result | None:
        """저장한 작전판. 파일이 망가졌으면 사본으로 되돌리고, 망가진 것도 남겨 둔다."""
        self.trouble = ""
        files = self.result_file, self.players_file
        if not any(f.exists() or _copy_of(f).exists() for f in files):
            return None
        r = self._read_result(*files)
        if r is not None:
            for f in files:
                _keep_copy(f)
            return r
        for use in ((files[0], _copy_of(files[1])), (_copy_of(files[0]), files[1]), tuple(map(_copy_of, files))):
            r = self._read_result(*use) if all(f.exists() for f in use) else None
            if r is None:
                continue
            for f, good in zip(files, use):
                if good != f:
                    _set_aside(f)
                    _copy(good, f)
            self.trouble = ("선수 기록 파일이 망가져, 마지막으로 남겨 둔 사본으로 되돌렸어요. 최근에 고친 번호나 이름은 다시 확인해 주세요."
                            if use[1] != files[1] else "작전판 파일이 망가져 사본으로 되돌렸어요. 고친 번호와 이름은 그대로예요.")
            return r
        if files[1].exists():  # 다시 만들 때 고친 내용 위에 덮어쓰지 않게 옮겨 둔다
            self.trouble = "작전판 기록을 읽지 못했어요. 작전판을 다시 만들어 주세요. 읽지 못한 기록은 장면 폴더에 따로 남겨 두었어요."
        for f in files:
            _set_aside(f)
        return None

    @staticmethod
    def _read_result(result_file: Path, players_file: Path) -> Result | None:
        try:
            d = json.loads(result_file.read_text(encoding="utf-8"))
            fixed = json.loads(players_file.read_text(encoding="utf-8")) if players_file.exists() else d
            tracks = [Track(t["id"], np.array(t["frames"]), np.array(t["xy"]), np.array(t["seen"], bool),
                            np.array(t["height"], float), t["team"],
                            np.array([np.nan if v is None else v for v in t["feat"]]),
                            t.get("name", ""), t.get("keeper", False)) for t in fixed["tracks"]]
            if "teams" in fixed:
                placed = [Placed(**{**p, "keys": {int(k): tuple(v) for k, v in p["keys"].items()}}) for p in fixed["placed"]]
                squad = Squad(tracks, placed, [Team(**t) for t in fixed["teams"]], fixed["first_left"], fixed["edited"])
            else:  # 1단계에서 만든 장면
                squad = Squad(tracks, first_left=guess_first_left(tracks))
            return Result([Camera(*c) for c in d["cams"]], np.array(d["doubt"]), Pitch(**d["pitch"]), d["error"],
                          squad, [tuple(c) for c in d["colors"]])
        except (AttributeError, FileNotFoundError, IndexError, KeyError, TypeError, ValueError):
            logging.warning("작전판 기록을 읽지 못함: %s", players_file, exc_info=True)
            return None


def _write(path: Path, data) -> None:
    text = json.dumps(data, ensure_ascii=False)

    def put(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())  # 갑자기 꺼져도 빈 파일이 남지 않게

    _swap_in(path, put)


def _swap_in(path: Path, put) -> None:
    """옆에 다 쓴 뒤에 바꿔 끼운다. 백신 등이 잠깐 붙잡고 있으면 조금 기다렸다 다시 한다."""
    tmp = path.with_suffix(".tmp")
    try:
        put(tmp)
        for wait in (0.05, 0.15, 0.3, None):
            try:
                return tmp.replace(path)
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _copy_of(path: Path) -> Path:
    return path.with_suffix(".사본.json")


def _copy(src: Path, dest: Path) -> None:
    _swap_in(dest, lambda tmp: shutil.copyfile(src, tmp))


def _keep_copy(path: Path) -> None:
    """잘 열린 기록의 사본을 남긴다. 사본을 못 남겨도 여는 데는 지장이 없다."""
    try:
        if path.exists():
            _copy(path, _copy_of(path))
    except OSError:
        logging.warning("사본을 남기지 못함: %s", path, exc_info=True)


def _set_aside(path: Path) -> None:
    """읽지 못한 파일을 지우지 않고 이름만 바꿔 남겨 둔다. 앞서 남긴 것도 덮어쓰지 않는다."""
    if not path.exists():
        return
    n = 1
    while (to := path.with_suffix(f".읽지못함{n if n > 1 else ''}.json")).exists():
        n += 1
    path.replace(to)


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.locked = 0  # 다른 프로그램이 쓰고 있어 읽지 못한 장면 수

    def new_folder(self) -> Path:
        d = self.root / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
        d.mkdir()
        return d

    def scenes(self) -> list[Scene]:
        out, self.locked = [], 0
        for d in sorted(self.root.iterdir(), reverse=True):
            try:
                if (d / "scene.json").exists() and (d / "clip.mp4").exists():
                    out.append(Scene.load(d))
            except (FileNotFoundError, ValueError, TypeError, KeyError):
                continue
            except OSError:  # 이 장면만 빼고 나머지는 보여준다
                logging.warning("장면을 읽지 못함: %s", d, exc_info=True)
                self.locked += 1
        return out

    def delete(self, folder: Path) -> None:
        folder = Path(folder)
        if folder.resolve().parent != self.root.resolve():
            raise ValueError("장면 폴더가 아니에요.")
        shutil.rmtree(folder)
