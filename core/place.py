"""장면을 저장할 폴더. 문서 폴더에 쓸 수 없으면 사용자가 고른 다른 폴더를 기억해 쓴다."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

NAME = "축구전술분석기"


def usable(root: Path) -> bool:
    """폴더를 만들고 파일을 써 볼 수 있는지"""
    try:
        log = Path(root) / "기록"
        log.mkdir(parents=True, exist_ok=True)
        probe = log / f"{uuid.uuid4().hex}.tmp"
        probe.write_text("확인", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def recall(note: Path) -> Path | None:
    """전에 고른 폴더. 없으면 None"""
    try:
        text = note.read_text(encoding="utf-8").strip()
        return Path(text) if text else None
    except (OSError, ValueError):
        return None


def remember(note: Path, root: Path) -> None:
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(str(root), encoding="utf-8")


def default(documents: str) -> Path:
    return Path(os.environ.get("FA_HOME") or Path(documents) / NAME)  # FA_HOME은 시험할 때만 쓴다
