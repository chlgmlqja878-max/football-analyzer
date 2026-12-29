import numpy as np
import pytest

from core import finder
from core.analysis import Cancelled
from core.highlights import Pick, meaning


def test_same_video_same_key(tmp_path):
    a = finder.field_key("https://youtu.be/abcDEF123_-?si=abc")
    assert a == finder.field_key("https://www.youtube.com/watch?v=abcDEF123_-&t=10") == finder.field_key("youtu.be/abcDEF123_-")
    p = tmp_path / "경기.mp4"
    p.write_bytes(b"1")
    one = finder.field_key(str(p))
    p.write_bytes(b"12")
    assert one != finder.field_key(str(p))  # 내용이 바뀐 파일은 다시 찾는다


@pytest.mark.parametrize("problem", [None, RuntimeError, Cancelled, KeyboardInterrupt])
def test_preview_is_always_removed(tmp_path, problem):
    try:
        with finder.Preview(tmp_path) as box:
            box.file.write_bytes(b"video")
            finder.clean(tmp_path)  # 쓰는 중인 것은 건드리지 않는다
            assert box.file.exists()
            if problem:
                raise problem
    except (problem or ()):
        pass
    assert list(tmp_path.iterdir()) == []


def test_leftover_is_removed_at_start(tmp_path):
    (tmp_path / "dead").mkdir()
    (tmp_path / "dead" / "all.mp4").write_bytes(b"video")
    finder.clean(tmp_path)
    finder.clean(tmp_path / "없는 폴더")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("problem", [RuntimeError, Cancelled])
def test_search_failure_leaves_no_video(tmp_path, monkeypatch, problem):
    def fake(link, dest, **_):
        dest.write_bytes(b"video")

    def broken(*_):
        raise problem

    monkeypatch.setattr(finder, "fetch_preview", fake)
    monkeypatch.setattr(finder, "scan", broken)
    with pytest.raises(problem):
        finder.search("https://youtu.be/abcDEF123_-", "제목", tmp_path / "f", tmp_path / "임시")
    assert list((tmp_path / "임시").iterdir()) == [] and not (tmp_path / "f" / "field.json").exists()


def test_loudness(monkeypatch):
    rng = np.random.default_rng(0)
    pcm = rng.normal(0, 100, (8000 * 60, 1))
    pcm[8000 * 30:8000 * 32] *= 40
    monkeypatch.setattr(finder, "load_sound", lambda *a, **k: pcm.astype(np.int16))
    got = finder.loudness("x", [10, 31, 50])
    assert got[1] > 0.8 and got[0] < 0.3 and got[2] < 0.3
    monkeypatch.setattr(finder, "load_sound", lambda *a, **k: None)
    assert finder.loudness("x", [1]) is None


def test_attack_and_defence_names():
    left, right = Pick("left", 10, 30, 1, 20), Pick("right", 100, 120, 1, 110, "right")
    turn = Pick("turn", 10, 25, 1, 20, "left")
    assert meaning(left, "left")[0] == "attack" and meaning(left, "right")[0] == "defend"
    assert meaning(right, "left", switch=60)[0] == "attack"  # 후반에는 방향이 반대
    assert meaning(turn, "left") == ("turn", "우리 팀 공격 쪽으로 빠른 전환")
