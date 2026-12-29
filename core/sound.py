"""영상 소리: 꺼내기, 멈춘 구간에 빈 소리 넣기, 컴퓨터에 원래 있는 기능으로 재생하기."""
from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


def load_sound(path, rate=44100, stereo=True) -> np.ndarray | None:
    """영상 첫 화면을 0초로 맞춘 소리 (표본 수, 채널). 소리가 없으면 None"""
    import av

    ch = 2 if stereo else 1
    parts = []
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        s, v = c.streams.audio[0], c.streams.video[0]
        zero = float((v.start_time or 0) * v.time_base)
        conv = av.AudioResampler(format="s16", layout="stereo" if stereo else "mono", rate=rate)
        first = None
        for f in c.decode(s):
            if first is None:
                first = (f.time or 0.0) - zero
            for g in conv.resample(f):
                parts.append(g.to_ndarray().reshape(-1, ch))
        for g in conv.resample(None):
            parts.append(g.to_ndarray().reshape(-1, ch))
    if not parts:
        return None
    pcm = np.concatenate(parts)
    at = round(first * rate)
    return pcm[-at:] if at < 0 else np.concatenate([np.zeros((at, ch), np.int16), pcm]) if at else pcm


def with_holds(pcm: np.ndarray, rate: int, holds: list[tuple[float, float]], total: float) -> np.ndarray:
    """holds: [(멈추는 시점(초), 멈추는 길이(초))]. 그동안 소리를 비우고 전체 길이를 total초로 맞춘다."""
    n = max(0, round((total - sum(d for _, d in holds)) * rate))
    pcm = np.concatenate([pcm[:n], np.zeros((n - len(pcm[:n]), pcm.shape[1]), np.int16)])
    out, last = [], 0
    for t, d in sorted(holds):
        cut = min(n, round(t * rate))
        out += [pcm[last:cut], np.zeros((round(d * rate), pcm.shape[1]), np.int16)]
        last = cut
    return np.concatenate([*out, pcm[last:]])


def write_wav(path, pcm: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(pcm).tobytes())


class Player:
    """고른 시점부터 소리를 낸다. 소리가 안 나도 화면 재생은 계속된다."""

    RATE = 32000

    def __init__(self):
        self.pcm, self._proc, self._file = None, None, None

    def load(self, path):
        return load_sound(path, self.RATE, stereo=False)

    def play(self, seconds: float) -> None:
        self.stop()
        if self.pcm is None:
            return
        part = self.pcm[round(seconds * self.RATE):]
        if len(part) < self.RATE // 20:
            return
        try:
            if self._file is None:
                self._file = Path(tempfile.mkdtemp(prefix="fa_")) / "sound.wav"
            write_wav(self._file, part, self.RATE)
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(str(self._file), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            else:
                self._proc = subprocess.Popen(["afplay", str(self._file)])
        except (OSError, RuntimeError) as exc:
            logging.warning("소리를 재생하지 못함: %s", exc)

    def stop(self) -> None:
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(None, 0)
            elif self._proc:
                self._proc.terminate()
                self._proc.wait()
                self._proc = None
        except (OSError, RuntimeError) as exc:
            logging.warning("소리를 멈추지 못함: %s", exc)

    def close(self) -> None:
        self.stop()
        self.pcm = None
        if self._file:
            self._file.unlink(missing_ok=True)
            try:
                self._file.parent.rmdir()
            except OSError:
                pass
            self._file = None
