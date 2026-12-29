"""실행기 점검용 가짜 영상(6초): 무늬가 천천히 움직이는 화면에 사람 모양 셋과 삐 소리. 실제 경기 영상은 쓰지 않는다."""
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from tests.test_model import picture


def main(path):
    noise = np.random.default_rng(0).integers(0, 60, (120, 240, 3), np.uint8)
    wide = cv2.add(cv2.resize(picture(), (2400, 1350)), cv2.resize(noise, (2400, 1350), interpolation=cv2.INTER_CUBIC))
    with av.open(path, "w") as c:
        v = c.add_stream("libx264", rate=30)
        v.width, v.height, v.pix_fmt = 1920, 1080, "yuv420p"
        a = c.add_stream("aac", rate=44100, layout="mono")
        for i in range(180):
            x = i * 2
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(wide[100:1180, x:x + 1920]), format="bgr24")))
        c.mux(v.encode())
        t = np.arange(6 * 44100)
        f = av.AudioFrame.from_ndarray((np.sin(t / 44100 * 2 * np.pi * 440) * 8000).astype(np.int16)[None], format="s16", layout="mono")
        f.rate, f.pts = 44100, 0
        for g in av.AudioResampler(format="fltp", layout="mono", rate=44100).resample(f):
            c.mux(a.encode(g))
        c.mux(a.encode())


if __name__ == "__main__":
    main(sys.argv[1])
