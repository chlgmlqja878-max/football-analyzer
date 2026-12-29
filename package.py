"""동료에게 보낼 압축 파일 만들기: 실행기 + 그림 설명서 + 사용한 프로그램들의 라이선스. (build.py와 Mac 자동 제작이 사용)"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ROOT, NAME = Path(__file__).parent, "축구 전술 분석기"
WIN = sys.platform == "win32"
BUILD_ONLY = {"altgraph", "colorama", "iniconfig", "packaging", "pefile", "pip", "pluggy", "pygments", "pytest", "pytest-qt",
              "pywin32-ctypes", "macholib", "mutagen", "openvino-telemetry", "pyinstaller-hooks-contrib",
              "setuptools", "onnxruntime" if WIN else "openvino"}
INTRO = f"""{NAME}에 들어 있는 다른 프로그램들과 이용 조건

이 프로그램은 아래의 공개 프로그램들을 고치지 않고 함께 담은 것입니다. 저작권은 각 만든 이에게 있습니다.

- 선수 찾기 AI: RF-DETR small (Roboflow), Apache License 2.0
  받은 곳: https://huggingface.co/onnx-community/rfdetr_small-ONNX (Windows용은 숫자 정밀도를 반으로 줄여 저장함)
- FFmpeg 실행 파일(imageio_ffmpeg): GNU GPL v3 이상. 별도의 프로그램으로 실행함
  원본 코드: https://ffmpeg.org/download.html · 받은 곳: https://github.com/imageio/imageio-binaries
- 영상 읽기 부품 PyAV: BSD 3-Clause. 함께 들어 있는 FFmpeg 라이브러리(av.libs 폴더)에는 아래 부품이 이어져 있음
  x264: GNU GPL v2 이상. 원본 코드: https://code.videolan.org/videolan/x264
  x265: GNU GPL v2 이상. 원본 코드: https://bitbucket.org/multicoreware/x265_git
  이 두 부품 때문에 av.libs의 FFmpeg는 GNU GPL 조건을 따름. 제작 방법과 원본: https://github.com/PyAV-Org/pyav-ffmpeg
  그 밖에 dav1d, SVT-AV1, libvpx, libvmaf, libwebp, Opus(BSD 계열), libvpl, HarfBuzz(MIT), FreeType(FreeType License),
  FriBidi, libiconv(GNU LGPL), libunibreak, zlib(zlib License), GCC 실행 부품(GPL v3와 예외 조항), winpthreads(MIT)
  GNU GPL v2와 v3 전문은 이 파일의 맨 끝에 있음
- Qt / PySide6: GNU LGPL v3. 원본 코드: https://download.qt.io/official_releases/QtForPython/
  _internal(Mac은 앱 안의 Frameworks) 폴더의 Qt 파일을 바꿔 넣을 수 있음
- Deno: MIT License, https://github.com/denoland/deno
- 글꼴 Pretendard JP: SIL Open Font License 1.1, © Kil Hyung-jin. https://openfontlicense.org · https://github.com/orioncactus/pretendard
- 글꼴 페이퍼로지(Paperlogy): SIL Open Font License 1.1, Copyright 2024 The PAPERLOGY Authors. https://freesentation.blog/paperlogyfont
  이용 조건 전문은 이 파일의 뒤쪽에 있음
- Python: PSF License, https://docs.python.org/3/license.html
"""


def licenses() -> str:
    out = [INTRO]
    for d in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = d.metadata["Name"]
        if name.lower().replace("_", "-") in BUILD_ONLY:
            continue
        kind = d.metadata.get("License-Expression") or next(
            (c.split("::")[-1].strip() for c in d.metadata.get_all("Classifier") or [] if c.startswith("License ::")), "") or \
            (d.metadata.get("License") or "").strip().split("\n")[0][:80]
        out.append(f"\n{'=' * 78}\n{name} {d.version}  ({kind or '아래 내용 참고'})\n{'=' * 78}")
        for f in d.files or []:
            if re.search(r"(^|/)(licen[sc]e|copying|notice)[^/]*$", str(f), re.I) and not str(f).endswith(".py"):
                try:
                    out.append(Path(f.locate()).read_text(encoding="utf-8", errors="replace").strip())
                except OSError:
                    pass
    for name, title in (("OFL-Paperlogy", "글꼴 페이퍼로지의 SIL Open Font License 1.1"), ("GPL-2.0", "GNU General Public License (GPL-2.0)"),
                        ("GPL-3.0", "GNU General Public License (GPL-3.0)")):
        out.append(f"\n{'=' * 78}\n{title} 전문\n{'=' * 78}\n"
                   + (ROOT / "assets" / "licenses" / f"{name}.txt").read_text(encoding="utf-8").strip())
    return "\n".join(out)


def main(app: Path | None = None) -> Path:
    app = app or ROOT / "dist" / (NAME if WIN else f"{NAME}.app")
    if not app.exists():
        sys.exit(f"먼저 실행기를 만들어 주세요: {app}")
    dest = ROOT / "dist" / ("축구전술분석기_Windows.zip" if WIN else "축구전술분석기_Mac_시험판.zip")
    print("동료에게 보낼 압축 파일을 만드는 중이에요.", flush=True)
    dest.unlink(missing_ok=True)
    guide = ROOT / "assets" / ("guide_windows.pdf" if WIN else "guide_mac.pdf")
    if WIN:
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(guide, "처음 켜는 방법.pdf")
            z.writestr("라이선스.txt", licenses())
            for f in sorted(app.rglob("*")):
                if f.is_file():
                    z.write(f, Path(NAME) / f.relative_to(app))
    else:  # 실행 권한과 바로가기, 서명을 그대로 담으려면 Mac의 ditto를 써야 한다
        box = ROOT / "dist" / "축구전술분석기"
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir()
        subprocess.run(["ditto", str(app), str(box / app.name)], check=True)
        shutil.copy(guide, box / "처음 켜는 방법.pdf")
        (box / "라이선스.txt").write_text(licenses(), encoding="utf-8")
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(box), str(dest)], check=True)
        shutil.rmtree(box)
    print(f"완성: {dest}  ({dest.stat().st_size / 1e6:.0f}MB)")
    return dest


if __name__ == "__main__":
    main()
