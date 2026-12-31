# 실행기 제작 설정. build.bat이 사용한다. (Windows는 OpenVINO, Mac은 ONNX Runtime만 넣는다)
import os
import re
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

WIN = sys.platform == "win32"
NAME = "축구 전술 분석기"
VERSION = re.search(r'VERSION, DATE = "([^"]+)"', Path("core/version.py").read_text(encoding="utf-8"))[1]
models = Path(os.environ["FA_MODELS"])
ai = [models / "rfdetr_small.xml", models / "rfdetr_small.bin"] if WIN else [models / "rfdetr_small.onnx"]
datas = [(f"assets/{f}", "assets") for f in ("*.png", "PretendardJP-*.otf", "Paperlogy-*.ttf")] + [(str(f), "models") for f in ai]
datas += collect_data_files("yt_dlp_ejs") + copy_metadata("yt-dlp")  # 버전 정보: 부품 업데이트에서 비교
deno = shutil.which("deno", path=str(Path(sys.executable).parent)) or shutil.which("deno")
binaries = [(deno, "bin")]
if WIN:
    binaries += collect_dynamic_libs("openvino")

a = Analysis(["main.py"], pathex=["."], datas=datas, binaries=binaries,
             hiddenimports=["yt_dlp_ejs"] + ([] if WIN else ["onnxruntime"]),
             excludes=["openvino_telemetry", "tkinter", "pytest", "PIL", "mutagen", "matplotlib", "torch", "tensorflow",
                       "onnxruntime" if WIN else "openvino"])
# 쓰지 않는 큰 부품: NPU, 다른 AI 형식 읽기, 웹캠, 3D 그리기
drop = re.compile(r"_npu_|(tensorflow|pytorch|paddle|gguf|jax|onnx)\w*_frontend|videoio_ffmpeg|opengl32sw|Qt6(Pdf|Qml|Quick|Network|OpenGL|VirtualKeyboard)"
                  r"|openvino.*(\.lib|cache\.json)$|translations.*\.qm$", re.I)
a.binaries = [b for b in a.binaries if not drop.search(b[0])]
a.datas = [d for d in a.datas if not drop.search(d[0])]

# Mac은 앱 안의 실행 파일 이름이 한글이면 서명 도구(codesign)가 알아보지 못하고 꺼져 서명이 깨진다. 앱 이름은 한글 그대로
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name=NAME if WIN else "football-analyzer", console=False, upx=False,
          icon="assets/icon.ico" if WIN else "assets/icon.icns")
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
if not WIN:
    BUNDLE(coll, name=f"{NAME}.app", icon="assets/icon.icns", bundle_identifier="local.football.tactics", version=VERSION,
           info_plist={"CFBundleDisplayName": NAME, "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "15.0"})
