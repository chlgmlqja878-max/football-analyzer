"""Windows 실행기 제작(build.bat이 부른다).

다른 폴더(build/새실행기)에서 다 만들고 압축까지 끝낸 뒤에만 dist의 프로그램과 바꿔 끼운다.
켜져 있는 프로그램은 건드리지 않는다. 바꿔 끼우기만 다시 하려면: build.py --swap
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import package

ROOT = Path(__file__).parent
NEW, OLD, APP = ROOT / "build" / "새실행기" / package.NAME, ROOT / "build" / "옛실행기", ROOT / "dist" / package.NAME


def swap() -> bool:
    if not NEW.exists():
        sys.exit("바꿔 끼울 새 실행기가 없어요. build.bat으로 먼저 만들어 주세요.")
    shutil.rmtree(OLD, ignore_errors=True)
    if APP.exists():
        try:
            os.rename(APP, OLD)  # 켜져 있으면 여기서 막히고, 아무것도 바뀌지 않는다
        except OSError:
            print("축구 전술 분석기가 켜져 있어서 아직 바꾸지 않았어요. 끄고 나서 다시 해 주세요.", flush=True)
            return False
    try:
        os.rename(NEW, APP)
    except OSError:
        if OLD.exists():
            os.rename(OLD, APP)
        raise
    shutil.rmtree(OLD, ignore_errors=True)
    print(f"완성: {APP}", flush=True)
    return True


def main():
    if "--swap" not in sys.argv:
        shutil.rmtree(NEW.parent, ignore_errors=True)
        r = subprocess.run([sys.executable, "-m", "PyInstaller", "program.spec", "--noconfirm", "--log-level", "WARN",
                            "--distpath", str(NEW.parent)], cwd=ROOT)
        if r.returncode or not (NEW / "_internal" / "assets" / "PretendardJP-Regular.otf").exists():
            sys.exit("만들지 못했어요. 위 내용을 확인해 주세요.")
        package.main(NEW)
    sys.exit(0 if swap() else 2)


if __name__ == "__main__":
    main()
