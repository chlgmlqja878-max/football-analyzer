"""유튜브 가져오기 부품(yt-dlp) 업데이트.

유튜브가 바뀌면 이 부품만 새로 받으면 되도록, 실행기 안의 것보다 새 버전이 있으면 그것을 먼저 쓴다.
공식 저장소(pypi.org)에서만 받고, 저장소가 알려준 지문(sha256)과 같을 때만 설치한다.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import os
import re
import shutil
import ssl
import sys
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path, PurePosixPath

INDEX = "https://pypi.org/pypi/{}/json"
FILES = "https://files.pythonhosted.org/"
NAMES = ("yt_dlp", "yt_dlp_ejs")


class UpdateError(ValueError):
    """사용자에게 그대로 보여줄 수 있는 쉬운 말의 오류."""


def _key(version: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", version))


def parts_dir() -> Path | None:
    return Path(os.environ["FA_PARTS"]) if os.environ.get("FA_PARTS") else None


def bundled() -> str:
    """실행기 안에 처음부터 들어 있던 버전"""
    global _bundled
    if _bundled is None:
        _bundled = metadata.version("yt-dlp")
    return _bundled


_bundled: str | None = None


def newest() -> tuple[str, Path] | None:
    """따로 받아 둔 것 중 실행기 안의 것보다 새로운 버전"""
    root = parts_dir()
    found = [(d.name.removeprefix("yt-dlp-"), d) for d in root.glob("yt-dlp-*") if d.is_dir()] if root and root.is_dir() else []
    found = [f for f in found if _key(f[0]) > _key(bundled())]
    return max(found, key=lambda f: _key(f[0]), default=None)


def current() -> str:
    n = newest()
    return n[0] if n else bundled()


def load():
    """yt_dlp를 불러온다. 새로 받은 것이 잘못되었으면 원래 것으로 돌아간다."""
    if "yt_dlp" not in sys.modules:
        new = newest()
        if new:
            sys.path.insert(0, str(new[1]))
            try:
                yt = importlib.import_module("yt_dlp")
                importlib.import_module("yt_dlp_ejs")
                if Path(yt.__file__).is_relative_to(new[1]):
                    return yt
                raise ImportError("새 부품 대신 다른 것이 불려 옴")
            except Exception:
                logging.warning("새 가져오기 부품을 쓰지 못해 원래 것을 씀", exc_info=True)
                sys.path.remove(str(new[1]))
                for name in [m for m in sys.modules if m.split(".")[0] in NAMES]:
                    del sys.modules[name]
                importlib.invalidate_caches()
    return importlib.import_module("yt_dlp")


def _get(url: str, limit: int) -> bytes:
    import certifi

    safe = ssl.create_default_context()
    safe.load_verify_locations(certifi.where())  # Mac 실행기에는 컴퓨터의 인증서 목록이 연결되어 있지 않다
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Python-urllib"}), timeout=20,
                                    context=safe) as r:
            data = r.read(limit + 1)
    except OSError as exc:
        raise UpdateError("새 버전을 확인하지 못했어요. 인터넷 연결을 확인하고 다시 해 주세요.") from exc
    if len(data) > limit:
        raise UpdateError("받을 파일이 예상보다 너무 커서 멈췄어요.")
    return data


def _wheel(info: dict) -> dict:
    for f in info["urls"]:
        if f["filename"].endswith("-none-any.whl") and f["url"].startswith(FILES):
            return {"name": f["filename"], "url": f["url"], "size": f["size"], "sha256": f["digests"]["sha256"]}
    raise UpdateError("이 컴퓨터에 맞는 새 버전을 찾지 못했어요.")


def check() -> dict | None:
    """새 버전이 있으면 {version, files, size}, 이미 최신이면 None"""
    try:
        info = json.loads(_get(INDEX.format("yt-dlp"), 20_000_000))
        version = info["info"]["version"]
        if _key(version) <= _key(current()):
            return None
        files = [_wheel(info)]
        ejs = next((m for r in info["info"]["requires_dist"] or [] if (m := re.match(r"yt-dlp-ejs==([\d.]+)", r))), None)
        if ejs:
            files.append(_wheel(json.loads(_get(INDEX.format(f"yt-dlp-ejs/{ejs[1]}"), 20_000_000))))
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise UpdateError("새 버전 정보를 읽지 못했어요. 잠시 뒤 다시 해 주세요.") from exc
    return {"version": version, "files": files, "size": sum(f["size"] for f in files)}


def install(found: dict) -> str:
    """받아서 확인하고 설치한다. 다음에 프로그램을 켤 때부터 쓴다."""
    if not re.fullmatch(r"\d+(\.\d+)*", found["version"]):
        raise UpdateError("새 버전 정보를 읽지 못했어요.")
    root = parts_dir()
    root.mkdir(parents=True, exist_ok=True)
    dest, tmp = root / f"yt-dlp-{found['version']}", root / "받는중"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for f in found["files"]:
            data = _get(f["url"], 30_000_000)
            if hashlib.sha256(data).hexdigest() != f["sha256"]:
                raise UpdateError("받은 파일이 원본과 달라 설치하지 않았어요. 다시 해 주세요.")
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in z.namelist():
                    p = PurePosixPath(n)
                    if p.is_absolute() or ".." in p.parts or ":" in n or "\\" in n:
                        raise UpdateError("받은 파일이 이상해 설치하지 않았어요.")
                z.extractall(tmp)
        shutil.rmtree(dest, ignore_errors=True)
        tmp.replace(dest)
    except zipfile.BadZipFile as exc:
        raise UpdateError("받은 파일이 망가져 있어요. 다시 해 주세요.") from exc
    except OSError as exc:
        raise UpdateError("새 부품을 저장하지 못했어요. 남은 공간을 확인해 주세요.") from exc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return found["version"]
