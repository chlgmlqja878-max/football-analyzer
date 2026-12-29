import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from core import updater


def wheel(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return b.getvalue()


@pytest.fixture
def shop(monkeypatch, tmp_path):
    """가짜 저장소. 인터넷을 쓰지 않는다."""
    monkeypatch.setenv("FA_PARTS", str(tmp_path / "부품"))
    monkeypatch.setattr(updater, "_bundled", "2026.1.1")
    web = {}

    def put(version, code="__version__='x'", ejs="0.9.0", spoil=False, extra=None):
        for name, v, files in (("yt-dlp", version, {"yt_dlp/__init__.py": code, **(extra or {})}),
                               ("yt-dlp-ejs", ejs, {"yt_dlp_ejs/__init__.py": ""})):
            data = wheel(files)
            url = f"{updater.FILES}{name}-{v}-py3-none-any.whl"
            web[url] = data + b"!" if spoil else data
            info = {"info": {"version": v, "requires_dist": [f'yt-dlp-ejs=={ejs}; extra == "default"']},
                    "urls": [{"filename": url.rsplit("/", 1)[1], "url": url, "size": len(data),
                              "digests": {"sha256": hashlib.sha256(data).hexdigest()}}]}
            web[updater.INDEX.format(name if name == "yt-dlp" else f"{name}/{v}")] = json.dumps(info).encode()

    monkeypatch.setattr(updater, "_get", lambda url, limit: web[url])
    return put


def test_newer_version_is_installed_once(shop):
    shop("2026.1.1")
    assert updater.check() is None
    shop("2026.10.2")
    found = updater.check()
    assert found["version"] == "2026.10.2" and len(found["files"]) == 2
    assert updater.install(found) == "2026.10.2"
    assert updater.current() == "2026.10.2" and updater.check() is None
    assert (updater.newest()[1] / "yt_dlp_ejs" / "__init__.py").exists()


def test_bundled_wins_when_program_is_newer(shop, monkeypatch):
    shop("2026.2.1")
    updater.install(updater.check())
    monkeypatch.setattr(updater, "_bundled", "2026.3.1")
    assert updater.newest() is None and updater.current() == "2026.3.1"


@pytest.mark.parametrize("bad", [{"spoil": True}, {"extra": {"../밖.py": "x"}}, {"extra": {"C:/밖.py": "x"}}])
def test_changed_or_strange_files_are_refused(shop, bad):
    shop("2026.5.1", **bad)
    with pytest.raises(updater.UpdateError):
        updater.install(updater.check())
    assert updater.newest() is None and list(updater.parts_dir().iterdir()) == []


@pytest.mark.parametrize("code, used", [("__version__='새것'", True), ("raise RuntimeError('고장')", False)])
def test_broken_update_falls_back(tmp_path, code, used):
    d = tmp_path / "yt-dlp-9999.1.1"
    for name, text in (("yt_dlp", code), ("yt_dlp_ejs", "")):
        (d / name).mkdir(parents=True)
        (d / name / "__init__.py").write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, "-X", "utf8", "-c", "from core import updater; print(updater.load().__file__)"], text=True,
                         capture_output=True, encoding="utf-8", cwd=Path(__file__).parents[1],
                         env={**__import__("os").environ, "FA_PARTS": str(tmp_path)})
    assert ("9999.1.1" in out.stdout) == used and "yt_dlp" in out.stdout, out.stderr
