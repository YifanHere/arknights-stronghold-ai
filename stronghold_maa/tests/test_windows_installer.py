"""Regression tests for the portable-to-installer handoff. No compiler or installation needed."""
from __future__ import annotations

import importlib
import stat
import zipfile
from pathlib import Path

import pytest


@pytest.fixture()
def installer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("scripts.build_windows_installer")


def test_installer_uses_the_full_release_and_keeps_empty_dirs(installer, tmp_path):
    prefix = installer.portable.FULL_EXPERIENCE_DIR
    assert prefix == f"StrongholdAI-V{installer.VERSION}-FullExperience-Portable"
    with zipfile.ZipFile(tmp_path / "release.zip", "w") as zf:
        for name in installer.REQUIRED:
            zf.writestr(f"{prefix}/{name}", b"")
        zf.writestr(f"{prefix}/stronghold_maa/presets/", b"")
        zf.writestr(f"{prefix}/stronghold_maa/debug/", b"")
        files, folders = installer.payload_paths(zf)
    assert set(files) == installer.REQUIRED
    assert {"stronghold_maa/presets", "stronghold_maa/debug", "stronghold_maa/ui"} <= set(folders)
    assert folders.index("stronghold_maa/ui") < folders.index("stronghold_maa/ui/assets")


@pytest.mark.parametrize("extra", [
    "../outside", "/absolute", "payload/../other", "x\\y", "foo:bar", "CON.bat", 'x".exe',
    "x\nFile", "path//file", "test. ", "$TEMP", "license", "stronghold_maa/packet_sidecar/dist/sidecar.cjs",
    "stronghold_maa/ui", "Uninstall.exe", "stronghold.ico", "link",
])
def test_installer_rejects_invalid_release_names(installer, tmp_path, extra):
    prefix = installer.portable.FULL_EXPERIENCE_DIR
    with zipfile.ZipFile(tmp_path / "release.zip", "w") as zf:
        for name in installer.REQUIRED:
            zf.writestr(f"{prefix}/{name}", b"")
        entry = zipfile.ZipInfo(f"{prefix}/{extra}")
        if extra == "link":
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(entry, b"")
        with pytest.raises(ValueError):
            installer.payload_paths(zf)


def test_installer_payload_must_be_complete(installer, tmp_path):
    with zipfile.ZipFile(tmp_path / "release.zip", "w") as zf:
        with pytest.raises(ValueError, match="Missing portable files"):
            installer.payload_paths(zf)
