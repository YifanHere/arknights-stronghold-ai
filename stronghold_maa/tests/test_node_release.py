"""Offline checks for a release with an app-local Node runtime."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import zipfile

import pytest


@pytest.fixture()
def component(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("scripts.release_node")


def test_configured_and_bundled_node_precede_system_path(monkeypatch, tmp_path):
    from agent import packet_bridge as bridge

    configured, env, bundled = (tmp_path / name for name in ("custom.exe", "env.exe", "内置 node.exe"))
    for f in (configured, env, bundled):
        f.touch()
    monkeypatch.setattr(bridge, "BUNDLED_NODE", bundled)
    monkeypatch.setenv("STRONGHOLD_NODE_PATH", str(env))
    monkeypatch.setattr(bridge.shutil, "which", lambda *_: pytest.fail("searched system PATH"))
    assert bridge.find_node_executable(str(configured)) == str(configured)
    assert bridge.find_node_executable() == str(env)
    monkeypatch.delenv("STRONGHOLD_NODE_PATH")
    assert bridge.find_node_executable() == str(bundled)
    for name in ("dist/sidecar.cjs", "bin/ak-cap.exe", "data/chess-id-map.zh_CN.json"):
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *a, **kw: pytest.fail("probe spawned Node"))
    status = bridge.probe_node_sidecar(sidecar_dir=tmp_path, ref_root=tmp_path)
    assert status["available"] and "内置" in status["message"]


def test_bounty_names_and_duration_come_from_existing_tables(tmp_path, component):
    effects = tmp_path / "models/alphaark/data/effects.json"
    names = tmp_path / "data/stronghold_proto/enemy-names.zh_CN.json"
    for p in (effects, names):
        p.parent.mkdir(parents=True)
    effects.write_text(json.dumps({
        "a": {"effectType": "ENEMY_GAIN", "name": "悬赏", "desc": "两场", "params": {"enemy_id": "x", "coin": 2}},
        "b": {"effectType": "BUFF_GAIN", "name": "支援", "desc": "增加"},
        "c": {"effectType": "EQUIP"},
    }), encoding="utf-8")
    names.write_text(json.dumps({"x": "目标"}), encoding="utf-8")
    assert component.effect_table(tmp_path) == {
        "a": {"n": "悬赏", "d": "两场", "t": "ENEMY_GAIN", "e": "x", "en": "目标", "coin": 2},
        "b": {"n": "支援", "d": "增加", "t": "BUFF_GAIN"},
    }


@pytest.mark.parametrize("extra", ["data/record.json", "data/versions.json", "private.pcapng", "node_modules/x.js"])
def test_public_package_rejects_local_files(tmp_path, component, extra):
    with zipfile.ZipFile(tmp_path / "test.zip", "w") as zf:
        with pytest.raises(ValueError, match="non-release"):
            component.check_packaged_node(zf, "", [*component.NODE_FILES, component.SIDECAR + extra])


def test_bad_runtime_stops_before_build(tmp_path, component):
    (tmp_path / (component.NODE + ".zip")).write_bytes(b"not a node distribution")
    with pytest.raises(ValueError, match="pinned"):
        component.stage_node(tmp_path, tmp_path / "stage", tmp_path)
    assert not (tmp_path / "stage").exists()


def test_installer_rejects_unverified_runtime(tmp_path, component):
    with zipfile.ZipFile(tmp_path / "test.zip", "w") as zf:
        zf.writestr("runtime/node/node.exe", b"not the official binary")
        with pytest.raises(ValueError, match="Unexpected Node.js runtime"):
            component.check_packaged_node(zf, "", list(component.NODE_FILES))


@pytest.mark.parametrize("flags", [[], ["--full-experience", "--local-node", "--out-zip", "trial.zip"]])
def test_release_is_exclusive_to_public_full_edition(flags, component):
    portable = importlib.import_module("scripts.build_portable_release")
    with pytest.raises(SystemExit) as err:
        portable.main(["--node-release", "inputs", *flags])
    assert err.value.code == 2
