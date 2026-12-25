"""Build the optional public Node backend from pinned inputs, never a local trial."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


REFERENCE = "63375f884d2e2caddcffd923b1934e25c8174cbe"  # c-x-b/arknights-live v0.2.8
NODE = "node-v24.24.0-win-x64"
NODE_ZIP_SHA256 = "97cde0e6f2bfc44422cdb37ea507ca06f257b8bd70852ee532d44684e46561fc"
NODE_EXE_SHA256 = "48d1892809ac34d21aed7b21b3fbf6d6a4273b34a6637215e02f2d8fcefcb38e"
NODE_LICENSE_SHA256 = "64baf6633cdbe45fcb8c0cabcb9c278b325b1ff1f828b51481d4e4e2b4c8c7c6"
TABLES = ("char-names.zh_CN", "chess-id-map.zh_CN", "covenants.zh_CN", "enemy-names.zh_CN",
          "item-effects", "skill-info.zh_CN")
SIDECAR = "stronghold_maa/packet_sidecar/"
PROJECT_FILES = ("package.json", "package-lock.json", "build.cjs", "src/core.ts", "src/index.ts",
                 "LICENSE", "NOTICE.md", "README.md", "tests/lifecycle.test.cjs", "tests/cleanup.test.cjs")
REF_FILES = ("LICENSE", "ASSETS.md", "package.json", "scripts/build-capturer.js",
             "native/ak-cap/ak-cap.c", "native/ak-cap/ak-cap.rc", "native/ak-cap/ak-cap.manifest")
NODE_FILES = {
    "runtime/node/node.exe", "runtime/node/LICENSE",
    *(SIDECAR + name for name in ("README.md", "NOTICE.md", "LICENSE", "sidecar-source.zip",
                                 "bin/ak-cap.exe", "dist/sidecar.cjs", "data/effect-info.zh_CN.json")),
    *(SIDECAR + "data/" + name + ".json" for name in TABLES),
}


def effect_table(maa: Path) -> dict:
    """Translate only the active game tables already present in the full package."""
    effects = json.loads((maa / "models/alphaark/data/effects.json").read_text("utf-8-sig"))
    enemies = json.loads((maa / "data/stronghold_proto/enemy-names.zh_CN.json").read_text("utf-8-sig"))
    result = {}
    for key, source in effects.items():
        if source["effectType"] not in {"ENEMY_GAIN", "BUFF_GAIN"}:
            continue
        item = {"n": source["name"], "d": source["desc"], "t": source["effectType"]}
        params = source.get("params") or {}
        if source["effectType"] == "ENEMY_GAIN":
            enemy = params["enemy_id"]
            item.update(e=enemy, en=enemies[enemy])
        if params.get("coin") is not None:
            item["coin"] = params["coin"]
        result[key] = item
    if not result:
        raise ValueError("Missing effect mappings")
    return result


def _source_tree(repo: Path, ref: Path, work: Path, archive: Path) -> None:
    # Read the exact commit, even when a developer has other local changes, binaries or captures.
    payload = subprocess.check_output([
        "git", "--no-replace-objects", "-C", str(ref), "archive", "--format=zip", REFERENCE, "--",
        *REF_FILES, "src/engine", "src/live",
    ])
    sources = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        if zf.comment.decode("ascii") != REFERENCE:
            raise ValueError("Unexpected upstream revision")
        for name in zf.namelist():
            if name in REF_FILES or (name.startswith(("src/engine/", "src/live/")) and name.endswith(".ts")):
                sources["arknights-live/" + name] = zf.read(name)
    for name in PROJECT_FILES:
        sources["packet_sidecar/" + name] = (repo / SIDECAR / name).read_bytes()
    with zipfile.ZipFile(archive, "x") as zf:
        for name, data in sorted(sources.items()):
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            zf.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)


def stage_node(repo: Path, stage: Path, inputs: Path) -> None:
    runtime = stage / "runtime/node"
    sidecar = stage / SIDECAR
    node = runtime / "node.exe"
    upstream = inputs / "arknights-live"
    package = inputs / (NODE + ".zip")
    with package.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != NODE_ZIP_SHA256:
            raise ValueError("Node.js archive does not match the pinned Windows x64 distribution")
        runtime.mkdir(parents=True)
        with zipfile.ZipFile(f) as zf:
            for file in ("node.exe", "LICENSE"):
                (runtime / file).write_bytes(zf.read(NODE + "/" + file))

    sidecar.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="node-build-") as temp:
        work = Path(temp)
        _source_tree(repo, upstream, work, sidecar / "sidecar-source.zip")
        src, ref = work / "packet_sidecar", work / "arknights-live"
        env = {k: v for k, v in os.environ.items() if k.upper() not in {"NODE_OPTIONS", "NODE_PATH", "AK_CC"}}
        env["STRONGHOLD_REF_ROOT"] = str(ref)
        npm = shutil.which("npm.cmd")
        if not npm:
            raise FileNotFoundError("Building the Node component requires npm.cmd")
        subprocess.run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=src, env=env, check=True)
        subprocess.run([node, "build.cjs"], cwd=src, env=env, check=True)
        subprocess.run([node, "scripts/build-capturer.js", "--force"], cwd=ref, env=env, check=True)
        for name in ("README.md", "NOTICE.md", "LICENSE", "dist/sidecar.cjs", "bin/ak-cap.exe"):
            dest = sidecar / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile((ref if name.startswith("bin/") else src) / name, dest)

    maa = stage / "stronghold_maa"
    data = sidecar / "data"
    data.mkdir()
    for name in TABLES:
        shutil.copyfile(maa / "data/stronghold_proto" / (name + ".json"), data / (name + ".json"))
    (data / "effect-info.zh_CN.json").write_text(
        json.dumps(effect_table(maa), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    subprocess.run([node, "dist/sidecar.cjs", "--self-check"], cwd=sidecar, env=env, check=True)
    subprocess.run([sidecar / "bin/ak-cap.exe", "--version"], cwd=sidecar, check=True)


def check_packaged_node(zf: zipfile.ZipFile, prefix: str, files: list[str]) -> None:
    """A local trial, extra files, or a partial runtime must never become a public installer."""
    present = {f for f in files if f.lower().startswith((SIDECAR, "runtime/node/"))}
    if not present:
        return
    if present != NODE_FILES:
        raise ValueError("Incomplete or non-release Node component")
    for name, expected in (("node.exe", NODE_EXE_SHA256), ("LICENSE", NODE_LICENSE_SHA256)):
        path = prefix + "runtime/node/" + name
        with zf.open(path) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected Node.js runtime or license")
    for name in TABLES:
        if (zf.read(prefix + SIDECAR + "data/" + name + ".json")
                != zf.read(prefix + "stronghold_maa/data/stronghold_proto/" + name + ".json")):
            raise ValueError(f"Node.js data disagrees with native backend: {name}")
    if any(not zf.getinfo(prefix + name).file_size for name in NODE_FILES):
        raise ValueError("Empty Node.js component")
    with zipfile.ZipFile(io.BytesIO(zf.read(prefix + SIDECAR + "sidecar-source.zip"))) as sources:
        required = {"arknights-live/" + f for f in REF_FILES}
        required.update("packet_sidecar/" + f for f in PROJECT_FILES)
        required.update(("arknights-live/src/engine/engine.ts", "arknights-live/src/live/capture.ts"))
        if not required.issubset(sources.namelist()) or any(not sources.getinfo(f).file_size for f in required):
            raise ValueError("Missing Node.js source file")
        for name in sources.namelist():
            if name not in required and not (name.startswith(("arknights-live/src/engine/", "arknights-live/src/live/"))
                                             and name.endswith(".ts") and ".." not in name):
                raise ValueError(f"Unexpected Node source file: {name}")
