"""实验环境、有效配置与可独立核验的源码快照。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def provenance(config, files):
    return dict(
        config=config,
        command=[sys.executable, *sys.orig_argv[1:]],
        working_directory=str(Path.cwd()),
        launch_environment={
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            )
            if key in os.environ
        },
        python=sys.version,
        platform=platform.platform(),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={name: sha256(ROOT / name) for name in files},
        packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    )


def _snapshot_file(run, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid source path: {name}")
    return Path(run) / "source" / relative


def save_run(run, info):
    """按包结构保存源码与实际配置，支持逐文件核验。"""
    for relative, expected in info["source_sha256"].items():
        destination = _snapshot_file(run, relative)
        content = (ROOT / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Source changed during run setup: {relative}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    write_json(Path(run) / "run.json", info)


def source_files():
    """收集全部子包及依赖清单，目录相对 MaskEcho 根保存。"""
    paths = sorted((ROOT / "maskecho").rglob("*.py"))
    if not paths:
        raise FileNotFoundError("MaskEcho source tree is empty")
    return [str(p.relative_to(ROOT)) for p in paths] + ["requirements-train.txt", "requirements-data.txt"]


def module_hashes(*objects):
    """缓存只依赖实际生成它的模块，文件移动时自动记录新的相对路径。"""
    import inspect

    files = {Path(inspect.getfile(obj)).resolve().relative_to(ROOT) for obj in objects}
    return {str(f): sha256(ROOT / f) for f in sorted(files)}


def verify_snapshot(run, previous, *, require_current=False):
    """先核对原始快照。需要逐文件一致的诊断只能用对应源码运行。"""
    sources = previous["source_sha256"]
    if not sources:
        raise ValueError("Missing source hashes")
    for name, expected in sources.items():
        if sha256(_snapshot_file(run, name)) != expected:
            raise ValueError(f"Frozen source hash mismatch: {name}")
    if require_current:
        current = {f: sha256(ROOT / f) for f in source_files()}
        if current != sources:
            raise ValueError("Diagnostic computation requires the training source snapshot")
