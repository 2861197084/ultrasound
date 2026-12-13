"""实验实际配置与代码、环境指纹；不生成汇总报告。"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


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
    return dict(config=config, command=[sys.executable, *sys.orig_argv[1:]], working_directory=str(Path.cwd()),
        launch_environment={key: os.environ[key] for key in
            ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE") if key in os.environ},
        python=sys.version, platform=platform.platform(),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={name: sha256(ROOT / name) for name in files},
        packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})


def save_run(run, info):
    """保存可核对的源码快照；本项目可能尚未提交，Git 基线不足以确定代码。"""
    for relative, expected in info["source_sha256"].items():
        content = (ROOT / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Source changed during run setup: {relative}')
        destination = Path(run) / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    write_json(Path(run) / "run.json", info)
