"""训练任务的原子快照和恢复检查。各阶段独立管理采样器与选模条件。"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from maskecho.utils.experiment import save_run, verify_snapshot


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def open_training_run(run, info, resume):
    """核对实验身份后再恢复。可选字段在前后两次运行中也必须一致。"""
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
        save_run(run, info)
        return
    previous = json.loads((run / "run.json").read_text())
    for key in (
        "config",
        "source_sha256",
        "data_fingerprint",
        "manifest_sha256",
        "training_file_sha256",
        "backbone_sha256",
        "backbone_source_sha256",
        "initial_parameter_sha256",
    ):
        if info[key] != previous[key]:
            raise ValueError(f"Resume mismatch: {key}")
    for key in (
        "source_sampling",
        "audited_target_fingerprint",
        "validation",
        "validation_reference_sha256",
        "initialization",
        "pretrained_initialization",
        "phase_indices_sha256",
        "paired_teacher_sha256",
    ):
        if info.get(key) != previous.get(key):
            raise ValueError(f"Resume mismatch: {key}")
    verify_snapshot(run, previous)


@dataclass
class TrainingCheckpoint:
    """保存训练进度所对应的模型、优化器和所有随机流，不改变已选权重的文件格式。"""

    run: Path
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: object
    rng: np.random.Generator
    device: torch.device

    def save(self, weights, state, history, **extra):
        payload = dict(
            **weights,
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            progress=state,
            history=history,
            sample_rng=self.rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            **extra,
        )
        atomic_checkpoint(self.run / "last.pt", payload)

    def restore(self):
        saved = torch.load(self.run / "last.pt", map_location="cpu", weights_only=False)
        self.model.load_trainable_state(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        if self.scheduler.last_epoch != saved["progress"]["global_step"]:
            raise ValueError("Scheduler progress does not match checkpoint")
        torch.set_rng_state(saved["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        self.rng.bit_generator.state = saved["sample_rng"]
        return saved

    def restore_history(self, history):
        # 中断可能发生在日志追加后、last.pt 替换前。只保留持久化的更新。
        (self.run / "history.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in history)
        )

    def record(self, row, history, *, echo):
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        history.append(row)
        with (self.run / "history.jsonl").open("a") as handle:
            handle.write(line + "\n")
        if echo:
            print(line, flush=True)
