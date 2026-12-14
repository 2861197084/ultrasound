"""可复用的设备与种子设置、参数分组和学习率调度。"""

from __future__ import annotations

import math
import random

import numpy as np
import torch


class ValidationSchedule:
    """逐更新 warmup，之后只由验证 EPE 降学习率和判断停滞。"""

    def __init__(self, optimizer, warmup_steps, settings):
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_epoch = 0
        self.stagnant_epochs = 0
        self.min_epochs = settings["min_epochs"]
        self.stop_patience = settings["stop_patience"]
        if (
            self.warmup_steps < 0
            or self.min_epochs < 1
            or self.stop_patience < 1
            or settings["reduce_patience"] < 1
            or not 0 < settings["factor"] < 1
            or not math.isfinite(settings["min_delta_mm"])
            or settings["min_delta_mm"] <= 0
            or len(settings["min_lrs"]) != len(self.base_lrs)
            or any(not 0 < lower <= upper for lower, upper in zip(settings["min_lrs"], self.base_lrs))
        ):
            raise ValueError("Invalid validation-driven learning-rate settings")
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=settings["factor"],
            patience=settings["reduce_patience"] - 1,
            threshold=settings["min_delta_mm"],
            threshold_mode="abs",
            min_lr=settings["min_lrs"],
        )
        if self.warmup_steps:
            for group, base in zip(optimizer.param_groups, self.base_lrs):
                group["lr"] = base / self.warmup_steps

    def step(self):
        self.last_epoch += 1
        if self.last_epoch <= self.warmup_steps:
            for group, base in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base * min(1.0, (self.last_epoch + 1) / max(1, self.warmup_steps))

    def validate(self, score, epoch):
        if not math.isfinite(score):
            raise FloatingPointError("Validation EPE must be finite")
        meaningful = self.plateau.is_better(score, self.plateau.best)
        self.stagnant_epochs = 0 if meaningful else self.stagnant_epochs + 1
        before = [group["lr"] for group in self.optimizer.param_groups]
        self.plateau.step(score)
        after = [group["lr"] for group in self.optimizer.param_groups]
        return dict(
            meaningful_improvement=meaningful,
            stagnant_epochs=self.stagnant_epochs,
            learning_rate_reduced=after != before,
            next_learning_rates=after,
            stop=epoch >= self.min_epochs and self.stagnant_epochs >= self.stop_patience,
        )

    def state_dict(self):
        return dict(
            last_epoch=self.last_epoch,
            stagnant_epochs=self.stagnant_epochs,
            plateau=self.plateau.state_dict(),
        )

    def load_state_dict(self, state):
        self.last_epoch = state["last_epoch"]
        self.stagnant_epochs = state["stagnant_epochs"]
        self.plateau.load_state_dict(state["plateau"])


def learning_rate_multiplier(step, warmup, steps):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


def setup_training(cfg, args):
    """初始化随机状态后才允许构造模型，保持不同训练阶段的共同起点一致。"""
    device = torch.device(args.device)
    if args.gpu_memory_fraction is not None:
        if device.type != "cuda" or not 0 < args.gpu_memory_fraction <= 1:
            raise ValueError("Memory fraction requires CUDA and a value in (0,1]")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    torch.set_num_threads(cfg["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def motion_optimizer(model, cfg):
    lora, head, temporal = [], [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = (
                lora
                if name.startswith("backbone.")
                else temporal
                if name.startswith("temporal.") and "temporal_learning_rate" in cfg
                else head
            )
            group.append(parameter)
    groups = [
        dict(params=lora, lr=cfg["lora_learning_rate"]),
        dict(params=head, lr=cfg["head_learning_rate"]),
    ]
    if temporal:
        groups.append(dict(params=temporal, lr=cfg["temporal_learning_rate"]))
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def motion_schedule(optimizer, cfg, steps, warmup):
    if cfg.get("learning_rate_schedule", "cosine") == "validation_plateau":
        return ValidationSchedule(optimizer, warmup, cfg["validation_schedule"])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, warmup, steps)
    )
