"""冻结已训练的运动网络，只用同一训练折的二值心肌区域拟合位移融合系数。"""

from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from maskecho.data.datasets import SparseMaskDataset
from maskecho.geometry.calibration import observation_tensors
from maskecho.geometry.grid import displacement, observe_boundary
from maskecho.geometry.observations import sample_observations
from maskecho.models.fusion import FEATURES, fusion_basis
from maskecho.models.tracker import MaskEchoTracker
from maskecho.utils.config import parse_motion_fit
from maskecho.utils.experiment import ROOT, provenance, save_run, sha256, source_files, write_json
from maskecho.utils.progress import Progress


def mask_equations(texture, network, sample):
    """在纹理解处线性化边界距离，沿壁用相对弧长软约束。每个时相两项各占一半。"""
    obs = sample_observations(sample, include_arc=True)
    if len(obs) != len(texture) or any(o["status"] != "ok" or "wall_arc" not in o for o in obs):
        raise ValueError(f"Missing myocardial supervision: {sample['id']}")
    source = observation_tensors(obs[0], "cpu")
    arc = torch.from_numpy(obs[0]["wall_arc"])
    size = sample["masks"].shape[-1]
    basis = fusion_basis(texture, network)
    equations = []
    for k, target in enumerate(obs[1:], 1):
        fields = basis[k].flatten(0, 1)
        geometry = observation_tensors(target, "cpu")
        residual, gradient, valid = observe_boundary(
            texture[k], source["boundary"], geometry["distance"], source["valid"], geometry["target_valid"]
        )
        valid &= gradient.norm(dim=1) > 0.25
        if not valid.any():
            raise ValueError(f"No usable boundary at mask {k}: {sample['id']}")
        boundary = source["boundary"][valid]
        design = displacement(fields, boundary, size).view(len(boundary), len(FEATURES), 2)
        equations.append(((design * gradient[valid, None]).sum(-1), -residual[valid]))

        destination = torch.from_numpy(target["wall_arc"])
        tangent = F.normalize(torch.gradient(destination, dim=0)[0], dim=-1)
        required = destination - arc - displacement(texture[k], arc, size)
        design = displacement(fields, arc, size).view(len(arc), len(FEATURES), 2)
        equations.append(((design * tangent[:, None]).sum(-1), (required * tangent).sum(-1)))
    return equations


def fit_coefficients(equations, ridge, iterations=12, *, texture_only=False):
    """Huber 加权最小二乘。岭惩罚让证据不足的修正量趋近于零。"""
    if not equations or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Motion fusion requires observations and a positive finite ridge penalty")
    design = torch.cat([x for x, _ in equations]).double()
    active = [i for i, name in enumerate(FEATURES) if not texture_only or name.startswith("texture_")]
    design = design[:, active]
    target = torch.cat([y for _, y in equations]).double()
    weights = torch.cat([torch.full_like(y, 1.0 / len(y)) for _, y in equations]).double()
    weights /= weights.sum()
    if not torch.isfinite(design).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite motion fusion observations")
    coefficients = design.new_zeros(design.shape[1])
    penalty = ridge * torch.eye(len(coefficients), dtype=design.dtype)
    objectives = []
    for step in range(iterations + 1):
        error = (design @ coefficients - target).abs()
        huber = torch.where(error <= 3, error.square() * 0.5, 3 * (error - 1.5))
        objectives.append(float(weights @ huber + 0.5 * ridge * coefficients.square().sum()))
        if step == iterations:
            break
        robust = weights * (3 / error.clamp_min(3))
        weighted = design.T * robust
        coefficients = torch.linalg.solve(weighted @ design + penalty, weighted @ target)
    if not torch.isfinite(coefficients).all() or not np.isfinite(objectives).all():
        raise FloatingPointError("Nonfinite motion fusion solution")
    weights = coefficients.new_zeros(len(FEATURES))
    weights[active] = coefficients
    return dict(
        coefficients=weights.tolist(),
        fitted_features=[FEATURES[i] for i in active],
        objective=objectives,
        observations=len(target),
    )


def _training_dataset(root, parent):
    dataset = SparseMaskDataset(root, "train")
    if dataset.mask_count != 5 or sha256(root / "manifest.json") != parent["manifest_sha256"]:
        raise ValueError("Motion fusion requires the parent's five-mask training data")
    selected = {r["id"] for r in parent["train_records"]}
    dataset.records = [r for r in dataset.records if r["id"] in selected]
    if not dataset.records or dataset.records != parent["train_records"]:
        raise ValueError("Motion fusion training cohort mismatch")
    hashes = {r["id"]: sha256(root / r["training_file"]) for r in dataset.records}
    if any(parent["training_file_sha256"][key] != digest for key, digest in hashes.items()):
        raise ValueError("Motion fusion training inputs differ from the parent")
    return dataset, hashes


@torch.inference_mode()
def run_fusion(args):
    fit = parse_motion_fit(args)
    if not fit or fit["mode"] != "texture" or not math.isfinite(args.ridge) or args.ridge <= 0:
        raise ValueError("Fusion requires --motion-fit texture and a positive finite --ridge")
    device = torch.device(args.device)
    checkpoint, run = ROOT / args.checkpoint, ROOT / args.run_dir
    parent = json.loads((checkpoint.parent / "run.json").read_text())
    model = MaskEchoTracker.from_checkpoint(checkpoint, device).motion
    if not model.cfg.get("sequence_mode") or model.cfg != parent["config"]:
        raise ValueError("Expected the original sequence checkpoint and matching run configuration")
    dataset, hashes = _training_dataset(ROOT / model.cfg["data_root"], parent)
    torch.set_num_threads(model.cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model.cfg["motion_fit"] = fit
    cfg = dict(
        model.cfg,
        training_stage="motion_fusion",
        ridge=args.ridge,
        texture_only=args.texture_only,
        run_dir=args.run_dir,
    )
    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(checkpoint),
        manifest_sha256=parent["manifest_sha256"],
        training_file_sha256=hashes,
        train_records=dataset.records,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    run.mkdir(parents=True, exist_ok=False)
    save_run(run, info)
    equations = []
    with Progress(len(dataset), "Fuse", mode=args.progress, interval=args.progress_interval) as display:
        for sample in dataset:
            images = torch.as_tensor(sample["images"], device=device).float() / 255
            sector = torch.as_tensor(sample["sector_mask"], device=device)
            indices = sample["mask_frame_indices"]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                result = model.forward_sequence(
                    images,
                    sector,
                    sample["timestamps"],
                    model.cfg["encode_chunk_size"],
                    return_components=True,
                )
            texture, network = (result[key][indices].cpu().float() for key in ("grids", "network_grids"))
            equations.extend(mask_equations(texture, network, sample))
            display.update(groups=len(equations))
    solution = fit_coefficients(equations, args.ridge, texture_only=args.texture_only)
    solution.update(
        checkpoint_sha256=info["checkpoint_sha256"], motion_fit=fit, features=FEATURES, videos=len(dataset)
    )
    write_json(run / "fusion.json", solution)
    print(json.dumps(solution), flush=True)
