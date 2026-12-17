"""选定帧对的运动原型验证及几何校正对照。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from maskecho.data.datasets import ReferenceDataset
from maskecho.evaluation.segmentation import aggregate
from maskecho.geometry.calibration import apply_geometry, observation_tensors
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import jacobian_determinant, observe_boundary, track_points
from maskecho.losses.motion import dense_mapping, image_coordinates, sample_image
from maskecho.utils.experiment import ROOT
from maskecho.utils.progress import Progress


def validation_references(root, ids):
    """只有验证器可调用；训练样本不携带本接口返回的对象。"""
    dataset = ReferenceDataset(root, "validation")
    dataset.records = [r for r in dataset.records if r["id"] in set(ids)]
    return {sample["id"]: sample for sample in (dataset[i] for i in range(len(dataset)))}


def point_metrics(predicted_px, reference, row_index, pixel_to_mm, source_index):
    truth = reference["points_mm"][row_index]
    predicted = predicted_px @ pixel_to_mm[:2, :2].T + pixel_to_mm[:2, 2]
    error = predicted - truth
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite point prediction or reference")
    valid = reference["in_sector"][source_index] & reference["in_sector"][row_index]
    if not valid.any():
        raise ValueError("No in-sector reference points in validation frame")
    layer = reference["wall_layer"]
    boundary = (layer == 0) | (layer == 4)
    epe = np.linalg.norm(error, axis=-1)
    tangent = np.empty_like(truth)
    for index in range(5):
        selected = layer == index
        direction = np.gradient(truth[selected], axis=0)
        tangent[selected] = direction / np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=-1)

    def mean(values, keep):
        return float(values[keep].mean()) if keep.any() else None

    return dict(
        epe_mm=mean(epe, valid),
        interior_epe_mm=mean(epe, valid & ~boundary),
        boundary_epe_mm=mean(epe, valid & boundary),
        normal_error_mm=mean(np.abs((error * normal).sum(-1)), valid & boundary),
        tangential_error_mm=mean(np.abs((error * tangent).sum(-1)), valid & boundary),
        evaluated_points=int(valid.sum()),
    )


def paired_bootstrap(left, right, metric, seed=0, replicates=5000):
    """同一检查上的 right-left；只覆盖检查抽样，不覆盖训练种子不确定性。"""
    exams = sorted({r["exam_id"] for r in left})
    if set(exams) != {r["exam_id"] for r in right}:
        raise ValueError("Paired evaluation requires identical exams")
    if {(r["id"], r["frame"]) for r in left} != {(r["id"], r["frame"]) for r in right}:
        raise ValueError("Paired evaluation requires identical reference frames")
    delta = np.array(
        [
            aggregate([r for r in right if r["exam_id"] == e], metric)
            - aggregate([r for r in left if r["exam_id"] == e], metric)
            for e in exams
        ]
    )
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(len(exams), size=(replicates, len(exams)))].mean(1)
    return dict(
        difference=float(delta.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        improved_exams=int((delta < 0).sum()),
        worsened_exams=int((delta > 0).sum()),
        exams=len(exams),
        seed=seed,
        replicates=replicates,
    )


@torch.inference_mode()
def evaluate(
    model,
    samples,
    references,
    geometries,
    cfg,
    device,
    paired=False,
    output_dir=None,
    safeguard=False,
    modes=None,
    *,
    progress="off",
    progress_interval=30.0,
):
    began = time.monotonic()
    model.eval()
    if references is None:
        references = validation_references(ROOT / cfg["data_root"], [s["id"] for s in samples])
    if modes is None:
        modes = ("identity", "proposal", "corrected") if paired else ("identity", "proposal")
        if safeguard:
            if not paired:
                raise ValueError("Safeguard comparison requires paired evaluation")
            modes += ("safeguarded",)
    modes = tuple(modes)
    if (
        "proposal" not in modes
        or len(set(modes)) != len(modes)
        or set(modes) - {"identity", "proposal", "corrected", "safeguarded"}
    ):
        raise ValueError("Evaluation requires proposal and distinct supported modes")
    paired = any(m in modes for m in ("corrected", "safeguarded"))
    corrector = (
        GeometryCorrector(**dict(cfg["correction"], step_safeguard=False)) if "corrected" in modes else None
    )
    guarded = (
        GeometryCorrector(**dict(cfg["correction"], step_safeguard=True)) if "safeguarded" in modes else None
    )
    rows, statuses, matching = {mode: [] for mode in modes}, [], []
    coordinates = image_coordinates(448, device)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    display = Progress(
        len(samples), "Validate pairs", mode=progress, interval=progress_interval, multiline=True
    )
    for sample in display.track(samples):
        reference = references[sample["id"]]
        frame_lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        if 0 not in frame_lookup:
            raise ValueError(f"{sample['id']}: no ED reference")
        origin = frame_lookup[0]
        queries = torch.from_numpy(reference["points_px"][origin]).to(device).float()
        images = torch.from_numpy(sample["images"]).to(device).float() / 255
        sector = torch.from_numpy(sample["sector_mask"])[None, None].to(device)
        ed_mask = torch.from_numpy(sample["masks"][0])[None].to(device).float()
        observations = geometries[sample["id"]]
        source_geo = observation_tensors(observations[0], device)
        labels = {
            int(t): torch.from_numpy(m)[None].to(device).float()
            for t, m in zip(sample["mask_frame_indices"], sample["masks"])
        }
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            source_features = model.encode(images[:1])
        trajectories = {mode: [queries.cpu().numpy()] for mode in modes}
        saved_grids = {mode: [np.zeros((2, 29, 29), np.float32)] for mode in modes if mode != "identity"}
        for t in range(1, len(images)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                grid = model.decode(source_features, model.encode(images[t : t + 1]), sector)[0].float()
            if not torch.isfinite(grid).all():
                raise FloatingPointError(f"{sample['id']} frame {t}: nonfinite motion")
            if model.last_matching_status:
                matching.append(dict(id=sample["id"], frame=t, **model.last_matching_status))
            target_geo = observation_tensors(observations[t], device)
            grids = {
                mode: torch.zeros_like(grid) if mode == "identity" else grid
                for mode in modes
                if mode in ("identity", "proposal")
            }
            if corrector is not None:
                grids["corrected"], status = apply_geometry(
                    grid, source_geo, target_geo, corrector, sector[0, 0], device=cfg.get("correction_device")
                )
                statuses.append(dict(id=sample["id"], frame=t, mode="corrected", **status))
            if guarded is not None:
                grids["safeguarded"], status = apply_geometry(
                    grid, source_geo, target_geo, guarded, sector[0, 0], device=cfg.get("correction_device")
                )
                statuses.append(dict(id=sample["id"], frame=t, mode="safeguarded", **status))
            proposal_folds = jacobian_determinant(grid, (448, 448)) <= 0
            for mode, current in grids.items():
                predicted = track_points(current, queries).cpu().numpy()
                trajectories[mode].append(predicted)
                if mode != "identity":
                    saved_grids[mode].append(current.cpu().numpy())
                if t not in frame_lookup:
                    continue
                folds = jacobian_determinant(current, (448, 448)) <= 0
                row = dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    frame=t,
                    labeled_time=t in labels,
                    **point_metrics(predicted, reference, frame_lookup[t], sample["pixel_to_mm"], origin),
                    folding_fraction=float(folds[ed_mask[0, 0].bool()].float().mean()),
                    sector_folding_fraction=float(folds[sector[0, 0]].float().mean()),
                    new_sector_fold_pixels=int((folds & ~proposal_folds & sector[0, 0]).sum()),
                    predicted_outside_image_fraction=float(
                        ((predicted < 0) | (predicted > 447)).any(-1).mean()
                    ),
                )
                row["mask_pullback_dice"] = None
                if t in labels:
                    pulled = sample_image(labels[t], dense_mapping(current, coordinates)) * sector
                    row["mask_pullback_dice"] = float(
                        (2 * (pulled * ed_mask).sum() + 1e-6) / (pulled.sum() + ed_mask.sum() + 1e-6)
                    )
                row["boundary_rms_px"], row["active_boundary_points"] = None, 0
                if source_geo["status"] == "ok" and target_geo["status"] == "ok":
                    residual, _, valid = observe_boundary(
                        current,
                        source_geo["boundary"],
                        target_geo["distance"],
                        source_geo["valid"],
                        target_geo["target_valid"],
                    )
                    row["active_boundary_points"] = int(valid.sum())
                    if valid.any():
                        row["boundary_rms_px"] = float(residual[valid].square().mean().sqrt())
                rows[mode].append(row)
        if output_dir is not None:
            np.savez_compressed(
                output_dir / f"{sample['id']}.npz",
                **{f"{mode}_points": np.stack(value) for mode, value in trajectories.items()},
                **{f"{mode}_grids": np.stack(value) for mode, value in saved_grids.items()},
            )
        if display.mode != "off":
            value = aggregate(rows["proposal"], "epe_mm")
            if value is not None:
                display.fields["proposal_EPE"] = f"{value:.4f}mm"
    metric_names = (
        "epe_mm",
        "interior_epe_mm",
        "boundary_epe_mm",
        "normal_error_mm",
        "tangential_error_mm",
        "folding_fraction",
        "sector_folding_fraction",
        "predicted_outside_image_fraction",
        "mask_pullback_dice",
        "boundary_rms_px",
    )
    summary = {}
    for mode, items in rows.items():
        summary[mode] = {key: aggregate(items, key) for key in metric_names}
        summary[mode].update(
            videos=len({r["id"] for r in items}),
            exams=len({r["exam_id"] for r in items}),
            frames=len(items),
            labeled_epe_mm=aggregate([r for r in items if r["labeled_time"]], "epe_mm"),
            unlabeled_epe_mm=aggregate([r for r in items if not r["labeled_time"]], "epe_mm"),
        )
    result = dict(
        summary=summary,
        frames=rows,
        solver=statuses,
        matching=matching,
        test_evaluated=False,
        geometry_unavailable_frames=sum(r["status"] == "geometry_unavailable" for r in statuses),
        no_valid_boundary_frames=sum(r["status"] == "no_valid_boundary" for r in statuses),
        solver_iteration_limits=sum(s["status"] == "iteration_limit" for r in statuses for s in r["steps"]),
    )
    if paired:
        result["paired_intervals"] = {
            mode: {
                metric: paired_bootstrap(rows["proposal"], rows[mode], metric)
                for metric in ("epe_mm", "interior_epe_mm", "tangential_error_mm", "normal_error_mm")
            }
            for mode in modes
            if mode not in ("identity", "proposal")
        }
        result["solver_summary"] = {}
        for mode in modes:
            selected = [r for r in statuses if r["mode"] == mode]
            if not selected:
                continue
            steps = [s for r in selected for s in r["steps"]]
            result["solver_summary"][mode] = dict(
                frames=len(selected),
                geometry_unavailable_frames=sum(r["status"] == "geometry_unavailable" for r in selected),
                no_valid_boundary_frames=sum(r["status"] == "no_valid_boundary" for r in selected),
                iteration_limits=sum(s["status"] == "iteration_limit" for s in steps),
                rejected_steps=sum(s.get("update_status") == "rejected" for s in steps),
                shortened_steps=sum(0 < s.get("step_scale", 1.0) < 1 for s in steps),
                new_sector_fold_pixels=sum(r["new_sector_fold_pixels"] for r in rows[mode]),
            )
        result["per_exam"] = {}
        for exam in sorted({r["exam_id"] for r in rows["proposal"]}):
            values = {
                mode: aggregate([r for r in rows[mode] if r["exam_id"] == exam], "epe_mm") for mode in modes
            }
            for mode in modes:
                if mode not in ("identity", "proposal"):
                    values[f"{mode}_minus_proposal_mm"] = values[mode] - values["proposal"]
            result["per_exam"][exam] = values
    result["evaluation_seconds"] = time.monotonic() - began
    return result
