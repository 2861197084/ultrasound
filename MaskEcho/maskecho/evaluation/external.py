"""用已知运动参考评估仿真视频，首帧中层查询独立于其余层。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from maskecho.evaluation.metrics import deformation_metrics, displacement_quartile, error_metrics
from maskecho.evaluation.statistics import aggregate_videos
from maskecho.geometry.grid import track_sequence
from maskecho.utils.progress import ExamMean, Progress


@torch.no_grad()
def evaluate_external(
    tracker,
    dataset,
    device,
    output_dir=None,
    *,
    progress="auto",
    progress_interval=30.0,
    complete_metrics=False,
):
    """完整提供序列，仅对带收缩末期标记的数据集分期。"""

    began = time.monotonic()
    running = ExamMean()
    videos = {"identity": [], "proposal": []}
    preprocessing = []
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    with Progress(
        len(dataset),
        f"Synthetic {dataset.variant}",
        mode=progress,
        interval=progress_interval,
        multiline=True,
    ) as display:
        for sample in dataset:
            queries = torch.as_tensor(sample["points_px"][0], device=device).float()
            mid = (sample["wall_layer"] == 2) & sample["in_sector"][0]
            if not mid.any():
                raise ValueError(f"No valid midwall query: {sample['id']}")
            main = torch.as_tensor(mid, device=device)
            output = tracker(
                torch.as_tensor(sample["images"], device=device),
                queries[main],
                torch.as_tensor(sample["sector_mask"], device=device),
                timestamps=torch.as_tensor(sample["timestamps"], device=device),
            )
            tracks = queries.new_empty((len(sample["images"]), len(queries), 2))
            tracks[:, main] = output["points"]
            tracks[:, ~main] = track_sequence(
                output["initial_grids"], queries[~main], sample["images"].shape[-1]
            )
            predicted_px = tracks.cpu().numpy()
            transform = sample["pixel_to_mm"]
            predicted_mm = predicted_px @ transform[:2, :2].T + transform[:2, 2]
            truth = sample["points_mm"]
            length = len(truth)
            side = float(np.linalg.norm(transform[:2, 0]) * (sample["images"].shape[-1] - 1))
            valid = sample["in_sector"] & sample["in_sector"][:1]
            valid[0] = False
            times, layers = np.arange(length), sample["wall_layer"]
            periods = dict(full=times > 0)
            if sample["es_index"] is not None:
                periods.update(
                    systole=(times > 0) & (times <= sample["es_index"]),
                    post_es=times > sample["es_index"],
                )
            groups = dict(
                midwall=layers == 2,
                all=np.ones_like(layers, dtype=bool),
                boundary=(layers == 0) | (layers == 4),
                interior=(layers > 0) & (layers < 4),
            )
            if complete_metrics:
                q4_valid, q4_threshold = displacement_quartile(truth, valid, layers)
            for mode, prediction in (
                ("proposal", predicted_mm),
                ("identity", np.broadcast_to(truth[:1], truth.shape)),
            ):
                strata = {
                    f"{period}/{group}": error_metrics(prediction, truth, valid & t[:, None] & p[None], side)
                    for period, t in periods.items()
                    for group, p in groups.items()
                }
                if complete_metrics:
                    strata["displacement_q4/midwall"] = error_metrics(prediction, truth, q4_valid, side)
                row = dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    strata=strata,
                    reference_frames=times.tolist(),
                    mask_frame_indices=[],
                    physical_side_mm=side,
                )
                if complete_metrics:
                    row["q4_displacement_threshold_mm"] = q4_threshold
                    row["deformation"], row["deformation_support"] = deformation_metrics(
                        prediction, truth, sample["in_sector"], layers, sample["timestamps"]
                    )
                videos[mode].append(row)
            preprocessing.append(dict(id=sample["id"], **sample["preprocessing"]))
            if output_dir is not None:
                np.savez_compressed(
                    output_dir / f"{sample['id'].replace('/', '__')}.npz",
                    points_mm=predicted_mm,
                    main_point_indices=np.flatnonzero(mid),
                    timestamps=sample["timestamps"],
                    pixel_to_mm=transform,
                )
            display.update(**running.midwall(videos["proposal"][-1]))
        return dict(
            **{
                mode: aggregate_videos(rows, bootstrap_replicates=5000 if complete_metrics else 0)
                for mode, rows in videos.items()
            },
            dataset=dataset.name,
            variant=dataset.variant,
            evaluation_seconds=time.monotonic() - began,
            time_basis="normalized provided sequence; no measured FPS or ED2 field",
            preprocessing=preprocessing,
            masks_used_at_inference=False,
            external_test=True,
        )
