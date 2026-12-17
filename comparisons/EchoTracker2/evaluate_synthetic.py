"""Synthetic CAMUS 已知运动外部测试；EchoTracker2 独立读取及原生推理。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import shlex
import sys
import time

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt, map_coordinates

from echoxflow import ROOT, save_json, save_npz, sha_file as file_sha


class SyntheticCAMUS:
    """按物理坐标重采样，五个连续 36 点层，保留原始时间长度。"""

    def __init__(self, root, variant, size=256):
        if variant not in ("clean", "artifact") or size < 2:
            raise ValueError("Expected clean/artifact and image size >= 2")
        self.root, self.variant, self.size = Path(root).resolve(), variant, size
        manifest = self.root / "manifest.json"
        self.manifest_sha256 = file_sha(manifest)
        source = json.loads(manifest.read_text())
        if not source["complete"]:
            raise ValueError("Synthetic CAMUS download is incomplete")
        groups = {"clean": {}, "artifact": {}}
        for entry in source["files"]:
            match = re.fullmatch(r"(patient\d{3})(_with_artifacts)?\.mat", entry["name"])
            if match is None:
                raise ValueError(f"Unexpected MAT filename: {entry['name']}")
            kind = "artifact" if match[2] else "clean"
            if match[1] in groups[kind]:
                raise ValueError(f"Duplicate case: {entry['name']}")
            groups[kind][match[1]] = dict(entry, id=match[1])
        if not groups["clean"] or groups["clean"].keys() != groups["artifact"].keys():
            raise ValueError("Clean and artifact cases must pair exactly")
        self.records = [groups[variant][sid] for sid in sorted(groups[variant])]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.root / record["name"]
        if path.stat().st_size != record["bytes"] or file_sha(path) != record["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        bmode = loadmat(path, simplify_cells=True)["bmode"]
        frames, mesh = np.asarray(bmode["imgs"], float), np.asarray(bmode["meshes"], float)
        if frames.ndim != 3 or frames.shape[-1] < 2 or mesh.shape != (180, 3, frames.shape[-1]):
            raise ValueError(f"Unexpected image or mesh layout: {path}")
        if not np.isfinite(mesh).all() or np.any(mesh[:, 1] != 0):
            raise ValueError(f"Expected finite two-dimensional x/z mesh: {path}")
        length = frames.shape[-1]
        ed, es = int(bmode["id_ED"]) - 1, int(bmode["id_ES"]) - 1
        if ed != 0 or not 0 < es < length - 1:
            raise ValueError(f"Expected initial ED, subsequent ES and post-ES frames: {path}")
        x, z = (np.asarray(bmode["grid"][key], float) for key in ("x", "z"))
        if x.shape != (frames.shape[1],) or z.shape != (frames.shape[0],):
            raise ValueError(f"Grid and image dimensions disagree: {path}")
        for axis in (x, z):
            if (len(axis) < 2 or not np.isfinite(axis).all() or not (np.diff(axis) > 0).all()
                    or not np.allclose(np.diff(axis), axis[1] - axis[0], rtol=0, atol=1e-12)):
                raise ValueError(f"Expected uniform increasing Cartesian axes: {path}")
        lower, upper = np.array([x[0], z[0]]), np.array([x[-1], z[-1]])
        side = float((upper - lower).max())
        origin, spacing = (lower + upper - side) / 2, side / (self.size - 1)
        yy, xx = np.mgrid[:self.size, :self.size]
        physical = np.stack((xx, yy), axis=-1) * spacing + origin
        support = ((physical >= lower - 1e-12) & (physical <= upper + 1e-12)).all(-1)
        coordinates = np.stack(((physical[..., 1] - z[0]) / (z[1] - z[0]),
                                (physical[..., 0] - x[0]) / (x[1] - x[0])))
        images = np.empty((length, self.size, self.size), np.uint8)
        replacements, clipped = [], 0
        for t in range(length):
            frame = frames[..., t]
            invalid = ~np.isfinite(frame)
            if invalid.all():
                raise ValueError(f"Frame {t} contains no finite pixels: {path}")
            finite = frame[~invalid]
            if finite.min() < -1e-12 or finite.max() > 1 + 1e-12:
                raise ValueError(f"Intensity outside normalized [0,1] range: {path}")
            clipped += int(((finite < 0) | (finite > 1)).sum())
            if invalid.any():
                nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
                frame = frame.copy()
                frame[invalid] = frame[nearest[0][invalid], nearest[1][invalid]]
                replacements.append(dict(frame_index=t, row_column=np.argwhere(invalid).tolist()))
            sampled = map_coordinates(np.clip(frame, 0, 1), coordinates, order=1, mode="nearest")
            images[t] = np.where(support, np.rint(sampled * 255), 0).astype(np.uint8)
        points_m = mesh[:, [0, 2], :].transpose(2, 0, 1)
        valid = ((points_m >= lower) & (points_m <= upper)).all(-1)
        transform = np.array([[spacing * 1000, 0, origin[0] * 1000],
                              [0, spacing * 1000, origin[1] * 1000], [0, 0, 1]])
        preprocessing = dict(source_file=str(path), source_sha256=record["sha256"],
            manifest_sha256=self.manifest_sha256, variant=self.variant,
            native_image_shape=list(frames.shape), native_extent_m=[lower.tolist(), upper.tolist()],
            image_size=self.size, origin_m=origin.tolist(), spacing_m=spacing, side_m=side,
            image_support="native_cartesian_rectangle_with_square_zero_padding",
            interpolation="bilinear_in_physical_coordinates",
            nonfinite_policy="nearest_finite_spatial_pixel_per_frame", nonfinite_pixels=replacements,
            nonfinite_pixel_count=sum(len(r["row_column"]) for r in replacements),
            rounding_clipped_pixel_count=clipped, intensity_policy="clip_0_1_then_round_255",
            query_frame_index=ed, es_index=es, ed2_index=None, fps=None,
            time_axis="normalized_frame_index_0_1_not_seconds",
            point_layout="five_contiguous_layers_of_36_points; coordinates_x_z_in_metres")
        return dict(id=record["id"], exam_id=record["id"], images=images, reference_m=points_m,
            points_px=((points_m - origin) / spacing).astype(np.float32), valid=valid,
            layers=np.repeat(np.arange(5), 36), es_index=es, side_m=side, origin_m=origin,
            pixel_to_mm=transform, time=np.linspace(0, 1, length), preprocessing=preprocessing)


def point_metrics(sample, prediction_m, ids):
    from utils.evaluate import cycle_point_metrics
    result = cycle_point_metrics(prediction_m, sample["reference_m"][:, ids], sample["valid"][:, ids],
        sample["layers"][ids], sample["es_index"], [], sample["side_m"])
    result["strata"] = {key.replace("diastole/", "post_es/"): value
                         for key, value in result["strata"].items() if not key.startswith("unlabelled/")}
    return result


def infer(model, video, sample, ids, size):
    import torch
    query = torch.zeros((1, len(ids), 3), device=model.device)
    query[0, :, 1:] = torch.from_numpy(sample["points_px"][0, ids] / (size - 1)).to(model.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with torch.inference_mode():
        prediction = model.infer(video, query)[0].permute(1, 0, 2).cpu().numpy() * (size - 1)
    torch.cuda.synchronize()
    elapsed, peak = time.monotonic() - started, torch.cuda.max_memory_allocated() / 2**30
    prediction[0] = sample["points_px"][0, ids]
    return prediction, elapsed, peak


def evaluate(model, dataset, destination):
    import torch
    from utils.evaluate import aggregate_cycle_records
    rows, static_rows, preprocessing = [], [], []
    began = time.monotonic()
    model.model.eval()
    for sample in dataset:
        ids = np.flatnonzero(sample["valid"][0] & sample["valid"][1:].any(0))
        middle_ids = ids[sample["layers"][ids] == 2]
        if not len(middle_ids):
            raise ValueError(f"No valid initial middle-wall queries: {sample['id']}")
        video = torch.from_numpy(np.repeat(sample["images"][..., None], 3, axis=-1)).unsqueeze(0).to(model.device)
        # 空间注意力依赖查询集合；主表独立调用中层，五层仅用于分层诊断。
        main_px, main_seconds, main_peak = infer(model, video, sample, middle_ids, dataset.size)
        tracks_px, diagnostic_seconds, diagnostic_peak = infer(model, video, sample, ids, dataset.size)
        del video
        spacing = sample["side_m"] / (dataset.size - 1)
        tracks_m = tracks_px.astype(np.float64) * spacing + sample["origin_m"]
        main_m = main_px.astype(np.float64) * spacing + sample["origin_m"]
        scores = point_metrics(sample, tracks_m, ids)
        main = point_metrics(sample, main_m, middle_ids)
        scores.update({key: value for key, value in main.items() if key != "strata"})
        scores["strata"].update({key: value for key, value in main["strata"].items() if key.endswith("/midwall")})
        row = dict(id=sample["id"], exam_id=sample["exam_id"], **scores,
            inference_seconds=main_seconds, peak_allocated_gib=main_peak,
            diagnostic_all_layers_seconds=diagnostic_seconds, diagnostic_peak_allocated_gib=diagnostic_peak)
        rows.append(row)
        reference = sample["reference_m"][:, ids]
        static_rows.append(dict(id=sample["id"], exam_id=sample["exam_id"],
            **point_metrics(sample, np.broadcast_to(reference[:1], reference.shape), ids)))
        preprocessing.append(dict(id=sample["id"], **sample["preprocessing"]))
        save_npz(destination / "predictions" / f'{sample["id"]}.npz',
            tracks_px=tracks_px, tracks_mm=tracks_m * 1000, point_indices=ids,
            main_tracks_px=main_px, main_tracks_mm=main_m * 1000, main_point_indices=middle_ids,
            reference_mm=reference * 1000, reference_valid=sample["valid"][:, ids],
            wall_layer=sample["layers"][ids], query_frame=np.int64(0),
            normalized_frame_time=sample["time"], pixel_to_mm=sample["pixel_to_mm"])
        print(json.dumps(dict(completed=len(rows), total=len(dataset), id=sample["id"],
                              epe_mm=row["epe_mm"])), flush=True)
    result = dict(model=aggregate_cycle_records(rows), static=aggregate_cycle_records(static_rows),
        dataset="Synthetic CAMUS", variant=dataset.variant, external_test=True,
        whole="all provided frames after initial ED; final frame is not an asserted ED2",
        inference_uses_masks=False, fractions="delta scores in [0,1]; strict < thresholds",
        time_basis="normalized frame index; no FPS or ED2 supplied",
        primary_query_context="middle-wall-only", diagnostic_query_context="all-five-layers",
        evaluation_seconds=time.monotonic() - began)
    save_json(destination / "per_video.json", dict(model=rows, static=static_rows))
    save_json(destination / "preprocessing.json", preprocessing)
    save_json(destination / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "outputs/echoxflow_cycle3_seed0/config.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", choices=("clean", "artifact"), required=True)
    parser.add_argument("--raw-root", type=Path, default=ROOT.parents[1] / "data/synthetic_camus")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    from echoxflow import config_from_file, initialize_torch, json_hash, make_model
    cfg = config_from_file(args.config)
    checkpoint = (args.checkpoint or Path(cfg["output"]) / "checkpoints/best.pth").resolve()
    dataset = SyntheticCAMUS(args.raw_root, args.variant, cfg["image_size"])
    destination = (args.output or Path(cfg["output"]) / "evaluation" / f"synthetic_{args.variant}").resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Use a new output directory: {destination}")
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["metadata"]["config_sha256"] != json_hash(cfg):
        raise ValueError("Use the selected checkpoint's recorded training config.json")
    checkpoint_metadata = {key: saved[key] for key in ("epoch", "global_step", "best_score", "metadata")}
    del saved
    if args.gpu_uuid:
        cfg["gpu_uuid"] = args.gpu_uuid
    torch = initialize_torch(cfg)
    model = make_model(cfg, str(checkpoint))
    (destination / "predictions").mkdir(parents=True, exist_ok=True)
    source = [Path(__file__), ROOT / "echoxflow.py", ROOT / "configs.py",
              *sorted((ROOT / "models").rglob("*.py")), *sorted((ROOT / "utils").rglob("*.py"))]
    metadata = dict(status="started", command=shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        config=cfg, config_file=str(args.config.resolve()), checkpoint=str(checkpoint),
        checkpoint_sha256=file_sha(checkpoint), checkpoint_metadata=checkpoint_metadata,
        source_sha256={str(path.relative_to(ROOT)): file_sha(path) for path in source},
        manifest_sha256=dataset.manifest_sha256, case_ids=[r["id"] for r in dataset.records],
        variant=args.variant, python=platform.python_version(), torch=str(torch.__version__),
        cuda=torch.version.cuda, gpu=dict(uuid=cfg["gpu_uuid"], name=torch.cuda.get_device_name(0)),
        masks_used_at_inference=False, external_data_used_for_model_selection=False)
    save_json(destination / "metadata.json", metadata)
    result = evaluate(model, dataset, destination)
    save_json(destination / "metadata.json", dict(metadata, status="complete"))
    print(json.dumps(dict(output=str(destination), metrics=result["model"]["metrics"])), flush=True)


if __name__ == "__main__":
    main()
