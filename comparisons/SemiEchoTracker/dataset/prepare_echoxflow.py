"""从固定版本的原始 Zarr 构建 SemiEchoTracker 的 A4C 三点数据。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import zarr
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
DATA_REVISION = "6e2d58e5d465578306fd2d52882395705bbdadad"
CODE_REVISION = "b782e0a4e3dbaadf3c88fa572710bf4254d86143"
VENDOR = PROJECT / "vendor" / f"echoxflow-{CODE_REVISION}"
sys.path.insert(0, str(VENDOR / "src"))
from echoxflow.scan.conversion import sector_to_cartesian
from echoxflow.scan.geometry import (
    CartesianGrid, physical_points_to_pixels, sector_geometry_from_mapping,
)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    digest = hashlib.sha256(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def read_verified(group, array_path, declaration):
    array = np.asarray(group[array_path][:])
    attrs = next(a for a in group.attrs["arrays"] if a["name"] == array_path)
    expected = declaration.get("arrays/data_sha256") or attrs["data_sha256"]
    if attrs.get("data_sha256") and attrs["data_sha256"] != expected:
        raise ValueError(f"元数据校验和不一致: {array_path}")
    if (list(array.shape) != declaration["arrays/shape"]
            or str(array.dtype) != declaration["arrays/dtype"]
            or array_sha(array) != expected):
        raise ValueError(f"原始数组校验失败: {array_path}")
    return array, expected


def landmark_indices(contours, ed):
    endo = contours[:, ::5]
    bases = [0, endo.shape[1] - 1]
    midpoint = endo[ed, bases].mean(axis=0)
    apex = int(np.argmax(np.linalg.norm(endo[ed] - midpoint, axis=-1)))
    if apex in bases:
        raise ValueError("心尖代理点与基底端点重合")
    bases.sort(key=lambda index: float(endo[ed, index, 0]))
    return np.array([apex, *bases], dtype=np.int64)


def prepare_sample(fixed, raw, destination, arrays):
    """沿用共同名单和 ED、ES 时相，仅为本方法提取原生的十帧标志点输入。"""
    sid, fold = fixed["id"], fixed["fold"]
    aid, bid = (Path(fixed[key]).stem for key in ("source", "video"))
    for key in ("source", "video"):
        if file_sha(raw / fixed[key] / ".zattrs") != fixed[key + "_attrs_sha256"]:
            raise ValueError(f"视频或标注元数据与固定名单不一致: {sid}")
    ag, vg = (zarr.open_group(str(raw / fixed[key]), mode="r") for key in ("source", "video"))
    source_hashes = {}

    def read(group, rid, path):
        value, digest = read_verified(group, path, arrays[rid + "/" + path])
        source_hashes[rid + "/" + path] = digest
        return value

    contours = read(ag, aid, fixed["contour_path"])
    ct = read(ag, aid, fixed["contour_timestamps_path"])
    frame_path = fixed["frame_path"]
    bt = read(vg, bid, fixed["video_timestamps_path"])
    identity = dict(sample_id=sid, exam_id=fixed["exam_id"], annotation_recording=aid, video_recording=bid, fold=fold)
    phases = np.asarray(fixed["phase"]["contour_indices"][:2])
    ed, es = fixed["phase"]["video_indices"][:2]
    if es - ed + 1 < 10:
        return None, dict(identity, reason="fewer_than_10_real_frames")
    frame_ids = np.rint(np.linspace(ed, es, 10)).astype(np.int64)
    mapping = dict(zip(fixed["reference_video_indices"], fixed["reference_contour_indices"]))
    ref_ids = np.array([mapping[int(v)] for v in frame_ids], dtype=np.int64)
    time_errors = abs(bt[frame_ids] - ct[ref_ids])
    tolerance = float(np.median(np.diff(bt)) * .5 + 1e-6)
    if (time_errors > tolerance).any() or not np.array_equal(ref_ids[[0, -1]], phases):
        raise ValueError(f"冻结时相与标注时刻不一致: {sid}")
    phase_info = dict(method="frozen_cycle_protocol", cycle_phase=fixed["phase"],
                      label_status="software_area_and_QRS_phase_proxy")
    points = landmark_indices(contours, int(phases[0]))
    xy_m = contours[ref_ids][:, ::5][:, points].astype(np.float64)
    panel = next(p for p in ag.attrs["recording_manifest"]["linked_panels"]
                 if p["semantic_id"] == fixed["panel_role_id"])
    if panel["linked_recording"]["recording_id"] != bid:
        raise ValueError(f"面板视频关联不一致: {sid}")
    shape = arrays[bid + "/" + frame_path]["arrays/shape"]
    geometry = sector_geometry_from_mapping(panel["geometry"], grid_shape=tuple(shape[1:]))
    meta = fixed["grid"]
    x, y = meta["origin_m"]
    side = meta["side_m"]
    grid = CartesianGrid((224, 224), (x, x + side), (y, y + side))
    xy = physical_points_to_pixels(xy_m, grid).reshape(10, 3, 2)
    radius, angle = np.linalg.norm(xy_m, axis=-1), np.arctan2(xy_m[..., 0], xy_m[..., 1])
    if (not np.isfinite(xy).all() or xy.min() < 0 or xy.max() > 223
            or np.any(radius < geometry.depth_start_m) or np.any(radius > geometry.depth_end_m)
            or np.any(angle < geometry.angle_start_rad) or np.any(angle > geometry.angle_end_rad)):
        raise ValueError(f"关键点超出成像区域: {sid}")
    native_to_mm = np.array([[grid.spacing_m[0]*1000, 0, grid.x_range_m[0]*1000],
                            [0, grid.spacing_m[1]*1000, grid.y_range_m[0]*1000],
                            [0, 0, 1]], dtype=np.float64)
    restored_m = (xy @ native_to_mm[:2, :2].T + native_to_mm[:2, 2]) / 1000
    if not np.allclose(restored_m, xy_m, atol=1e-7, rtol=0):
        raise ValueError(f"物理坐标往返转换失败: {sid}")
    raw_frames = read(vg, bid, frame_path)
    if raw_frames.dtype != np.uint8 or raw_frames.ndim != 3 or len(raw_frames) != len(bt):
        raise ValueError(f"不支持的视频数组: {sid}, {raw_frames.shape}, {raw_frames.dtype}")
    images = np.stack([sector_to_cartesian(raw_frames[i], geometry, grid=grid).data
                       for i in frame_ids])
    if np.any(images.max(axis=(1, 2)) == 0):
        raise ValueError(f"空视频帧: {sid}")
    split = "train" if fold in (0, 1, 2) else "val" if fold == 3 else "test"
    label_ids = np.array([0, 9], dtype=np.int64) if split == "train" else np.arange(10)
    path = destination / "selected_data" / sid / "data.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(
        path, video=np.repeat(images[..., None], 3, axis=-1),
        landmarks=xy[label_ids], valid_mask=np.ones((len(label_ids), 3), dtype=bool),
        label_frame_indices=label_ids, frame_indices=frame_ids,
        timestamps_seconds=bt[frame_ids], native_to_mm=native_to_mm,
    )
    record = dict(identity, split=split, data_path=str(path.relative_to(destination)),
                  data_sha256=file_sha(path), source_hashes=source_hashes,
                  image_sha256=source_hashes[bid + "/" + frame_path],
                  phase_selection=phase_info, anchor_endo_indices=points.tolist(),
                  bmode_frame_indices=frame_ids.tolist(), contour_frame_indices=ref_ids.tolist(),
                  timestamp_errors_seconds=time_errors.tolist(), timestamp_tolerance_seconds=tolerance,
                  grid=dict(shape=[224, 224], x_range_m=grid.x_range_m, y_range_m=grid.y_range_m),
                  landmark_frames=len(label_ids))
    return record, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/echoxflow/raw")
    parser.add_argument("--output", type=Path, default=PROJECT / "data/echoxflow")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cycle-protocol", type=Path, default=Path(__file__).with_name("echoxflow_cycle3_protocol.json"))
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(PROJECT):
        raise ValueError("Derived data must remain inside SemiEchoTracker")
    args.cycle_protocol = args.cycle_protocol.resolve()
    if not args.cycle_protocol.is_relative_to(PROJECT):
        raise ValueError("Cycle protocol must remain inside SemiEchoTracker")
    protocol = json.loads(args.cycle_protocol.read_text())
    if args.output.exists():
        raise FileExistsError(f"不覆盖已有派生数据: {args.output}")
    checks = {name: file_sha(args.raw / name) for name in ("croissant.json", "splits.csv", "view_classifier_probabilities.csv")}
    if protocol["data_revision"] != DATA_REVISION or checks != protocol["source_files_sha256"]:
        raise ValueError("原始数据与固定版本或切面预测不一致")
    catalog = json.loads((args.raw / "croissant.json").read_bytes())
    sets = {r["name"]: r["data"] for r in catalog["recordSet"]}
    arrays = {a["arrays/array_id"]: a for a in sets["arrays"]}
    with (args.raw / "splits.csv").open() as stream:
        folds = {r["exam_id"]: int(r["five_fold_split"]) for r in csv.DictReader(stream)}
    jobs, excluded = protocol["records"], []
    for split, expected in protocol["split_ids_sha256"].items():
        ids = [r["id"] for r in jobs if r["split"] == split]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f"固定名单与划分不一致: {split}")
    for item in jobs:
        video_key = Path(item["video"]).stem + "/" + item["frame_path"]
        if (arrays[video_key]["arrays/data_sha256"] != item["video_sha256"]
                or folds[item["exam_id"]] != item["fold"]
                or item["fold"] not in protocol["folds"][item["split"]]):
            raise ValueError(f"录像或分组与原始数据不一致: {item['id']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".echoxflow-", dir=args.output.parent) as temporary:
        destination = Path(temporary)
        prepared = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(lambda job: prepare_sample(job, args.raw, destination, arrays), jobs)
            for record, rejection in tqdm(results, total=len(jobs), desc="EchoXFlow 校验与转换", mininterval=10):
                if rejection is not None:
                    excluded.append(rejection)
                else:
                    prepared.append(record)
        exam_sets = {s: {r["exam_id"] for r in prepared if r["split"] == s}
                     for s in ("train", "val", "test")}
        if any(exam_sets[a] & exam_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("检查身份跨训练、验证或测试集合")
        split_hashes = {}
        for split in exam_sets:
            path = destination / f"{split}.txt"
            path.write_text("".join(r["sample_id"] + "\n" for r in prepared if r["split"] == split))
            split_hashes[split] = file_sha(path)
        manifest = dict(
            schema=1, complete=True, dataset="EchoXFlow A4C", data_revision=DATA_REVISION,
            geometry_code_revision=CODE_REVISION, raw_root=str(args.raw.resolve()),
            source_metadata_sha256={**checks, "LICENSE": file_sha(args.raw / "LICENSE")},
            preparation_code_sha256=file_sha(__file__),
            phase_code_sha256=file_sha(__file__),
            counts=dict(Counter(r["split"] for r in prepared)),
            exam_counts={s: len(ids) for s, ids in exam_sets.items()}, split_sha256=split_hashes,
            protocol="10 real ED-to-ES frames; train endpoint labels only; fixed ED endocardial indices",
            point_order=["apex_proxy", "base_image_left", "base_image_right"],
            reference="EchoXFlow software contours; estimated ED/ES; not expert anatomical landmark annotations",
            samples=prepared, exclusions=excluded,
        )
        manifest.update(cycle_protocol_sha256=file_sha(args.cycle_protocol),
                        common_cycle_sequences=len(protocol["records"]),
                        backbone_condition="public DINOv2 ViT-S/14; guided-DINOv2 unavailable")
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        destination.rename(args.output)
    print(json.dumps(dict(output=str(args.output), counts=manifest["counts"], exam_counts=manifest["exam_counts"],
                          exclusions=dict(Counter(r["reason"] for r in excluded))), ensure_ascii=False))


if __name__ == "__main__":
    main()
