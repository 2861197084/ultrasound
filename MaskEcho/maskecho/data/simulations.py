"""从两套独立仿真发布物读取图像与已知运动，统一为正方形物理视野。"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt, map_coordinates

from maskecho.utils.experiment import ROOT, sha256


class SyntheticCAMUSDataset:
    """完整原始序列、180 个已知运动点，时间仅为 [0,1] 归一化帧索引。"""

    name = "Synthetic CAMUS"

    def __init__(self, raw_root=ROOT.parent / "data/synthetic_camus", variant="clean", image_size=448):
        if variant not in ("clean", "artifact"):
            raise ValueError("Synthetic CAMUS variant must be clean or artifact")
        if not isinstance(image_size, int) or image_size < 2:
            raise ValueError("image_size must be an integer of at least two")
        self.root, self.variant, self.image_size = Path(raw_root), variant, image_size
        manifest_path = self.root / "manifest.json"
        self.fingerprint = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if not manifest["complete"]:
            raise ValueError("Synthetic CAMUS source manifest is incomplete")
        pattern = re.compile(r"(patient\d{3})(_with_artifacts)?\.mat")
        groups = {"clean": {}, "artifact": {}}
        for entry in manifest["files"]:
            match = pattern.fullmatch(entry["name"])
            if match is None:
                raise ValueError(f"Unexpected Synthetic CAMUS source file: {entry['name']}")
            kind = "artifact" if match[2] else "clean"
            patient = match[1]
            if patient in groups[kind]:
                raise ValueError(f"Duplicate Synthetic CAMUS sample: {entry['name']}")
            groups[kind][patient] = dict(entry, id=patient, exam_id=patient)
        if not groups["clean"] or groups["clean"].keys() != groups["artifact"].keys():
            raise ValueError("Clean and artifact variants must contain the same cases")
        self.records = [groups[variant][patient] for patient in sorted(groups[variant])]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.root / record["name"]
        digest = sha256(path)
        if digest != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Synthetic CAMUS source checksum mismatch: {path}")
        bmode = loadmat(path, simplify_cells=True)["bmode"]
        frames = np.asarray(bmode["imgs"], dtype=np.float64)
        mesh = np.asarray(bmode["meshes"], dtype=np.float64)
        if frames.ndim != 3:
            raise ValueError(f"Expected HWT simulation images: {path}")
        length = frames.shape[-1]
        ed, es = int(bmode["id_ED"]) - 1, int(bmode["id_ES"]) - 1
        if ed != 0 or not 0 < es < length:
            raise ValueError(f"Expected ED at the first frame and a subsequent ES: {path}")

        native_x = np.asarray(bmode["grid"]["x"], dtype=np.float64)
        native_z = np.asarray(bmode["grid"]["z"], dtype=np.float64)
        return _cartesian_sample(
            frames,
            mesh,
            native_x,
            native_z,
            self.image_size,
            video_id=record["id"],
            group=record["exam_id"],
            es=es,
            source=dict(
                source_file=str(path),
                source_sha256=digest,
                manifest_sha256=self.fingerprint,
                variant=self.variant,
                native_unit="m",
            ),
        )


class AlessandriniDataset:
    """七种厂商纹理、五种运动。只读取四腔心，不将厂商变体视为独立病例。"""

    name = "Alessandrini"
    variant = "a4c"
    motions = ("laddist", "ladprox", "lcx", "normal", "rca")
    archive_sha256 = "5efe377bb11eb5b328b17ffe55821190bf23eec485dcec3653532c8c307df7e1"

    def __init__(self, raw_root=ROOT.parent / "data/alessandrini", image_size=448):
        self.image_size = image_size
        manifest_path = Path(raw_root) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.fingerprint = sha256(manifest_path)
        self.path = Path(raw_root) / "database_2d_simulations_uffc.zip"
        self.digest = sha256(self.path)
        if (
            manifest["doi"] != "10.48804/XRJQK2"
            or manifest["filename"] != self.path.name
            or self.digest != self.archive_sha256
            or manifest["sha256"] != self.digest
            or self.path.stat().st_size != 962901759
            or manifest["md5"] != "b2579b72e1da983c4bfc3dea802159d6"
        ):
            raise ValueError("Alessandrini archive differs from release 1.0")
        with zipfile.ZipFile(self.path) as archive:
            names = archive.namelist()
        prefixes = sorted(
            n.rsplit("/", 1)[0] for n in names if n.endswith("/ground_truth.mat") and "/A4C/" in n
        )
        vendors = {p.split("/")[-3] for p in prefixes}
        expected = sorted(
            f"database_2d_simulations_uffc/data/{vendor}/A4C/{motion}"
            for vendor in vendors
            for motion in self.motions
        )
        if len(vendors) != 7 or prefixes != expected or manifest["a4c"] != expected:
            raise ValueError("Incomplete or duplicate Alessandrini vendor-motion grid")
        self.records = expected

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        prefix = self.records[index]
        vendor, _, motion = prefix.split("/")[-3:]
        with zipfile.ZipFile(self.path) as archive:

            def read(name):
                stream = io.BytesIO(archive.read(f"{prefix}/{name}.mat"))
                return loadmat(stream, simplify_cells=True)

            frames = read("im_sim")["im_sim"]
            mesh = read("ground_truth")["X_gt"]
            info = read("info")["info"]
        if frames.dtype != np.uint8:
            raise ValueError(f"Expected 8-bit B-mode data: {prefix}")
        # 原包 x/y 网格和 X_gt 的 x/z 分量均为毫米。内部几何函数以米为输入。
        return _cartesian_sample(
            frames,
            mesh / 1000,
            info["x"] / 1000,
            info["y"] / 1000,
            self.image_size,
            video_id=f"{vendor}/{motion}",
            group=motion,
            es=None,
            source=dict(
                source_file=str(self.path),
                source_sha256=self.digest,
                manifest_sha256=self.fingerprint,
                variant=self.variant,
                archive_prefix=prefix,
                vendor=vendor,
                motion=motion,
                native_unit="mm",
            ),
        )


def _cartesian_sample(frames, mesh, native_x, native_z, image_size, *, video_id, group, es, source):
    """物理坐标输入用米，评测输出用毫米。组内视频先平均，再对组等权。"""
    path = source.get("archive_prefix", source["source_file"])
    if not isinstance(image_size, int) or image_size < 2:
        raise ValueError("image_size must be an integer of at least two")
    if frames.ndim != 3 or frames.shape[-1] < 2 or mesh.shape != (180, 3, frames.shape[-1]):
        raise ValueError(f"Unexpected simulation image or mesh layout: {path}")
    # Alessandrini 有四段 lcx 的非中层点在部分时刻整点缺失。保留原始 NaN，按点帧排除。
    present = np.isfinite(mesh).all(axis=1)
    if not present.all() and (
        source.get("motion") != "lcx"
        or not np.isnan(mesh).all(axis=1)[~present].all()
        or not present[:, 0].all()
        or not present[72:108].all()
    ):
        raise ValueError(f"Unexpected missing simulation coordinates: {path}")
    if np.any(mesh[:, 1][present] != 0):
        raise ValueError(f"Expected planar x/z coordinates: {path}")
    length = frames.shape[-1]
    if native_x.shape != (frames.shape[1],) or native_z.shape != (frames.shape[0],):
        raise ValueError(f"Cartesian grid dimensions disagree with images: {path}")
    for axis in (native_x, native_z):
        if (
            len(axis) < 2
            or not np.isfinite(axis).all()
            or not (np.diff(axis) > 0).all()
            or not np.allclose(np.diff(axis), axis[1] - axis[0], rtol=0, atol=1e-12)
        ):
            raise ValueError(f"Expected an increasing equally spaced Cartesian grid: {path}")
    lower = np.array([native_x[0], native_z[0]])
    upper = np.array([native_x[-1], native_z[-1]])
    side = float((upper - lower).max())
    origin = (lower + upper - side) / 2
    spacing = side / (image_size - 1)
    pixel_to_mm = np.array(
        [[spacing * 1000, 0, origin[0] * 1000], [0, spacing * 1000, origin[1] * 1000], [0, 0, 1]]
    )
    yy, xx = np.mgrid[:image_size, :image_size]
    physical = np.stack((xx, yy), axis=-1) * spacing + origin
    # MAT 没有扇区参数；有效域是原 Cartesian 矩形，方形补零区不算有效像素。
    sector = ((physical >= lower - 1e-12) & (physical <= upper + 1e-12)).all(-1)
    coordinates = np.stack(
        (
            (physical[..., 1] - native_z[0]) / (native_z[1] - native_z[0]),
            (physical[..., 0] - native_x[0]) / (native_x[1] - native_x[0]),
        )
    )
    images = np.empty((length, 1, image_size, image_size), dtype=np.uint8)
    replacements, clipped_pixels = [], 0
    for t in range(length):
        frame = frames[..., t]
        if frames.dtype == np.uint8:
            sampled = map_coordinates(frame.astype(np.float64), coordinates, order=1, mode="nearest")
            images[t, 0] = np.where(sector, np.rint(sampled), 0).astype(np.uint8)
            continue
        invalid = ~np.isfinite(frame)
        if invalid.all():
            raise ValueError(f"Synthetic CAMUS frame {t} contains no finite pixels: {path}")
        finite = frame[~invalid]
        if finite.min() < -1e-12 or finite.max() > 1 + 1e-12:
            raise ValueError(f"Synthetic CAMUS intensity is outside the normalized range: {path}")
        clipped_pixels += int(((finite < 0) | (finite > 1)).sum())
        if invalid.any():
            nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
            frame = frame.copy()
            frame[invalid] = frame[nearest[0][invalid], nearest[1][invalid]]
            replacements.append(dict(frame_index=t, row_column=np.argwhere(invalid).tolist()))
        sampled = map_coordinates(np.clip(frame, 0, 1), coordinates, order=1, mode="nearest")
        images[t, 0] = np.where(sector, np.rint(sampled * 255), 0).astype(np.uint8)

    points_m = mesh[:, [0, 2], :].transpose(2, 0, 1)
    valid = present.T & ((points_m >= lower) & (points_m <= upper)).all(-1)
    preprocessing = dict(
        **source,
        native_image_shape=list(frames.shape),
        native_extent_m=[lower.tolist(), upper.tolist()],
        image_size=image_size,
        origin_m=origin.tolist(),
        spacing_m=spacing,
        image_support="native_cartesian_rectangle_with_square_zero_padding",
        interpolation="bilinear_in_physical_coordinates",
        nonfinite_policy="uint8" if frames.dtype == np.uint8 else "nearest_finite_spatial_pixel_per_frame",
        nonfinite_pixel_count=sum(len(item["row_column"]) for item in replacements),
        missing_reference_positions=int((~present).sum()),
        nonfinite_pixels=replacements,
        rounding_clipped_pixel_count=clipped_pixels,
        intensity_policy="uint8" if frames.dtype == np.uint8 else "clip_0_1_then_round_255",
        query_frame_index=0,
        time_axis="normalized_frame_index_0_1_not_seconds",
        fps=None,
        ed2_index=None,
        point_layout="five_contiguous_layers_of_36_points; coordinates_x_z_in_metres",
    )
    return dict(
        id=video_id,
        exam_id=group,
        images=images,
        timestamps=np.linspace(0, 1, length, dtype=np.float64),
        sector_mask=sector,
        pixel_to_mm=pixel_to_mm,
        mm_to_pixel=np.linalg.inv(pixel_to_mm),
        points_mm=points_m * 1000,
        points_px=((points_m - origin) / spacing).astype(np.float32),
        in_sector=valid,
        wall_layer=np.repeat(np.arange(5, dtype=np.int64), 36),
        es_index=es,
        preprocessing=preprocessing,
    )
