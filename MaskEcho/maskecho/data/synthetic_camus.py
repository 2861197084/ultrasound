"""读取 Synthetic CAMUS 的清晰版或伪影版运动参考。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt, map_coordinates

from maskecho.utils.experiment import sha256


class SyntheticCAMUSDataset:
    """完整原始序列、180 个已知运动点，时间仅为 [0,1] 归一化帧索引。"""

    def __init__(self, raw_root="/root/ultrasound/data/synthetic_camus", variant="clean", image_size=448):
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
        if frames.ndim != 3 or frames.shape[-1] < 2 or mesh.shape != (180, 3, frames.shape[-1]):
            raise ValueError(f"Unexpected Synthetic CAMUS image or mesh layout: {path}")
        if not np.isfinite(mesh).all() or np.any(mesh[:, 1] != 0):
            raise ValueError(f"Expected finite two-dimensional x/z mesh coordinates: {path}")
        length = frames.shape[-1]
        ed, es = int(bmode["id_ED"]) - 1, int(bmode["id_ES"]) - 1
        if ed != 0 or not 0 < es < length:
            raise ValueError(f"Expected ED at the first frame and a subsequent ES: {path}")

        native_x = np.asarray(bmode["grid"]["x"], dtype=np.float64)
        native_z = np.asarray(bmode["grid"]["z"], dtype=np.float64)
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
        spacing = side / (self.image_size - 1)
        pixel_to_mm = np.array(
            [[spacing * 1000, 0, origin[0] * 1000], [0, spacing * 1000, origin[1] * 1000], [0, 0, 1]]
        )
        yy, xx = np.mgrid[: self.image_size, : self.image_size]
        physical = np.stack((xx, yy), axis=-1) * spacing + origin
        # MAT 没有扇区参数；有效域是原 Cartesian 矩形，方形补零区不算有效像素。
        sector = ((physical >= lower - 1e-12) & (physical <= upper + 1e-12)).all(-1)
        coordinates = np.stack(
            (
                (physical[..., 1] - native_z[0]) / (native_z[1] - native_z[0]),
                (physical[..., 0] - native_x[0]) / (native_x[1] - native_x[0]),
            )
        )
        images = np.empty((length, 1, self.image_size, self.image_size), dtype=np.uint8)
        replacements, clipped_pixels = [], 0
        for t in range(length):
            frame = frames[..., t]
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
        valid = ((points_m >= lower) & (points_m <= upper)).all(-1)
        preprocessing = dict(
            source_file=str(path),
            source_sha256=digest,
            manifest_sha256=self.fingerprint,
            variant=self.variant,
            native_image_shape=list(frames.shape),
            native_extent_m=[lower.tolist(), upper.tolist()],
            image_size=self.image_size,
            origin_m=origin.tolist(),
            spacing_m=spacing,
            image_support="native_cartesian_rectangle_with_square_zero_padding",
            interpolation="bilinear_in_physical_coordinates",
            nonfinite_policy="nearest_finite_spatial_pixel_per_frame",
            nonfinite_pixel_count=sum(len(item["row_column"]) for item in replacements),
            nonfinite_pixels=replacements,
            rounding_clipped_pixel_count=clipped_pixels,
            intensity_policy="clip_0_1_then_round_255",
            query_frame_index=ed,
            time_axis="normalized_frame_index_0_1_not_seconds",
            fps=None,
            ed2_index=None,
            point_layout="five_contiguous_layers_of_36_points; coordinates_x_z_in_metres",
        )
        return dict(
            id=record["id"],
            exam_id=record["exam_id"],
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
