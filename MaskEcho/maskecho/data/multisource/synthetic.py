"""按原始病例分组并配对 Synthetic CAMUS 两个影像版本。"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from maskecho.data.multisource.cache import choose_frames, image_sector, write_sample
from maskecho.data.synthetic_camus import SyntheticCAMUSDataset
from maskecho.geometry.coordinates import wall_mask
from maskecho.utils.experiment import sha256


def prepare_synthetic(args, previous):

    isolation = json.loads((args.reuse_root / "source_isolation.json").read_text())
    mapping = {p["ted_id"]: p for p in isolation["pairs"]}
    camus_splits = {
        name: split
        for split, filename in (("train", "training"), ("validation", "validation"), ("test", "testing"))
        for name in (args.raw.parent / "camus" / f"subgroup_{filename}.txt").read_text().split()
    }
    datasets = {v: SyntheticCAMUSDataset(args.raw, variant=v) for v in ("clean", "artifact")}
    if len(mapping) != 98 or any(len(d) != 98 for d in datasets.values()):
        raise ValueError("SyntheticCAMUS requires all 98 mapped cases in both variants")
    jobs = [(v, i) for i in range(98) for v in datasets]

    def process(job):
        variant, i = job
        data = datasets[variant][i]
        name = data["id"]
        indices = choose_frames(0, data["es_index"])
        # 原网格是五个连续的36点层；只栅格化两个端点，随即丢弃全部点坐标。
        masks = np.stack(
            [
                wall_mask(
                    data["points_px"][frame].reshape(5, 36, 2).transpose(1, 0, 2).reshape(-1, 2),
                    448,
                    np.ones((448, 448), bool),
                )
                for frame in indices[[0, -1]]
            ]
        )
        record = dict(
            id=f"synthetic_camus_{name}_{variant}",
            exam_id=f"synthetic_camus_{name}",
            sampling_group=f"synthetic_camus_{name}",
            variant=variant,
            dataset_id="synthetic_camus",
            split="train",
            original_split="not_released",
            source_camus_patient=mapping[name]["camus_id"],
            source_camus_original_split=camus_splits[mapping[name]["camus_id"]],
            mask_semantics="myocardium",
            raw_file=datasets[variant].records[i]["name"],
            raw_sha256=data["preprocessing"]["source_sha256"],
            decoded_sha256=hashlib.sha256(data["images"].tobytes()).hexdigest(),
            preprocessing=dict(data["preprocessing"], time_axis="native_frame_index_unknown_fps"),
            time_basis="native_frame_index_unknown_fps",
            phase_order=["ED", "ES"],
            endpoint_mask_origin="rasterized_ED_ES_mesh_layers; intermediate_mesh_and_correspondence_discarded",
        )
        # 原Cartesian有效域保留；灰阶非零扇区规则仍适用于实际图像覆盖。
        sector = image_sector(data["images"][indices]) & data["sector_mask"]
        result = write_sample(
            args.output,
            record,
            data["images"][indices],
            masks,
            indices,
            1.0,
            np.zeros((2, 448, 448), bool),
            sector=sector,
        )
        return result

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, record in enumerate(pool.map(process, jobs)):
            records.append(record)
            if (i + 1) % 20 == 0:
                print(f"SyntheticCAMUS {i + 1}/{len(jobs)}", flush=True)
    return records, dict(
        raw_manifest_sha256=sha256(args.raw / "manifest.json"),
        cases=98,
        variants=["clean", "artifact"],
        source_mapping_file=os.path.relpath(args.reuse_root / "source_isolation.json", args.output),
        source_mapping_sha256=sha256(args.reuse_root / "source_isolation.json"),
        license="Original Human Heart Project database terms; source_items.json and raw MAT files retained",
        audit=[dict(id=r["id"], excluded_reason=None) for r in records],
    )
