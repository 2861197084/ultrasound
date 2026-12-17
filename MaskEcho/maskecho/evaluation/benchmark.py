"""整周期模型的预热和三遍原生推理计时，排除读取与指标开销。"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from maskecho.data.datasets import ReferenceDataset
from maskecho.utils.progress import Progress


@torch.inference_mode()
def benchmark_sequence(tracker, dataset, device, *, progress="auto", progress_interval=30.0):
    """原生CPU输入到CPU轨迹；中层查询，前三视频预热，完整划分三遍。"""

    split = dataset.records[0]["split"]
    references = ReferenceDataset(dataset.root, split)
    lookup = {r["id"]: i for i, r in enumerate(references.records)}
    order = sorted(range(len(dataset)), key=lambda i: dataset.records[i]["id"])

    def prepare(index):
        sample = dataset[index]
        reference = references[lookup[sample["id"]]]
        source = int(np.flatnonzero(reference["frame_indices"] == 0)[0])
        keep = (reference["wall_layer"] == 2) & reference["in_sector"][source].astype(bool)
        keep &= reference["in_sector"][reference["frame_indices"] != 0].any(0)
        query = reference["points_px"][source, keep]
        return (
            torch.as_tensor(sample["images"]),
            torch.as_tensor(query).float(),
            torch.as_tensor(sample["sector_mask"]),
            torch.as_tensor(sample["timestamps"]),
        )

    def infer(video, query, sector, timestamps):
        output = tracker(video, query, sector, timestamps=timestamps.to(device))
        return output["points"].cpu().numpy()

    rows = {i: dict(id=dataset.records[i]["id"], seconds=[]) for i in order}
    with Progress(
        len(order[:3]) + 3 * len(order),
        "Native benchmark",
        mode=progress,
        interval=progress_interval,
        multiline=True,
    ) as display:
        for index in order[:3]:
            infer(*prepare(index))
            display.update(phase="warmup")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for repeat in range(3):
            measured = 0.0
            for count, index in enumerate(order, 1):
                inputs = prepare(index)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                prediction = infer(*inputs)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                if not np.isfinite(prediction).all() or not np.allclose(
                    prediction[0], inputs[1].numpy(), atol=1e-5, rtol=0
                ):
                    raise ValueError("Nonfinite prediction or nonidentity query frame")
                rows[index].update(frames=len(inputs[0]), query_points=len(inputs[1]))
                rows[index]["seconds"].append(elapsed)
                measured += elapsed
                display.update(phase=f"pass{repeat + 1}/3", mean=f"{measured / count:.3f}s/video")
            message = json.dumps(dict(benchmark_pass=repeat + 1, videos=len(order)))
            if progress == "off":
                print(message, flush=True)
            else:
                display.write(message)
    rows = list(rows.values())
    for row in rows:
        row["mean_seconds"] = float(np.mean(row["seconds"]))
    props = torch.cuda.get_device_properties(device)
    return dict(
        split=split,
        task="cycle_midwall",
        repeats=3,
        batch_size=1,
        warmup_ids=[dataset.records[i]["id"] for i in order[:3]],
        videos=rows,
        timing="prepared CPU native input to CPU prediction; includes transfers/features/tracking; excludes disk and metrics",
        ait_seconds=float(np.mean([r["mean_seconds"] for r in rows])),
        milliseconds_per_frame=1000 * sum(r["mean_seconds"] for r in rows) / sum(r["frames"] for r in rows),
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        gpu=dict(name=props.name, uuid=str(props.uuid)),
        torch_version=torch.__version__,
        resolution=448,
        precision="native BF16 autocast / FP32 coordinates",
        encode_chunk_size=tracker.motion.cfg.get("encode_chunk_size", 1),
    )
