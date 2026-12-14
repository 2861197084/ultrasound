"""固定权重下分离图像输入、几何观测和运动原型的失败位置。"""

from __future__ import annotations

import json

import numpy as np
import torch

from maskecho.data.geometry_cache import (
    GeometryCache,
    prototype_samples,
    training_targets,
)
from maskecho.evaluation.pairwise import point_metrics, validation_references
from maskecho.geometry.calibration import apply_geometry, observation_tensors
from maskecho.geometry.correction import GeometryCorrector
from maskecho.geometry.grid import track_points
from maskecho.geometry.observations import wall_observation
from maskecho.losses.motion import (
    MotionLoss,
    dense_mapping,
    folding_fraction,
    image_coordinates,
)
from maskecho.models.tracker import MaskEchoTracker
from maskecho.training.pairwise_steps import training_inputs
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)


@torch.no_grad()
def predict_pair(model, source, target, sector, device, training_pair=False):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if training_pair:
            return model(source, target, sector)[0].float()
        # 与验证器相同的逐帧编码；bf16 下拼成 batch=2 可能改变舍入结果。
        return model.decode(model.encode(source), model.encode(target), sector)[0].float()


def pairwise_diagnostic(args):
    device = torch.device(args.device)
    tracker = MaskEchoTracker.from_checkpoint(ROOT / args.checkpoint, device)
    model, cfg = tracker.motion, tracker.motion.cfg
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT / cfg["data_root"], ROOT / args.output_dir
    train, train_records = prototype_samples(root, "train", cfg["train_exams"], cfg["seed"])
    validation, validation_records = prototype_samples(
        root, "validation", cfg["validation_exams"], cfg["seed"]
    )
    baseline = (ROOT / args.checkpoint).parent
    preview_ids = [s["id"] for s in json.loads((baseline / "review/selection.json").read_text())["samples"]]
    by_id = {s["id"]: s for s in validation}
    previews = [by_id[key] for key in preview_ids]
    exam_ids = sorted({s["exam_id"] for s in train})
    selected_exams = sorted(np.random.default_rng(0).choice(exam_ids, 8, replace=False).tolist())
    selected_train = [s for s in train if s["exam_id"] in selected_exams]
    samples = previews + selected_train
    cache = GeometryCache(cfg, root)
    cache.prepare(samples, device)
    geometries = {s["id"]: cache.load(s) for s in samples}
    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(ROOT / args.checkpoint),
        backbone_sha256=sha256(ROOT / cfg["backbone_weights"]),
        geometry_sha256=sha256(ROOT / cfg["geometry_checkpoint"]),
        data_fingerprint=json.loads((root / "manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root / "training" / f"{s['id']}.npz") for s in samples},
        geometry_fingerprint=cache.fingerprint,
        preview_ids=preview_ids,
        selected_train_exams=selected_exams,
        train_records=train_records,
        validation_records=validation_records,
        gradient_target_epoch_zero_based=29,
        supervision={s["id"]: s["mask_frame_indices"].tolist() for s in samples},
        reference_use="仅六段验证视频的点误差评估；梯度诊断不读取训练点参考",
    )
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    references = validation_references(root, preview_ids)
    corrector = GeometryCorrector(**dict(cfg["correction"], step_safeguard=False))
    coordinates = image_coordinates(448, device)
    sensitivity, geometry_rows, gradient_rows = [], [], []
    for sample in previews:
        images, sector, masks, roi, distance, geometry = training_inputs(
            sample, geometries[sample["id"]], device
        )
        reference = references[sample["id"]]
        lookup = {int(t): i for i, t in enumerate(reference["frame_indices"])}
        origin = lookup[0]
        queries = torch.from_numpy(reference["points_px"][origin]).to(device).float()
        same = predict_pair(model, images[:1], images[:1], sector, device)
        same_points = track_points(same, queries).cpu().numpy()
        true_geometry = {
            int(t): observation_tensors(wall_observation(mask[0], sample["sector_mask"]), device)
            for t, mask in zip(sample["mask_frame_indices"], sample["masks"])
        }
        self_metrics = point_metrics(same_points, reference, origin, sample["pixel_to_mm"], origin)
        for t in sample["mask_frame_indices"][1:]:
            t = int(t)
            grid = predict_pair(model, images[:1], images[t : t + 1], sector, device)
            points = track_points(grid, queries).cpu().numpy()
            difference = dense_mapping(grid - same, coordinates) - coordinates
            transform = torch.as_tensor(sample["pixel_to_mm"][:2, :2], device=device, dtype=torch.float32)
            millimeters = difference @ transform.T
            response = torch.linalg.vector_norm(millimeters[masks[0][0, 0].bool()], dim=-1).mean().item()
            sensitivity.append(
                dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    frame=t,
                    ed_self_epe_mm=self_metrics["epe_mm"],
                    target_input_response_mm=response,
                    actual_target=point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], origin),
                    replaced_target_with_ed=point_metrics(
                        same_points, reference, lookup[t], sample["pixel_to_mm"], origin
                    ),
                )
            )
            geometry_rows.append(
                dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    frame=t,
                    mode="proposal",
                    **point_metrics(points, reference, lookup[t], sample["pixel_to_mm"], origin),
                    folding_fraction=folding_fraction(grid, masks[0]),
                )
            )
            for name, source, target in (
                ("predicted_geometry", geometry[0], geometry[t]),
                ("three_true_masks_diagnostic", true_geometry[0], true_geometry[t]),
            ):
                with torch.no_grad():
                    corrected, status = apply_geometry(grid, source, target, corrector, sector[0, 0])
                geometry_rows.append(
                    dict(
                        id=sample["id"],
                        exam_id=sample["exam_id"],
                        frame=t,
                        mode=name,
                        **point_metrics(
                            track_points(corrected, queries).cpu().numpy(),
                            reference,
                            lookup[t],
                            sample["pixel_to_mm"],
                            origin,
                        ),
                        folding_fraction=folding_fraction(corrected, masks[0]),
                        solver=status,
                    )
                )
        print(
            json.dumps(dict(diagnosed_preview=sample["id"], ed_self_epe_mm=self_metrics["epe_mm"])),
            flush=True,
        )
    loss_fn = MotionLoss(cfg["loss"]).to(device)
    for sample in selected_train:
        images, sector, masks, roi, distance, geometry = training_inputs(
            sample, geometries[sample["id"]], device
        )
        for t in training_targets(sample, 29, cfg["seed"]):
            grid = (
                predict_pair(model, images[:1], images[t : t + 1], sector, device, training_pair=True)
                .detach()
                .requires_grad_(True)
            )
            _, components = loss_fn(
                grid,
                images[:1],
                images[t : t + 1],
                masks[0],
                masks.get(t),
                sector,
                roi,
                distance,
                geometry[0],
                geometry[t],
                return_components=True,
            )
            # 每项包括实际权重和 /4 微批累积；比较对象为同一预测控制网格。
            gradients = {
                name: torch.autograd.grad(components[name] / 4, grid, retain_graph=True)[0].detach().flatten()
                for name in ("image", "mask", "boundary")
            }
            pairs = (("image", "mask"), ("image", "boundary"), ("mask", "boundary"))
            cosines = {}
            for left, right in pairs:
                denominator = gradients[left].norm() * gradients[right].norm()
                cosines[f"{left}_{right}"] = (
                    float(gradients[left] @ gradients[right] / denominator) if denominator > 0 else None
                )
            gradient_rows.append(
                dict(
                    id=sample["id"],
                    exam_id=sample["exam_id"],
                    frame=t,
                    labeled_time=t in masks,
                    weighted_loss_per_microbatch={
                        name: float(value.detach() / 4) for name, value in components.items()
                    },
                    gradient_l2={name: float(value.norm()) for name, value in gradients.items()},
                    gradient_rms={
                        name: float(value.square().mean().sqrt()) for name, value in gradients.items()
                    },
                    gradient_cosine=cosines,
                )
            )
        print(json.dumps(dict(diagnosed_training_video=sample["id"])), flush=True)
    write_json(
        output / "diagnostics.json",
        dict(
            input_sensitivity=sensitivity,
            geometry_substitution=geometry_rows,
            weighted_grid_gradients=gradient_rows,
            test_evaluated=False,
            selected_train_exams=selected_exams,
            preview_ids=preview_ids,
            interpretation="真实 mask 几何替换仅限允许的锚点；输入替换衡量敏感性；梯度大小及夹角不单独证明因果",
        ),
    )
    print(
        json.dumps(
            dict(
                completed=True,
                previews=len(previews),
                gradient_exams=len(selected_exams),
                gradient_videos=len(selected_train),
                gradient_pairs=len(gradient_rows),
            )
        ),
        flush=True,
    )
