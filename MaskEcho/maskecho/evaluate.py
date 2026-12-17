"""从固定检查点执行整周期、仿真、推理计时或帧对验证。"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from maskecho.data.datasets import SparseMaskDataset
from maskecho.data.geometry_cache import GeometryCache, prototype_samples
from maskecho.data.hmcqu import ARCHIVE_SHA256, HMCQURegionDataset
from maskecho.data.simulations import AlessandriniDataset, SyntheticCAMUSDataset
from maskecho.evaluation.benchmark import benchmark_sequence
from maskecho.evaluation.cycle import evaluate_sequence
from maskecho.evaluation.external import evaluate_external
from maskecho.evaluation.pairwise import evaluate
from maskecho.evaluation.region import evaluate_regions
from maskecho.evaluation.statistics import paired_intervals
from maskecho.models.fusion import load_fusion
from maskecho.models.segmentation import GeometryPredictor
from maskecho.models.tracker import MaskEchoTracker
from maskecho.utils.config import add_motion_fit_arguments, parse_motion_fit
from maskecho.utils.experiment import (
    ROOT,
    provenance,
    save_run,
    sha256,
    source_files,
    write_json,
)
from maskecho.utils.progress import add_progress_arguments


def add_cycle_evaluation(parser):
    parser.add_argument("--calibration-diagnostic", action="store_true")
    parser.add_argument("--calibration-time-links", choices=("on", "off", "both"), default="on")
    parser.add_argument("--calibration-device", choices=("cpu",), help="忙碌GPU上的校准求解可独立转到CPU")
    parser.add_argument(
        "--calibration-factorial",
        action="store_true",
        help="固定提议的目标mask残差×时间连接四格对照，另含匹配的分块求解",
    )
    parser.add_argument("--calibration-normalization", choices=("legacy", "initial"))
    parser.add_argument(
        "--calibration-lambda-d", type=float, help="仅校准诊断使用的近端权重；不改变检查点中的训练配置"
    )
    parser.add_argument(
        "--common-label-roots",
        nargs="+",
        metavar="DATA_ROOT",
        help="至少两个已冻结数据根目录；共同未标注帧排除所有标注并集",
    )
    comparison_kind = parser.add_mutually_exclusive_group()
    comparison_kind.add_argument(
        "--label-position-comparison",
        action="store_true",
        help="允许--compare两组标注位置不同，强制核对共同未标注集合",
    )
    comparison_kind.add_argument(
        "--label-budget-comparison",
        action="store_true",
        help="比较三张与保留原三张的五张mask，强制核对共同未标注集合",
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cycle = commands.add_parser("cycle", help="整周期心肌点追踪，可选校准和配对比较")
    benchmark = commands.add_parser("benchmark", help="整周期正常推理计时")
    synthetic = commands.add_parser("synthetic", help="Synthetic CAMUS 已知运动参考")
    alessandrini = commands.add_parser("alessandrini", help="七种设备纹理的四腔心仿真")
    hmcqu = commands.add_parser("hmcqu", help="HMC-QU 首帧区域传播")
    pairs = commands.add_parser("pairs", help="独立验证帧对原型")
    for sub in (cycle, benchmark, synthetic, alessandrini, hmcqu, pairs):
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--output-dir", required=True)
        sub.add_argument("--device", default="cuda:0")
        add_progress_arguments(sub)
        if sub is not pairs:
            add_motion_fit_arguments(sub)
            sub.add_argument("--motion-fusion", help="从训练区域拟合的位移融合系数 JSON")
            sub.add_argument("--motion-wall-checkpoint", help="用同一训练集的分割器为首帧纹理加权")
            sub.add_argument(
                "--motion-wall-stage",
                choices=("texture", "local"),
                help="只在纹理匹配或局部拟合阶段使用分割概率，默认两处均用",
            )
            sub.add_argument("--motion-wall-normal", action="store_true", help="沿预测心肌壁弱化网络锚点")
            sub.add_argument("--motion-bidirectional", action="store_true", help="双向跟踪并对齐到首帧网格")
    for sub in (cycle, benchmark):
        sub.add_argument("--split", choices=("validation", "test"), default="validation")
    for sub in (cycle, synthetic, alessandrini):
        sub.add_argument("--complete-metrics", action="store_true", help="增加大位移分层与检查级区间")
        sub.add_argument("--compare", help="基准评测 JSON，计算当前减去基准的配对差")
    add_cycle_evaluation(cycle)
    synthetic.add_argument("--variant", choices=("clean", "artifact"), required=True)
    synthetic.add_argument("--synthetic-root", default=str(ROOT.parent / "data/synthetic_camus"))
    alessandrini.add_argument("--synthetic-root", default=str(ROOT.parent / "data/alessandrini"))
    hmcqu.add_argument("--raw-root", default=str(ROOT.parent / "data/hmcqu"))
    pairs.add_argument("--safeguard", action="store_true")
    pairs.add_argument("--modes", nargs="+", choices=("identity", "proposal", "corrected", "safeguarded"))
    return parser


def validate_cycle_arguments(parser, args):
    if (
        args.calibration_time_links != "on"
        or args.calibration_lambda_d is not None
        or args.calibration_device
        or args.calibration_factorial
        or args.calibration_normalization
    ) and not args.calibration_diagnostic:
        parser.error("Calibration overrides require --calibration-diagnostic")
    if args.calibration_factorial and (
        args.calibration_time_links != "on" or args.calibration_normalization != "initial"
    ):
        parser.error(
            "Factorial comparison requires --calibration-normalization initial and no time-links override"
        )
    if (args.label_position_comparison or args.label_budget_comparison) and not (
        args.compare and args.common_label_roots
    ):
        parser.error("Label comparison requires --compare and --common-label-roots")


def run_pairwise_evaluation(args, tracker, cfg, device, root, output):
    samples, records = prototype_samples(
        root, "validation", cfg["validation_exams"], cfg.get("data_seed", cfg["seed"])
    )
    cache = GeometryCache(cfg, root)
    cache.prepare(samples, device)
    geometries = {s["id"]: cache.load(s) for s in samples}
    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(ROOT / args.checkpoint),
        validation_records=records,
        geometry_fingerprint=cache.fingerprint,
        safeguard=args.safeguard,
        modes=args.modes,
        data_fingerprint=json.loads((root / "manifest.json").read_text())["fingerprint"],
        data_sha256={s["id"]: sha256(root / "training" / f"{s['id']}.npz") for s in samples},
    )
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    result = evaluate(
        tracker.motion,
        samples,
        None,
        geometries,
        cfg,
        device,
        paired=True,
        output_dir=output / "predictions",
        safeguard=args.safeguard,
        modes=args.modes,
        progress=args.progress,
        progress_interval=args.progress_interval,
    )
    result.update(checkpoint_sha256=info["checkpoint_sha256"])
    write_json(output / "validation.json", result)
    print(
        json.dumps(dict(summary=result["summary"], solver_summary=result.get("solver_summary", {}))),
        flush=True,
    )


def run_cycle_evaluation(args, tracker, cfg, device, root, output, info):
    if args.calibration_lambda_d is not None:
        cfg["trajectory_correction"]["lambda_d"] = args.calibration_lambda_d
    if args.calibration_normalization:
        cfg["trajectory_correction"]["normalization"] = args.calibration_normalization
    info.update(
        split=args.split,
        calibration_diagnostic=args.calibration_diagnostic,
        calibration_temporal_links=args.calibration_time_links != "off",
        calibration_time_ablation=args.calibration_time_links == "both",
        calibration_factorial=args.calibration_factorial,
        calibration_device=args.calibration_device or str(device),
        complete_metrics=args.complete_metrics,
    )
    if args.common_label_roots:
        info["common_label_datasets"] = [
            {"root": str((ROOT / p).resolve()), "manifest_sha256": sha256(ROOT / p / "manifest.json")}
            for p in args.common_label_roots
        ]
    phase_calibration = args.calibration_diagnostic and cfg.get("calibration_mode") in (
        "cardiac_basis",
        "anchor_interpolation",
        "anchor_only",
    )
    dataset = SparseMaskDataset(root, args.split, include_phase_indices=phase_calibration)
    if phase_calibration:
        info["phase_indices_sha256"] = sha256(root / "phase_indices.json")
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    result = evaluate_sequence(
        tracker.motion,
        dataset,
        cfg,
        device,
        output_dir=output / "predictions",
        calibration_diagnostic=args.calibration_diagnostic,
        calibration_temporal_links=args.calibration_time_links != "off",
        calibration_device=args.calibration_device,
        calibration_time_ablation=args.calibration_time_links == "both",
        calibration_factorial=args.calibration_factorial,
        common_label_roots=[ROOT / p for p in args.common_label_roots] if args.common_label_roots else None,
        progress=args.progress,
        progress_interval=args.progress_interval,
        complete_metrics=args.complete_metrics,
    )
    return result


def run_external_evaluation(args, tracker, device, output, info):
    if args.command == "hmcqu":
        dataset = HMCQURegionDataset(args.raw_root)
        info.update(dataset="HMC-QU", archive_sha256=ARCHIVE_SHA256, archive=str(dataset.archive))
        output.mkdir(parents=True, exist_ok=False)
        save_run(output, info)
        return evaluate_regions(
            tracker,
            dataset,
            device,
            output / "predictions",
            progress=args.progress,
            progress_interval=args.progress_interval,
        )
    if args.command == "alessandrini":
        dataset = AlessandriniDataset(args.synthetic_root)
    else:
        dataset = SyntheticCAMUSDataset(args.synthetic_root, variant=args.variant)
    info.update(
        dataset=dataset.name,
        variant=dataset.variant,
        complete_metrics=args.complete_metrics,
        external_manifest_sha256=sha256(Path(args.synthetic_root) / "manifest.json"),
    )
    output.mkdir(parents=True, exist_ok=False)
    save_run(output, info)
    return evaluate_external(
        tracker,
        dataset,
        device,
        output / "predictions",
        progress=args.progress,
        progress_interval=args.progress_interval,
        complete_metrics=args.complete_metrics,
    )


def attach_wall_model(motion, checkpoint, wall_path, device):
    """只允许同队列、同五张监督训练的分割权重。测试时只看首帧图像。"""
    parent = json.loads((checkpoint.parent / "run.json").read_text())
    wall = json.loads((wall_path.parent / "run.json").read_text())
    digest = sha256(wall_path)
    selection = json.loads((wall_path.parent / "validation.json").read_text())["summary"]
    if digest != selection["checkpoint_sha256"] or wall.get("masks_per_video") != 5:
        raise ValueError("Expected the selected five-mask wall checkpoint")
    if parent["manifest_sha256"] != wall["manifest_sha256"]:
        raise ValueError("Wall and motion manifests differ")
    for split in ("train", "validation"):
        members = parent[f"{split}_records"]
        selected = [r["id"] for r in wall["supervision"][split]]
        if sorted(selected) != sorted([r["id"] for r in members] * 5) or any(
            parent["training_file_sha256"][r["id"]] != wall["data_sha256"][r["training_file"]]
            for r in members
        ):
            raise ValueError(f"Wall and motion cohorts differ for {split}")
    motion.wall_model = GeometryPredictor.from_checkpoint(wall_path, device)
    motion.cfg.update(motion_wall_checkpoint=str(wall_path), motion_wall_sha256=digest)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "cycle":
        validate_cycle_arguments(parser, args)
    fit = None
    if args.command != "pairs":
        try:
            fit = parse_motion_fit(args)
        except ValueError as exc:
            parser.error(str(exc))
        if fit and args.motion_fusion:
            parser.error("--motion-fusion uses the motion fit settings frozen during training")
        if args.motion_wall_checkpoint and (not fit or fit["mode"] != "texture"):
            parser.error("--motion-wall-checkpoint requires --motion-fit texture")
        if args.motion_wall_normal and (not args.motion_wall_checkpoint or fit["anchor"] <= 0):
            parser.error("--motion-wall-normal requires --motion-wall-checkpoint and a positive anchor")
        if args.motion_wall_stage and (
            not args.motion_wall_checkpoint or not fit.get("local_fit") or args.motion_wall_normal
        ):
            parser.error("--motion-wall-stage requires wall and local fits without a directional anchor")
        if args.motion_bidirectional and (not fit or fit["mode"] != "texture"):
            parser.error("--motion-bidirectional requires --motion-fit texture")
        if (fit or args.motion_fusion) and getattr(args, "calibration_diagnostic", False):
            parser.error("Motion fitting is image-only and cannot be combined with mask calibration")
    device = torch.device(args.device)
    tracker = MaskEchoTracker.from_checkpoint(ROOT / args.checkpoint, device)
    if fit:
        tracker.motion.cfg["motion_fit"] = fit
        if args.motion_bidirectional:
            tracker.motion.cfg["motion_bidirectional"] = True
        if args.motion_wall_checkpoint:
            attach_wall_model(
                tracker.motion, ROOT / args.checkpoint, ROOT / args.motion_wall_checkpoint, device
            )
            if args.motion_wall_normal:
                tracker.motion.cfg["motion_wall_normal"] = True
            if args.motion_wall_stage:
                tracker.motion.cfg["motion_wall_stage"] = args.motion_wall_stage
    if getattr(args, "motion_fusion", None):
        tracker.motion.cfg.update(load_fusion(ROOT / args.motion_fusion, ROOT / args.checkpoint))
    cfg = deepcopy(tracker.motion.cfg)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, output = ROOT / cfg["data_root"], ROOT / args.output_dir
    if args.command == "pairs":
        if cfg.get("sequence_mode"):
            parser.error("Use cycle for a sequence checkpoint")
        return run_pairwise_evaluation(args, tracker, cfg, device, root, output)
    if not cfg.get("sequence_mode"):
        parser.error("A sequence checkpoint is required")

    info = provenance(cfg, source_files())
    info.update(
        checkpoint_sha256=sha256(ROOT / args.checkpoint), manifest_sha256=sha256(root / "manifest.json")
    )
    if args.command == "benchmark":
        dataset = SparseMaskDataset(root, args.split)
        info.update(split=args.split)
        output.mkdir(parents=True, exist_ok=False)
        save_run(output, info)
        result = benchmark_sequence(
            tracker, dataset, device, progress=args.progress, progress_interval=args.progress_interval
        )
        result.update(checkpoint_sha256=info["checkpoint_sha256"], manifest_sha256=info["manifest_sha256"])
        write_json(output / "benchmark.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "videos"}), flush=True)
        return
    if args.command in ("synthetic", "alessandrini", "hmcqu"):
        result = run_external_evaluation(args, tracker, device, output, info)
        filename = f"synthetic_{args.variant}.json" if args.command == "synthetic" else f"{args.command}.json"
    else:
        result = run_cycle_evaluation(args, tracker, cfg, device, root, output, info)
        filename = f"{args.split}.json"
    if getattr(args, "compare", None):
        other = json.loads((ROOT / args.compare).read_text())
        result["comparison"] = paired_intervals(
            other["proposal"],
            result["proposal"],
            label_position_comparison=getattr(args, "label_position_comparison", False),
            label_budget_comparison=getattr(args, "label_budget_comparison", False),
        )
        result["comparison_source_sha256"] = sha256(ROOT / args.compare)
    result["checkpoint_sha256"] = info["checkpoint_sha256"]
    write_json(output / filename, result)
    print(json.dumps(result["proposal"]["summary"]), flush=True)


if __name__ == "__main__":
    main()
