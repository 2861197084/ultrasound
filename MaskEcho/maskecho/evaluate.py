"""从固定检查点执行整周期、仿真、推理计时或帧对验证。"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from maskecho.data.datasets import SparseMaskDataset
from maskecho.data.geometry_cache import GeometryCache, prototype_samples
from maskecho.data.synthetic_camus import SyntheticCAMUSDataset
from maskecho.evaluation.benchmark import benchmark_sequence
from maskecho.evaluation.cycle import evaluate_sequence
from maskecho.evaluation.external import evaluate_external
from maskecho.evaluation.pairwise import evaluate
from maskecho.evaluation.statistics import paired_intervals
from maskecho.models.tracker import MaskEchoTracker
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
    pairs = commands.add_parser("pairs", help="独立验证帧对原型")
    for sub in (cycle, benchmark, synthetic, pairs):
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--output-dir", required=True)
        sub.add_argument("--device", default="cuda:0")
        if sub is not pairs:
            add_progress_arguments(sub)
    for sub in (cycle, benchmark):
        sub.add_argument("--split", choices=("validation", "test"), default="validation")
    for sub in (cycle, synthetic):
        sub.add_argument("--complete-metrics", action="store_true", help="增加大位移分层与检查级区间")
        sub.add_argument("--compare", help="基准评测 JSON，计算当前减去基准的配对差")
    add_cycle_evaluation(cycle)
    synthetic.add_argument("--variant", choices=("clean", "artifact"), required=True)
    synthetic.add_argument("--synthetic-root", default=str(ROOT.parent / "data/synthetic_camus"))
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
    dataset = SyntheticCAMUSDataset(args.synthetic_root, variant=args.variant)
    info.update(
        dataset="Synthetic CAMUS",
        variant=args.variant,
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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "cycle":
        validate_cycle_arguments(parser, args)
    device = torch.device(args.device)
    tracker = MaskEchoTracker.from_checkpoint(ROOT / args.checkpoint, device)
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
    if args.command == "synthetic":
        result = run_external_evaluation(args, tracker, device, output, info)
        filename = f"synthetic_{args.variant}.json"
    else:
        result = run_cycle_evaluation(args, tracker, cfg, device, root, output, info)
        filename = f"{args.split}.json"
    if args.compare:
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
