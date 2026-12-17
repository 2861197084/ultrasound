"""只读查看训练进度，或用固定权重定位运动误差、标定成对形变。"""

from __future__ import annotations

import argparse
from pathlib import Path

from maskecho.utils.progress import add_progress_arguments


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    progress = commands.add_parser("progress", help="只读查看最近训练的进度、损失和验证趋势")
    progress.add_argument("runs", type=Path, nargs="*", help="训练目录，默认最近更新历史的三组")
    progress.add_argument("--watch", action="store_true", help="每两秒刷新，按 Ctrl+C 退出查看")
    paired = commands.add_parser("paired-warp", help="只用训练划分标定形变损失权重")
    temporal = commands.add_parser("temporal", help="三张标注的双向 GRU 时序头干预")
    aggregation = commands.add_parser("aggregation", help="可靠性聚合开关和冻结基线对照")
    pairs = commands.add_parser("pairs", help="帧对原型的输入敏感性")
    mechanism = commands.add_parser("mechanism", help="固定几何缓存下的校正和梯度诊断")
    analytic = commands.add_parser("analytic", help="解析形状下的校准器诊断")
    for sub in (paired, temporal, aggregation, pairs, mechanism):
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--output-dir", required=True)
        sub.add_argument("--device", default="cuda:0")
    for sub in (temporal, aggregation):
        sub.add_argument("--comparison-checkpoint", required=True, help="同预算的对照模型")
    add_progress_arguments(aggregation)
    mechanism.add_argument(
        "--tasks",
        nargs="+",
        choices=("geometry", "gradients", "failures"),
        default=["geometry", "gradients", "failures"],
    )
    mechanism.add_argument("--scope", choices=("preview", "validation"), default="validation")
    mechanism.add_argument("--selection-file", required=True, help="帧对诊断的样本选择 JSON")
    mechanism.add_argument("--failure-file", help="失败案例的配对统计 JSON")
    mechanism.add_argument("--target-traversal", type=int, default=30)
    mechanism.add_argument("--predictions-dir", help="检查点已有的逐视频提议网格")
    analytic.add_argument("--config", default="configs/model/correction.json")
    analytic.add_argument("--cg-steps", type=int)
    analytic.add_argument("--cg-rtol", type=float)
    analytic.add_argument("--run-dir")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "progress":
        from maskecho.diagnostics.training import show_progress

        try:
            return show_progress(args.runs, watch=args.watch)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
    if args.command == "paired-warp":
        from maskecho.diagnostics.paired_warp import paired_gradient_calibration

        return paired_gradient_calibration(args)
    if args.command == "temporal":
        from maskecho.diagnostics.temporal import temporal_diagnostic

        return temporal_diagnostic(args)
    if args.command == "aggregation":
        from maskecho.diagnostics.aggregation import aggregation_diagnostic

        return aggregation_diagnostic(args)
    if args.command == "pairs":
        from maskecho.diagnostics.pairwise import pairwise_diagnostic

        return pairwise_diagnostic(args)
    if args.command == "mechanism":
        if "failures" in args.tasks and not args.failure_file:
            parser.error("--failure-file is required to diagnose failures")
        from maskecho.diagnostics.mechanism import mechanism_diagnostic

        return mechanism_diagnostic(args)
    from maskecho.diagnostics.analytic import analytic_diagnostic

    return analytic_diagnostic(args)


if __name__ == "__main__":
    main()
