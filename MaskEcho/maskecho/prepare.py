"""准备 EchoXFlow 整周期数据、时相索引和多源稀疏标注缓存。"""

from __future__ import annotations

import argparse
from pathlib import Path

from maskecho.utils.experiment import ROOT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    echo = commands.add_parser("echoxflow", help="扫描转换，分开写入训练数据与评测参考")
    echo.add_argument("--config", type=Path, default=Path("configs/data/echoxflow_a4c_cycle5.json"))
    echo.add_argument("--output", type=Path, help="另选本项目内的数据根目录，不覆盖不兼容的缓存")
    phases = commands.add_parser("phases", help="仅从已有完整周期缓存导出时相")
    phases.add_argument("--data-root", type=Path, required=True)

    sources = commands.add_parser("multisource", help="准备一个多源预训练数据来源")
    sources.add_argument(
        "--source",
        required=True,
        choices=("echonet_dynamic", "camus", "cardiacudc", "synthetic_camus", "segrwma", "hmcqu"),
    )
    sources.add_argument(
        "--sampling", choices=("endpoints", "annotated"), required=True, help="端点取样或优先保留已标注帧"
    )
    sources.add_argument("--raw", type=Path, required=True)
    sources.add_argument("--reuse-root", type=Path, help="annotated 依赖的端点缓存，加入 HMC-QU 时为五源缓存")
    audit = commands.add_parser("audit", help="核验多源缓存及其与保留队列的影像隔离")
    audit.add_argument("--echoxflow-root", type=Path, required=True)
    for subparser in (sources, audit):
        subparser.add_argument("--output", type=Path, required=True, help="多源缓存目录")
        subparser.add_argument("--workers", type=int, default=4)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "echoxflow":
        from maskecho.data.echoxflow import prepare_echoxflow

        prepare_echoxflow((ROOT / args.config).resolve(), args.output)
        return
    if args.command == "phases":
        from maskecho.data.echoxflow import export_phase_indices

        print(export_phase_indices((ROOT / args.data_root).resolve()), flush=True)
        return

    args.output = (ROOT / args.output).resolve()
    if not args.output.is_relative_to(ROOT) or args.output == ROOT:
        parser.error("--output must be inside MaskEcho")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "audit":
        from maskecho.data.multisource.audit import audit_images

        args.echoxflow_root = (ROOT / args.echoxflow_root).resolve()
        audit_images(args)
        return

    if (args.sampling == "annotated") != (args.reuse_root is not None):
        parser.error("Only annotated sampling requires --reuse-root")
    args.raw = (ROOT / args.raw).resolve()
    if args.reuse_root is not None:
        args.reuse_root = (ROOT / args.reuse_root).resolve()
    from maskecho.data.multisource.manifest import prepare_source

    prepare_source(args)


if __name__ == "__main__":
    main()
