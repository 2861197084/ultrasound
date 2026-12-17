"""准备 EchoXFlow 整周期数据、时相索引和 CAMUS 训练缓存。"""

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

    camus = commands.add_parser("camus", help="排除仿真来源病例，准备官方训练集的人工 ED/ES 心肌标注")
    camus.add_argument("--raw", type=Path, default=ROOT.parent / "data/camus")
    audit = commands.add_parser("audit", help="核对 CAMUS 缓存与 EchoXFlow 留出集的影像隔离")
    audit.add_argument("--echoxflow-root", type=Path, required=True)
    for subparser in (camus, audit):
        subparser.add_argument(
            "--output", type=Path, default=Path("data/pretraining/camus"), help="CAMUS 训练缓存目录"
        )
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

    from maskecho.data.multisource.manifest import prepare_camus

    prepare_camus((ROOT / args.raw).resolve(), args.output, args.workers)


if __name__ == "__main__":
    main()
