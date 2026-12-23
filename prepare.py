"""数据准备与检查脚本（Day01 A 第一轮）。

用法：python prepare.py --smoke
只检查真实读取；不打印整段信号或患者信息。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data import (
    CLASSES,
    first_eligible_ecg_id,
    load_database,
    load_sample,
    load_statements,
)

CSV_NAMES = ("ptbxl_database.csv", "scp_statements.csv")


def _missing_csv(data_root: Path) -> list[str]:
    return [name for name in CSV_NAMES if not (data_root / name).is_file()]


def run_smoke(data_root: Path = Path("data")) -> int:
    missing = _missing_csv(data_root)
    if missing:
        print("缺少数据文件：" + "、".join(f"{data_root / name}" for name in missing))
        print("请从 PTB-XL v1.0.3 官方站点获取这两份 CSV，放入 data/ 后重试。")
        return 1

    database = load_database(data_root)
    statements = load_statements(data_root)
    ecg_id = first_eligible_ecg_id(database, statements)

    try:
        signal, leads, y = load_sample(ecg_id, data_root=data_root)
    except FileNotFoundError as exc:
        print(str(exc))
        print("请从 PTB-XL v1.0.3 官方站点补齐该记录的 .hea 与 .dat 后重试。")
        return 1

    fold = database.loc[database["ecg_id"] == ecg_id, "strat_fold"].iloc[0]
    positive = [name for name, value in zip(CLASSES, y) if int(value) == 1]

    print(f"选定记录：ecg_id={ecg_id}，strat_fold={int(fold)}")
    print(f"信号：shape={signal.shape}，dtype={signal.dtype}，采样率=100 Hz")
    print(f"导联（{len(leads)}）：{', '.join(leads)}")
    print("单位：12 个导联均为 mV（已校验）；无 NaN/Inf（已校验）")
    print(f"标签：y={y.tolist()}，五列顺序={list(CLASSES)}")
    print(f"阳性标签（{len(positive)}）：{', '.join(positive) if positive else '无'}")
    print("检查结论：通过（真实记录读取正常，未使用假数据）")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="ECG-insight 数据准备与检查（Day01 A 第一轮）"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="检查一条真实记录能否读出 12 条波形与五个标签",
    )
    parser.add_argument("--data-root", default="data", help="数据目录（默认 data）")
    args = parser.parse_args(argv)

    if args.smoke:
        return run_smoke(Path(args.data_root))
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
