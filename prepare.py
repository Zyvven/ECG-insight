"""数据准备与检查脚本（Day01 A 第一、二轮）。

用法：
  python prepare.py --smoke     # 第一轮：读一条真实记录
  python prepare.py --summary   # 第二轮：只用两张 CSV 做全库统计
只输出汇总与检查结论，不打印患者信息或整段信号。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.data import (
    CLASSES,
    build_summary,
    first_eligible_ecg_id,
    load_database,
    load_sample,
    load_statements,
)

CSV_NAMES = ("ptbxl_database.csv", "scp_statements.csv")
DEFAULT_SUMMARY_PATH = Path("artifacts") / "data" / "summary.json"


def _missing_csv(data_root: Path) -> list[str]:
    return [name for name in CSV_NAMES if not (data_root / name).is_file()]


def _print_missing_csv(data_root: Path, missing: list[str]) -> None:
    print("缺少数据文件：" + "、".join(f"{data_root / name}" for name in missing))
    print("请从 PTB-XL v1.0.3 官方站点获取这两份 CSV，放入 data/ 后重试。")


def run_smoke(data_root: Path = Path("data")) -> int:
    missing = _missing_csv(data_root)
    if missing:
        _print_missing_csv(data_root, missing)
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


def run_summary(
    data_root: Path = Path("data"),
    out_path: Path = DEFAULT_SUMMARY_PATH,
) -> int:
    """只用两张 CSV 做全库统计；检查全部通过才写 summary.json 并返回 0。"""
    missing = _missing_csv(data_root)
    if missing:
        _print_missing_csv(data_root, missing)
        return 1

    database = load_database(data_root)
    statements = load_statements(data_root)
    try:
        summary = build_summary(database, statements)
    except ValueError as exc:
        print(f"汇总失败：{exc}")
        print("本次未写入新的 summary.json，不能当作通过。")
        return 1

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, out_path)

    print(f"汇总文件：{out_path}")
    print(
        f"记录：处理前 {summary['before']['records']} → 处理后有标签 "
        f"{summary['after']['records']}，排除无标签 {summary['excluded_no_label']}"
    )
    print(
        f"患者：处理前 {summary['before']['patients']} → 处理后 "
        f"{summary['after']['patients']}"
    )
    print(f"多标签记录（≥2 类）：{summary['multi_label_records']}")
    print("各类阳性数 / 比例（分母=保留记录数）：")
    for name, count, rate in zip(
        summary["labels"], summary["positive_counts"], summary["positive_rates"]
    ):
        print(f"  {name}: {count} / {rate:.2%}")
    print("划分（记录数 / 患者数）：")
    for name in ("train", "val", "test"):
        part = summary["splits"][name]
        print(f"  {name}: {part['records']} / {part['patients']}")
    overlap = summary["patient_overlap"]
    print(
        "患者交集人数："
        f"train_val={overlap['train_val']} "
        f"train_test={overlap['train_test']} "
        f"val_test={overlap['val_test']}"
    )
    print("5×5 共现矩阵（行/列顺序同 labels）：")
    for row in summary["cooccurrence"]:
        print("  [" + ", ".join(str(value) for value in row) + "]")
    print("检查结论：通过（计数守恒、三组患者无交集、共现矩阵对称且对角线等于阳性数）")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="ECG-insight 数据准备与检查（Day01 A 第一、二轮）"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="第一轮：检查一条真实记录能否读出 12 条波形与五个标签",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="第二轮：只用两张 CSV 统计全库标签、划分和患者交集",
    )
    parser.add_argument("--data-root", default="data", help="数据目录（默认 data）")
    args = parser.parse_args(argv)

    if not args.summary and not args.smoke:
        parser.print_help()
        return 0

    exit_code = 0
    if args.summary:
        exit_code = run_summary(Path(args.data_root))
        if exit_code != 0:
            return exit_code
    if args.smoke:
        exit_code = run_smoke(Path(args.data_root))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
