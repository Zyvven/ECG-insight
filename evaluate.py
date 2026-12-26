"""Day03 C 评估命令：试跑（--smoke）回归与完整验证集评分。

用法：
  python evaluate.py --smoke --split val --model cnn --data-root data \
      --predictions artifacts/day02/cnn/val.csv
  python evaluate.py --split val --model cnn --data-root data \
      --predictions artifacts/cnn/val.csv

完整模式从预测表同目录读取 config.json、history.csv，独立核对全部 2,146 条
有效验证记录并评分。成功时原子写出 artifacts/cnn/metrics.json 和
artifacts/cnn/validation_summary.md；失败返回非零且不更新已有结果。
不读取权重、不重新训练、不修改 A 的文件。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.evaluation import (
    FIXED_THRESHOLD,
    build_reference,
    evaluate_full_validation,
    evaluate_predictions,
    render_validation_summary,
    sha256_file,
)
from src.metrics import LABELS


def _format_metric(value) -> str:
    if value is None:
        return "null"
    return f"{value:.6f}"


def _print_result(result: dict) -> None:
    for label in LABELS:
        entry = result[label]
        print(
            f"{label}: TP={entry['tp']} FP={entry['fp']} "
            f"TN={entry['tn']} FN={entry['fn']} "
            f"Precision={_format_metric(entry['precision'])} "
            f"Recall={_format_metric(entry['recall'])} "
            f"F1={_format_metric(entry['f1'])} "
            f"AUROC={_format_metric(entry['auroc'])} "
            f"AUPRC={_format_metric(entry['auprc'])}"
        )
    micro = result["micro"]
    macro = result["macro"]
    print(
        f"micro: TP={micro['tp']} FP={micro['fp']} "
        f"TN={micro['tn']} FN={micro['fn']} "
        f"Precision={_format_metric(micro['precision'])} "
        f"Recall={_format_metric(micro['recall'])} "
        f"F1={_format_metric(micro['f1'])} "
        f"AUROC={_format_metric(micro['auroc'])} "
        f"AUPRC={_format_metric(micro['auprc'])}"
    )
    print(
        f"macro: Precision={_format_metric(macro['precision'])} "
        f"Recall={_format_metric(macro['recall'])} "
        f"F1={_format_metric(macro['f1'])} "
        f"AUROC={_format_metric(macro['auroc'])} "
        f"AUPRC={_format_metric(macro['auprc'])} "
        f"有效排序类别数={macro['valid_ranking_labels']}"
    )


def _write_atomic_files(outputs: list[tuple[Path, str]]) -> None:
    """先把所有临时文件写好，再逐个替换目标，避免校验失败留下冒充结果。"""
    staged: list[tuple[Path, Path]] = []
    try:
        for path, text in outputs:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(path.name + ".tmp")
            staged.append((tmp_path, path))
            tmp_path.write_text(text, encoding="utf-8")
        for tmp_path, path in staged:
            os.replace(tmp_path, path)
    except Exception:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _run_smoke(
    *,
    split: str,
    model: str,
    data_root: Path,
    predictions_path: Path,
    out_path: Path | None,
) -> int:
    if out_path is None:
        out_path = Path("artifacts") / "day02" / model / "metrics.json"
    out_path = Path(out_path)
    try:
        reference_ids, reference_y = build_reference(data_root)
        result = evaluate_predictions(
            predictions_path, reference_ids, reference_y
        )
        payload = {split: {model: {"fixed": result}}}
        text = (
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        digest = sha256_file(predictions_path)
        _write_atomic_files([(out_path, text)])
    except (OSError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        print("本次未更新 metrics.json，不能当作通过。", file=sys.stderr)
        return 1

    print(
        f"评估通过：{len(reference_ids)} 条验证记录，固定门槛 {FIXED_THRESHOLD}"
    )
    print(f"预测表 SHA256：{digest}")
    _print_result(result)
    print(f"结果文件：{out_path}")
    return 0


def _run_full(
    *,
    split: str,
    model: str,
    data_root: Path,
    predictions_path: Path,
    out_path: Path | None,
) -> int:
    if out_path is None:
        out_path = predictions_path.parent / "metrics.json"
    out_path = Path(out_path)
    summary_path = out_path.parent / "validation_summary.md"
    try:
        result, meta = evaluate_full_validation(data_root, predictions_path)
        payload = {split: {model: {"fixed": result}}}
        text = (
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        summary_text = render_validation_summary(result, meta)
        digests = {
            "config.json": sha256_file(predictions_path.parent / "config.json"),
            "history.csv": sha256_file(predictions_path.parent / "history.csv"),
            "val.csv": sha256_file(predictions_path),
        }
        _write_atomic_files(
            [(out_path, text), (summary_path, summary_text)]
        )
    except (OSError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        print(
            "本次未更新 metrics.json 和 validation_summary.md，不能当作通过。",
            file=sys.stderr,
        )
        return 1

    samples = meta["sample_count"]
    print(
        f"评估通过：完整验证集 {samples} 条记录，共 "
        f"{samples * len(LABELS)} 次判断，固定门槛 {FIXED_THRESHOLD}"
    )
    print(
        f"最佳轮次：第 {meta['best_epoch']} 轮；history / config / 从预测表复算的 "
        f"macro AUROC 最大绝对差 = {meta['max_abs_diff']:.3e}"
    )
    for name, digest in digests.items():
        print(f"{name} SHA256：{digest}")
    _print_result(result)
    print(f"结果文件：{out_path}")
    print(f"汇总文件：{summary_path}")
    return 0


def run_evaluate(
    *,
    smoke: bool,
    split: str,
    model: str,
    data_root: Path = Path("data"),
    predictions_path: Path = Path("artifacts/day02/cnn/val.csv"),
    out_path: Path | None = None,
) -> int:
    """执行试跑或完整验证评分；成功写汇总，失败不改已有结果并返回 1。"""
    if split != "val":
        print("评估失败：只接受 --split val，拒绝测试集。", file=sys.stderr)
        return 1
    if model != "cnn":
        print("评估失败：今日只接受 --model cnn。", file=sys.stderr)
        return 1

    data_root = Path(data_root)
    predictions_path = Path(predictions_path)
    if smoke:
        return _run_smoke(
            split=split,
            model=model,
            data_root=data_root,
            predictions_path=predictions_path,
            out_path=out_path,
        )
    return _run_full(
        split=split,
        model=model,
        data_root=data_root,
        predictions_path=predictions_path,
        out_path=out_path,
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="ECG-insight Day03 C 验证评分（--smoke 为 Day02 试跑回归）"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="试跑模式：核对 Day02 的 8 条记录；省略时执行完整验证集",
    )
    parser.add_argument("--split", required=True, help="划分，只支持 val")
    parser.add_argument("--model", required=True, help="模型，只支持 cnn")
    parser.add_argument("--data-root", default="data", help="官方 CSV 目录（默认 data）")
    parser.add_argument(
        "--predictions",
        required=True,
        help="A 提供的验证预测表路径",
    )
    args = parser.parse_args(argv)
    return run_evaluate(
        smoke=args.smoke,
        split=args.split,
        model=args.model,
        data_root=Path(args.data_root),
        predictions_path=Path(args.predictions),
    )


if __name__ == "__main__":
    sys.exit(main())
