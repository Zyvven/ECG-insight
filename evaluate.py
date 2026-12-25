"""Day02 C 评估命令：核对 A 的 8 行验证预测表并按固定门槛评分。

用法：
  python evaluate.py --smoke --split val --model cnn --data-root data \
      --predictions artifacts/day02/cnn/val.csv

只接受当天的小规模验证流程。输入缺失或校验失败时返回非零，且不更新已有
metrics.json；成功时写到 artifacts/day02/cnn/metrics.json，只含汇总字段。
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
    evaluate_predictions,
    sha256_file,
)
from src.metrics import LABELS


def _format_metric(value) -> str:
    if value is None:
        return "null"
    return f"{value:.6f}"


def run_evaluate(
    *,
    smoke: bool,
    split: str,
    model: str,
    data_root: Path = Path("data"),
    predictions_path: Path = Path("artifacts/day02/cnn/val.csv"),
    out_path: Path | None = None,
) -> int:
    """执行一次小规模验证评分；成功写汇总，失败不改已有结果并返回 1。"""
    if not smoke:
        print("评估失败：只接受 --smoke 小规模验证流程。", file=sys.stderr)
        return 1
    if split != "val":
        print("评估失败：今日只接受 --split val。", file=sys.stderr)
        return 1
    if model != "cnn":
        print("评估失败：今日只接受 --model cnn。", file=sys.stderr)
        return 1

    data_root = Path(data_root)
    predictions_path = Path(predictions_path)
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

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        try:
            tmp_path.write_text(text, encoding="utf-8")
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    except (OSError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        print("本次未更新 metrics.json，不能当作通过。", file=sys.stderr)
        return 1

    macro = result["macro"]
    micro = result["micro"]
    print(f"评估通过：{len(reference_ids)} 条验证记录，固定门槛 {FIXED_THRESHOLD}")
    print(f"预测表 SHA256：{digest}")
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
    print(f"结果文件：{out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="ECG-insight Day02 C 小规模验证评分"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="运行当天的小规模验证流程（必须显式给出）",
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
