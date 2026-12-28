"""Day05 C：从正式测试汇总生成本地图表与错误案例（不修改共享依赖）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.evaluation import align_predictions
from src.final_evaluation import (
    GROUPS,
    MODEL_NAMES,
    build_test_reference,
    select_error_cases,
    validate_day04_freeze,
    validate_inference_inputs,
)
from src.metrics import LABELS


def _load_metrics(metrics_path: Path) -> dict:
    if not metrics_path.is_file():
        raise FileNotFoundError(f"缺少正式测试汇总：{metrics_path}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "test" not in payload:
        raise ValueError("metrics.json 缺少 test 结果")
    return payload


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_a2_confusion_matrices(metrics: dict, out_path: Path) -> Path:
    """A2 五类 2x2 混淆矩阵：行真值、列预测，顺序为阴性、阳性。"""
    plt = _pyplot()
    result = metrics["test"]["cnn"]["tuned"]
    fig, axes = plt.subplots(1, len(LABELS), figsize=(17, 3.6), constrained_layout=True)
    for axis, label in zip(axes, LABELS):
        entry = result[label]
        matrix = np.array(
            [[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]], dtype=int
        )
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
        for row in range(2):
            for col in range(2):
                value = int(matrix[row, col])
                color = "white" if value > matrix.max() * 0.55 else "black"
                axis.text(col, row, str(value), ha="center", va="center", color=color, fontsize=11)
        axis.set_xticks([0, 1], ["预测 0（阴性）", "预测 1（阳性）"])
        axis.set_yticks([0, 1], ["真值 0（阴性）", "真值 1（阳性）"])
        axis.set_title(f"{label}（n={int(matrix.sum())}）", fontsize=11)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle(
        "正式测试集 fold 10 · A2 普通 CNN（cnn）· 固定验证集冻结门槛 tuned\n"
        "混淆矩阵：行=真值，列=预测，单位=条数",
        fontsize=13,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_four_groups_overview(metrics: dict, out_path: Path) -> Path:
    """四组 Macro-F1 与全部标签 FN/FP 总数对照。"""
    plt = _pyplot()
    codes = [code for code, _, _ in GROUPS]
    macro_f1 = []
    fn_totals = []
    fp_totals = []
    for _, model_name, rule in GROUPS:
        result = metrics["test"][model_name][rule]
        macro_f1.append(float(result["macro"]["f1"]))
        fn_totals.append(int(result["micro"]["fn"]))
        fp_totals.append(int(result["micro"]["fp"]))
    x = np.arange(len(GROUPS))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    left.bar(x, macro_f1, color="#2c7fb8")
    left.set_xticks(x, codes)
    left.set_ylim(0.0, 1.0)
    left.set_ylabel("Macro-F1")
    left.set_title("四组 Macro-F1")
    for index, value in enumerate(macro_f1):
        left.text(index, value + 0.015, f"{value:.4f}", ha="center", fontsize=9)

    width = 0.35
    right.bar(x - width / 2, fn_totals, width, label="FN（漏报）", color="#d95f0e")
    right.bar(x + width / 2, fp_totals, width, label="FP（误报）", color="#31a354")
    right.set_xticks(x, codes)
    right.set_ylabel("标签判断数（全部标签合计）")
    right.set_title("四组 FN / FP 总数")
    right.legend()
    for index, (fn, fp) in enumerate(zip(fn_totals, fp_totals)):
        right.text(index - width / 2, fn + max(fn_totals + fp_totals) * 0.02, str(fn), ha="center", fontsize=9)
        right.text(index + width / 2, fp + max(fn_totals + fp_totals) * 0.02, str(fp), ha="center", fontsize=9)
    fig.suptitle(
        "正式测试集 fold 10（n=2,158，10,790 个标签判断）· 四组对照",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_figures(metrics_path: Path, figures_dir: Path) -> dict:
    metrics = _load_metrics(metrics_path)
    figures_dir = Path(figures_dir)
    confusion = plot_a2_confusion_matrices(
        metrics, figures_dir / "confusion_matrices_A2.png"
    )
    overview = plot_four_groups_overview(
        metrics, figures_dir / "four_groups_overview.png"
    )
    return {"confusion": confusion, "overview": overview}


def generate_error_cases(
    data_root, artifacts_root, output_path: Path, *, max_cases: int = 5
) -> list[dict]:
    """按 A2 固定顺序轮取本地错误案例并写 JSON（不入公开网页包）。"""
    artifacts_root = Path(artifacts_root)
    freeze = validate_day04_freeze(artifacts_root)
    inference = validate_inference_inputs(artifacts_root, freeze)
    ids, reference_y = build_test_reference(data_root)
    _, aligned_y, scores = align_predictions(
        inference["csv_paths"]["cnn"], ids, reference_y
    )
    cases = select_error_cases(
        ids,
        aligned_y,
        scores,
        freeze["thresholds"]["cnn"],
        max_cases=max_cases,
    )
    payload = {
        "split": "test",
        "model": "cnn",
        "rule": "tuned",
        "label_group": "A2",
        "thresholds": dict(zip(LABELS, freeze["thresholds"]["cnn"])),
        "cases": cases,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return cases


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="ECG-insight Day05 C 本地图表与错误案例生成"
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument(
        "--figures-dir",
        default=None,
        help="图表输出目录（默认 artifacts/day05/materials/C/figures）",
    )
    parser.add_argument(
        "--error-cases-out",
        default=None,
        help="错误案例 JSON 路径（默认 artifacts/day05/results/error_cases.json）",
    )
    args = parser.parse_args(argv)
    artifacts_root = Path(args.artifacts_root)
    figures_dir = (
        Path(args.figures_dir)
        if args.figures_dir is not None
        else artifacts_root / "day05" / "materials" / "C" / "figures"
    )
    metrics_path = artifacts_root / "day05" / "results" / "metrics.json"
    try:
        outputs = generate_figures(metrics_path, figures_dir)
    except (OSError, ValueError, ImportError) as exc:
        print(f"画图失败：{exc}", file=sys.stderr)
        return 1
    print(f"图表：{outputs['confusion']}")
    print(f"图表：{outputs['overview']}")

    inference_info = artifacts_root / "day05" / "inference" / "inference.json"
    if inference_info.is_file():
        error_path = (
            Path(args.error_cases_out)
            if args.error_cases_out is not None
            else artifacts_root / "day05" / "results" / "error_cases.json"
        )
        try:
            cases = generate_error_cases(
                args.data_root, artifacts_root, error_path
            )
        except (OSError, ValueError) as exc:
            print(f"错误案例生成失败：{exc}", file=sys.stderr)
            return 1
        print(f"错误案例（{len(cases)} 条）：{error_path}")
    else:
        print("缺少测试推理包：错误案例待验（未生成）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
