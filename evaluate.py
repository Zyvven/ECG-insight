"""Day03 C 评估命令：试跑（--smoke）回归与完整验证集评分。

用法：
  python evaluate.py --smoke --split val --model cnn --data-root data \
      --predictions artifacts/day02/cnn/val.csv
  python evaluate.py --split val --model cnn --data-root data \
      --predictions artifacts/cnn/val.csv

完整模式从预测表同目录读取 config.json、history.csv，独立核对全部 2,146 条
有效验证记录并评分。成功时逐文件原子写出 artifacts/cnn/metrics.json 和
artifacts/cnn/validation_summary.md；失败返回非零，若回滚失败则提示人工核查。
不读取权重、不重新训练、不修改 A 的文件。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from src.comparison import build_comparison_outputs
from src.evaluation import (
    FIXED_THRESHOLD,
    build_reference,
    evaluate_full_validation,
    evaluate_predictions,
    render_validation_summary,
    sha256_file,
)
from src.final_evaluation import build_final_outputs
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


class RollbackError(OSError):
    """部分结果无法恢复，保留可用备份供人工处理。"""


def _write_atomic_files(outputs: list[tuple[Path, str]]) -> None:
    """逐文件原子替换。后续写入失败时还原本次已发布的文件。"""
    if len({p.resolve() for p, _ in outputs}) != len(outputs):
        raise ValueError("多个结果不能写入同一文件")
    staged: list[tuple[Path, Path]] = []
    published: list[tuple[Path, Path | None]] = []
    cleanup: set[Path] = set()

    def temporary(path: Path, suffix: str) -> Path:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=suffix, delete=False
        ) as f:
            tmp = Path(f.name)
            cleanup.add(tmp)
            return tmp

    try:
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = temporary(path, ".tmp")
            tmp.write_text(text, encoding="utf-8")
            staged.append((tmp, path))
        for i, (tmp, path) in enumerate(staged):
            backup = None
            if i < len(staged) - 1 and path.exists():
                backup = temporary(path, ".bak")
                shutil.copy2(path, backup)
            os.replace(tmp, path)
            published.append((path, backup))
    except Exception as exc:
        failures = []
        for path, backup in reversed(published):
            try:
                if backup is None:
                    path.unlink(missing_ok=True)
                else:
                    os.replace(backup, path)
            except OSError as error:
                if backup is not None:
                    cleanup.discard(backup)
                failures.append(f"{path}（备份 {backup or '无旧文件'}）{error}")
        if failures:
            raise RollbackError(f"{exc}。回滚失败，请核查 " + "、".join(failures)) from exc
        raise
    finally:
        for tmp in cleanup:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as error:
                print(f"请清理临时文件 {tmp}（{error}）", file=sys.stderr)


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


def _run_compare(
    *,
    split: str,
    data_root: Path,
    artifacts_root: Path,
) -> int:
    output_dir = Path(artifacts_root) / "day04"
    try:
        bundle = build_comparison_outputs(data_root, artifacts_root)
        outputs = [
            (output_dir / name, text) for name, text in bundle["files"]
        ]
        _write_atomic_files(outputs)
    except RollbackError as exc:
        print(
            f"评估失败：{exc}。对照结果可能混用不同版本，请勿使用。",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        print(
            "本次未发布完整对照结果，请检查已有输出。",
            file=sys.stderr,
        )
        return 1

    samples = bundle["sample_count"]
    print(
        f"对照评估通过：验证集 {samples} 条记录，四组各 "
        f"{samples * len(LABELS)} 次判断"
    )
    for model_name, meta in bundle["models"].items():
        print(
            f"{model_name} 最佳轮次：第 {meta['best_epoch']} 轮；"
            f"macro AUROC 最大绝对差 = {meta['max_abs_diff']:.3e}"
        )
    print(f"清单 SHA256：{bundle['manifest_sha256']}")
    for name, _ in bundle["files"]:
        print(f"输出文件：{output_dir / name}")
    return 0


def _run_test(
    *,
    data_root: Path,
    artifacts_root: Path,
) -> int:
    output_dir = Path(artifacts_root) / "day05" / "results"
    try:
        bundle = build_final_outputs(data_root, artifacts_root)
        outputs = [
            (output_dir / name, text) for name, text in bundle["files"]
        ]
        _write_atomic_files(outputs)
    except RollbackError as exc:
        print(
            f"评估失败：{exc}。正式测试结果可能混用不同版本，请勿使用。",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        print(
            "本次未发布完整正式测试结果，请检查已有输出。",
            file=sys.stderr,
        )
        return 1

    samples = bundle["sample_count"]
    print(
        f"正式测试评估通过：fold 10 共 {samples} 条记录，四组各 "
        f"{samples * len(LABELS)} 个标签判断"
    )
    print(f"冻结清单 SHA256：{bundle['manifest']['freeze_sha256']}")
    print(f"测试结果清单 SHA256：{bundle['manifest_sha256']}")
    for name, _ in bundle["files"]:
        print(f"输出文件：{output_dir / name}")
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
    except RollbackError as exc:
        print(f"评估失败：{exc}。结果可能混用不同版本，请勿使用。", file=sys.stderr)
        return 1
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
    smoke: bool = False,
    split: str,
    model: str | None = None,
    data_root: Path = Path("data"),
    predictions_path: Path | None = None,
    out_path: Path | None = None,
    compare: bool = False,
    artifacts_root: Path = Path("artifacts"),
) -> int:
    """执行试跑、验证评分、Day04 对照或 Day05 正式测试评分。"""
    if compare:
        if (
            smoke
            or model is not None
            or predictions_path is not None
            or out_path is not None
        ):
            print(
                "评估失败：对照模式不能与 --smoke、--model、--predictions "
                "或单文件输出混用。",
                file=sys.stderr,
            )
            return 1
        if split != "val":
            print("评估失败：只接受 --split val，拒绝测试集。", file=sys.stderr)
            return 1
        return _run_compare(
            split=split,
            data_root=Path(data_root),
            artifacts_root=Path(artifacts_root),
        )

    if split == "test":
        if (
            smoke
            or model is not None
            or predictions_path is not None
            or out_path is not None
        ):
            print(
                "评估失败：正式测试模式不能与 --smoke、--model、--predictions "
                "或单文件输出混用。",
                file=sys.stderr,
            )
            return 1
        return _run_test(
            data_root=Path(data_root),
            artifacts_root=Path(artifacts_root),
        )

    if split != "val":
        print("评估失败：--split 只接受 val 或 test。", file=sys.stderr)
        return 1
    if model is None or predictions_path is None:
        print(
            "评估失败：单模型模式需要分别指定 --model 和 --predictions。",
            file=sys.stderr,
        )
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
        description="ECG-insight Day05 C 测试评分、验证评分与四组对照"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="试跑模式：核对 Day02 的 8 条记录；省略时执行完整验证集",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Day04 双模型验证集四组对照；只支持 --split val，不能与单模型参数混用",
    )
    parser.add_argument(
        "--split",
        required=True,
        help="划分：val（验证）或 test（Day05 正式测试）",
    )
    parser.add_argument("--model", default=None, help="模型，只支持 cnn（单模型模式）")
    parser.add_argument("--data-root", default="data", help="官方 CSV 目录（默认 data）")
    parser.add_argument(
        "--predictions",
        default=None,
        help="A 提供的验证预测表路径（单模型模式）",
    )
    parser.add_argument(
        "--artifacts-root",
        default="artifacts",
        help="模型产物根目录（对照/正式测试模式，默认 artifacts）",
    )
    args = parser.parse_args(argv)
    return run_evaluate(
        smoke=args.smoke,
        compare=args.compare,
        split=args.split,
        model=args.model,
        data_root=Path(args.data_root),
        predictions_path=(
            Path(args.predictions) if args.predictions is not None else None
        ),
        artifacts_root=Path(args.artifacts_root),
    )


if __name__ == "__main__":
    sys.exit(main())
