"""Day06 C：只读比较正式测试原件与第二台机器复跑结果的汇总工具。

只输出汇总差异，不输出逐条编号、真值或分数；发现缺表、错号、真值差异或
非有限值时拒绝给出成功结论。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

LABELS: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
MODEL_NAMES: tuple[str, ...] = ("cnn", "cnn_weighted")
RULES: tuple[str, ...] = ("fixed", "tuned")
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("A1", "cnn", "fixed"),
    ("A2", "cnn", "tuned"),
    ("B1", "cnn_weighted", "fixed"),
    ("B2", "cnn_weighted", "tuned"),
)
PREDICTION_COLUMNS: tuple[str, ...] = (
    "ecg_id",
    "y_NORM",
    "y_MI",
    "y_STTC",
    "y_CD",
    "y_HYP",
    "p_NORM",
    "p_MI",
    "p_STTC",
    "p_CD",
    "p_HYP",
)
METRIC_FIELDS: tuple[str, ...] = (
    "auroc",
    "auprc",
    "precision",
    "recall",
    "f1",
)
_INTEGER = re.compile(r"[+-]?\d+")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path, label: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}不是有效 UTF-8：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label}不是有效 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}必须是 JSON 对象：{path}")
    return payload


def load_thresholds(path) -> dict[str, list[float]]:
    payload = _read_json(path, "阈值文件")
    if payload.get("split") != "val":
        raise ValueError("阈值文件的 split 应为 val")
    if payload.get("labels") != list(LABELS):
        raise ValueError("阈值文件的 labels 顺序不符")
    raw = payload.get("thresholds")
    if not isinstance(raw, dict) or set(raw) != set(MODEL_NAMES):
        raise ValueError("阈值文件缺少模型或包含多余模型")
    result: dict[str, list[float]] = {}
    for model_name in MODEL_NAMES:
        values = raw[model_name]
        if not isinstance(values, list) or len(values) != len(LABELS):
            raise ValueError(f"阈值文件的 {model_name} 应为五元素数组")
        converted = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"阈值文件的 {model_name} 含非数值")
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError(f"阈值文件的 {model_name} 含非法门槛")
            converted.append(number)
        result[model_name] = converted
    return result


def read_predictions(path) -> dict[int, tuple[tuple[int, ...], tuple[float, ...]]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少预测表：{path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except UnicodeDecodeError as exc:
        raise ValueError(f"预测表不是有效 UTF-8：{path}") from exc
    if not rows:
        raise ValueError(f"预测表为空：{path}")
    if tuple(rows[0]) != PREDICTION_COLUMNS:
        raise ValueError(f"预测表表头不符：{path}")
    result: dict[int, tuple[tuple[int, ...], tuple[float, ...]]] = {}
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(PREDICTION_COLUMNS):
            raise ValueError(f"预测表第 {line_number} 行列数不符")
        if any(not value.strip() for value in row):
            raise ValueError(f"预测表第 {line_number} 行存在空值")
        if not _INTEGER.fullmatch(row[0]):
            raise ValueError(f"预测表第 {line_number} 行 ecg_id 不是整数")
        ecg_id = int(row[0])
        if ecg_id in result:
            raise ValueError(f"预测表存在重复编号：{ecg_id}")
        y_values = []
        for raw in row[1:6]:
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"预测表第 {line_number} 行真值不是数值") from exc
            if not math.isfinite(value) or value not in (0.0, 1.0):
                raise ValueError(f"预测表第 {line_number} 行真值超出二值范围")
            y_values.append(int(value))
        p_values = []
        for raw in row[6:]:
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"预测表第 {line_number} 行分数不是数值") from exc
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"预测表第 {line_number} 行分数非法")
            p_values.append(value)
        result[ecg_id] = (tuple(y_values), tuple(p_values))
    if not result:
        raise ValueError(f"预测表没有数据行：{path}")
    return result


def compare_prediction_tables(
    original_path,
    recheck_path,
    *,
    thresholds: dict[str, list[float]],
    model_name: str,
    expected_rows: int | None = 2158,
) -> dict:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"未知模型：{model_name}")
    original = read_predictions(original_path)
    recheck = read_predictions(recheck_path)
    if expected_rows is not None:
        if len(original) != expected_rows or len(recheck) != expected_rows:
            raise ValueError(
                f"预测表行数应为 {expected_rows}，原件 {len(original)}，复跑 {len(recheck)}"
            )
    if set(original) != set(recheck):
        raise ValueError("原件与复跑的编号集合不一致")
    max_diff = 0.0
    for ecg_id in original:
        original_y, original_p = original[ecg_id]
        recheck_y, recheck_p = recheck[ecg_id]
        if original_y != recheck_y:
            raise ValueError("原件与复跑的真值存在差异")
        for left, right in zip(original_p, recheck_p):
            if not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError("预测分数包含非有限值")
            max_diff = max(max_diff, abs(left - right))
    prefix = "A" if model_name == "cnn" else "B"
    decision_changes: dict[str, int] = {}
    for index, rule in ((1, "fixed"), (2, "tuned")):
        if rule == "fixed":
            rule_thresholds = [0.5] * len(LABELS)
        else:
            rule_thresholds = thresholds[model_name]
        changed = 0
        for ecg_id in original:
            original_p = original[ecg_id][1]
            recheck_p = recheck[ecg_id][1]
            for value_original, value_recheck, threshold in zip(
                original_p, recheck_p, rule_thresholds
            ):
                if (value_original >= threshold) != (value_recheck >= threshold):
                    changed += 1
        decision_changes[f"{prefix}{index}"] = changed
    return {
        "rows": len(original),
        "max_abs_score_diff": max_diff,
        "decision_changes": decision_changes,
    }


def _metric_number(value, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} 不是数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} 不是有限数值")
    return number


def _count_number(value, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} 必须是整数")
    return value


def compare_metrics(
    original: dict,
    recheck: dict,
    *,
    expected_sample_count: int = 2158,
) -> dict:
    if "test" not in original or "test" not in recheck:
        raise ValueError("metrics 必须包含 test 结果")
    fields_compared = 0
    max_diff = 0.0
    max_path = ""
    changed_fields = 0
    count_mismatches: list[dict] = []
    valid_mismatches: list[dict] = []
    for model_name in MODEL_NAMES:
        for rule in RULES:
            for key in (*LABELS, "macro", "micro"):
                left = (
                    original["test"].get(model_name, {})
                    .get(rule, {})
                    .get(key)
                )
                right = (
                    recheck["test"].get(model_name, {})
                    .get(rule, {})
                    .get(key)
                )
                if not isinstance(left, dict) or not isinstance(right, dict):
                    raise ValueError(
                        f"metrics 缺少 {model_name}/{rule}/{key} 结果"
                    )
                for metric in METRIC_FIELDS:
                    path = f"{model_name}/{rule}/{key}/{metric}"
                    if metric not in left or metric not in right:
                        raise ValueError(f"metrics 缺少字段：{path}")
                    value_left = _metric_number(left[metric], f"原件 {path}")
                    value_right = _metric_number(right[metric], f"复跑 {path}")
                    fields_compared += 1
                    diff = abs(value_left - value_right)
                    if diff > max_diff:
                        max_diff = diff
                        max_path = path
                    if diff != 0.0:
                        changed_fields += 1
                if key in LABELS or key == "micro":
                    expected_total = (
                        expected_sample_count
                        if key in LABELS
                        else expected_sample_count * len(LABELS)
                    )
                    left_counts = {}
                    right_counts = {}
                    for count_key in ("tp", "fp", "tn", "fn"):
                        path = f"{model_name}/{rule}/{key}/{count_key}"
                        if count_key not in left or count_key not in right:
                            raise ValueError(f"metrics 缺少计数：{path}")
                        left_value = _count_number(
                            left[count_key], f"原件 {path}"
                        )
                        right_value = _count_number(
                            right[count_key], f"复跑 {path}"
                        )
                        left_counts[count_key] = left_value
                        right_counts[count_key] = right_value
                    if sum(left_counts.values()) != expected_total:
                        raise ValueError(
                            f"原件 {model_name}/{rule}/{key} 计数之和应为 {expected_total}"
                        )
                    if sum(right_counts.values()) != expected_total:
                        raise ValueError(
                            f"复跑 {model_name}/{rule}/{key} 计数之和应为 {expected_total}"
                        )
                    if left_counts != right_counts:
                        count_mismatches.append(
                            {
                                "path": f"{model_name}/{rule}/{key}",
                                "original": left_counts,
                                "recheck": right_counts,
                            }
                        )
                if key == "macro":
                    path = f"{model_name}/{rule}/macro/valid_ranking_labels"
                    if (
                        "valid_ranking_labels" not in left
                        or "valid_ranking_labels" not in right
                    ):
                        raise ValueError(f"metrics 缺少字段：{path}")
                    left_valid = _count_number(
                        left["valid_ranking_labels"], f"原件 {path}"
                    )
                    right_valid = _count_number(
                        right["valid_ranking_labels"], f"复跑 {path}"
                    )
                    if left_valid != right_valid:
                        valid_mismatches.append(
                            {
                                "path": path,
                                "original": left_valid,
                                "recheck": right_valid,
                            }
                        )
    return {
        "metric_fields_compared": fields_compared,
        "max_abs_metric_diff": max_diff,
        "max_diff_path": max_path,
        "changed_metric_fields": changed_fields,
        "count_mismatches": count_mismatches,
        "valid_ranking_labels_mismatches": valid_mismatches,
    }


def _source_hashes(
    original_root: Path,
    recheck_root: Path,
    thresholds_path: Path,
) -> dict[str, str]:
    files = {
        "thresholds.json": thresholds_path,
        "original/cnn.csv": original_root / "inference" / "cnn.csv",
        "original/cnn_weighted.csv": original_root / "inference" / "cnn_weighted.csv",
        "original/metrics.json": original_root / "results" / "metrics.json",
        "recheck/cnn.csv": recheck_root / "inference" / "cnn.csv",
        "recheck/cnn_weighted.csv": recheck_root / "inference" / "cnn_weighted.csv",
        "recheck/metrics.json": recheck_root / "results" / "metrics.json",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Day06 C：只读比较正式测试原件与第二台机器复跑结果"
    )
    parser.add_argument("--original-root", default="artifacts/day05")
    parser.add_argument(
        "--recheck-root", default="artifacts/day06/recheck/artifacts/day05"
    )
    parser.add_argument(
        "--thresholds", default="artifacts/day04/thresholds.json"
    )
    parser.add_argument("--expected-rows", type=int, default=2158)
    parser.add_argument("--expected-sample-count", type=int, default=2158)
    parser.add_argument("--output", help="仅新建 JSON 对照摘要，已有文件一律保留")
    args = parser.parse_args(argv)
    original_root = Path(args.original_root)
    recheck_root = Path(args.recheck_root)
    thresholds_path = Path(args.thresholds)
    try:
        thresholds = load_thresholds(thresholds_path)
        original_metrics = _read_json(
            original_root / "results" / "metrics.json", "原件 metrics.json"
        )
        recheck_metrics = _read_json(
            recheck_root / "results" / "metrics.json", "复跑 metrics.json"
        )
        tables = {
            model_name: compare_prediction_tables(
                original_root / "inference" / f"{model_name}.csv",
                recheck_root / "inference" / f"{model_name}.csv",
                thresholds=thresholds,
                model_name=model_name,
                expected_rows=args.expected_rows,
            )
            for model_name in MODEL_NAMES
        }
        metric_result = compare_metrics(
            original_metrics,
            recheck_metrics,
            expected_sample_count=args.expected_sample_count,
        )
        payload = {
            "original_root": str(original_root),
            "recheck_root": str(recheck_root),
            "thresholds_path": str(thresholds_path),
            "source_sha256": _source_hashes(
                original_root, recheck_root, thresholds_path
            ),
            "tables": tables,
            "metrics": metric_result,
        }
        text = (
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        if args.output is not None:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # 独占创建，避免覆盖原件、路径别名、硬链接或已有的对照记录。
            with output_path.open("x", encoding="utf-8") as handle:
                handle.write(text)
    except FileExistsError as exc:
        print(f"复跑对照失败：目标已存在，请改用新路径（{exc.filename}）", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"复跑对照失败：{exc}", file=sys.stderr)
        return 1

    print("复跑对照完成（只含汇总，不含逐条编号或分数）")
    for model_name in MODEL_NAMES:
        table = tables[model_name]
        print(
            f"{model_name}: rows={table['rows']}, "
            f"max_abs_score_diff={table['max_abs_score_diff']:.12g}, "
            f"decision_changes={table['decision_changes']}"
        )
    print(
        f"metrics: compared_fields={metric_result['metric_fields_compared']}, "
        f"max_abs_diff={metric_result['max_abs_metric_diff']:.12g}, "
        f"changed_fields={metric_result['changed_metric_fields']}, "
        f"count_mismatches={len(metric_result['count_mismatches'])}"
    )
    if args.output is not None:
        print(f"输出文件：{args.output}")
    if (
        any(table["max_abs_score_diff"] or any(table["decision_changes"].values())
            for table in tables.values())
        or metric_result["changed_metric_fields"]
        or metric_result["count_mismatches"]
        or metric_result["valid_ranking_labels_mismatches"]
    ):
        print("复跑存在差异，请保留两份结果并核对。", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
