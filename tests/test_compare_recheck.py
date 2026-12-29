"""Day06 C：复跑结果只读比较工具测试。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from tools.compare_recheck import (
    compare_metrics,
    compare_prediction_tables,
    load_thresholds,
    main,
    read_predictions,
)

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
HEADER = (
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
THRESHOLDS = {
    "split": "val",
    "labels": list(LABELS),
    "thresholds": {
        "cnn": [0.45, 0.38, 0.34, 0.34, 0.23],
        "cnn_weighted": [0.46, 0.63, 0.59, 0.60, 0.74],
    },
}


def write_pred(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def make_metrics(metric_value: float = 0.5, count_tp: int = 1):
    payload = {"test": {}}
    for model_name in ("cnn", "cnn_weighted"):
        payload["test"][model_name] = {}
        for rule in ("fixed", "tuned"):
            result = {}
            for label in LABELS:
                result[label] = {
                    "tp": count_tp,
                    "fp": 0,
                    "tn": 2 - count_tp,
                    "fn": 1 - (count_tp - 1),
                    "auroc": metric_value,
                    "auprc": metric_value,
                    "precision": metric_value,
                    "recall": metric_value,
                    "f1": metric_value,
                }
                result[label]["fn"] = 2 - count_tp - 1
            result["macro"] = {
                "precision": metric_value,
                "recall": metric_value,
                "f1": metric_value,
                "auroc": metric_value,
                "auprc": metric_value,
                "valid_ranking_labels": 5,
            }
            result["micro"] = {
                "tp": 5 * count_tp,
                "fp": 0,
                "tn": 5 * (2 - count_tp),
                "fn": 5 * (2 - count_tp - 1),
                "precision": metric_value,
                "recall": metric_value,
                "f1": metric_value,
                "auroc": metric_value,
                "auprc": metric_value,
            }
            payload["test"][model_name][rule] = result
    return payload


def test_identical_tables_and_metrics_compare(tmp_path):
    rows = [
        [1, 1, 0, 0, 0, 0, 0.9, 0.1, 0.1, 0.1, 0.1],
        [2, 0, 1, 0, 0, 0, 0.1, 0.8, 0.1, 0.1, 0.1],
    ]
    original = write_pred(tmp_path / "orig.csv", rows)
    recheck = write_pred(tmp_path / "recheck.csv", rows)
    thresholds = load_thresholds(_write_thresholds(tmp_path))
    result = compare_prediction_tables(
        original,
        recheck,
        thresholds=thresholds,
        model_name="cnn",
        expected_rows=2,
    )
    assert result == {
        "rows": 2,
        "max_abs_score_diff": 0.0,
        "decision_changes": {"A1": 0, "A2": 0},
    }
    metrics = make_metrics()
    compared = compare_metrics(metrics, make_metrics(), expected_sample_count=2)
    assert compared["metric_fields_compared"] == 140
    assert compared["max_abs_metric_diff"] == 0.0
    assert compared["changed_metric_fields"] == 0
    assert compared["count_mismatches"] == []


def _write_thresholds(tmp_path: Path) -> Path:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(THRESHOLDS), encoding="utf-8")
    return path


def test_score_difference_changes_decision(tmp_path):
    original_rows = [
        [1, 1, 0, 0, 0, 0, 0.50, 0.1, 0.1, 0.1, 0.1],
        [2, 0, 1, 0, 0, 0, 0.1, 0.8, 0.1, 0.1, 0.1],
    ]
    recheck_rows = [
        [1, 1, 0, 0, 0, 0, 0.499, 0.1, 0.1, 0.1, 0.1],
        [2, 0, 1, 0, 0, 0, 0.1, 0.8, 0.1, 0.1, 0.1],
    ]
    original = write_pred(tmp_path / "orig.csv", original_rows)
    recheck = write_pred(tmp_path / "recheck.csv", recheck_rows)
    thresholds = load_thresholds(_write_thresholds(tmp_path))
    result = compare_prediction_tables(
        original,
        recheck,
        thresholds=thresholds,
        model_name="cnn",
        expected_rows=2,
    )
    assert result["max_abs_score_diff"] == pytest.approx(0.001)
    assert result["decision_changes"] == {"A1": 1, "A2": 0}


@pytest.mark.parametrize(
    "rows",
    [
        [[1, 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5]],
        [[1, 1, 0, 0, 0, 1.2, 0.5, 0.5, 0.5, 0.5, 0.5]],
        [[1, 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, math.nan]],
        [[1, 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5],
         [1, 0, 1, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5]],
        [["x", 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5]],
    ],
)
def test_invalid_prediction_rows_rejected(tmp_path, rows):
    path = write_pred(tmp_path / "bad.csv", rows)
    with pytest.raises(ValueError):
        read_predictions(path)


def test_table_mismatch_and_truth_difference_rejected(tmp_path):
    original = write_pred(
        tmp_path / "orig.csv",
        [[1, 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5]],
    )
    recheck = write_pred(
        tmp_path / "recheck.csv",
        [[2, 1, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5]],
    )
    thresholds = load_thresholds(_write_thresholds(tmp_path))
    with pytest.raises(ValueError):
        compare_prediction_tables(
            original,
            recheck,
            thresholds=thresholds,
            model_name="cnn",
            expected_rows=1,
        )
    recheck_truth = write_pred(
        tmp_path / "truth.csv",
        [[1, 0, 1, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5]],
    )
    with pytest.raises(ValueError):
        compare_prediction_tables(
            original,
            recheck_truth,
            thresholds=thresholds,
            model_name="cnn",
            expected_rows=1,
        )
    with pytest.raises(FileNotFoundError):
        read_predictions(tmp_path / "missing.csv")


def test_metrics_differences_and_invalid_values():
    original = make_metrics(0.5)
    changed = make_metrics(0.5)
    changed["test"]["cnn"]["fixed"]["HYP"]["f1"] = 0.6
    changed["test"]["cnn"]["fixed"]["MI"]["tp"] = 0
    changed["test"]["cnn"]["fixed"]["MI"]["tn"] = 2
    result = compare_metrics(original, changed, expected_sample_count=2)
    assert result["metric_fields_compared"] == 140
    assert result["max_abs_metric_diff"] == pytest.approx(0.1)
    assert result["changed_metric_fields"] == 1
    assert result["count_mismatches"]

    invalid = make_metrics(0.5)
    invalid["test"]["cnn"]["fixed"]["HYP"]["f1"] = float("nan")
    with pytest.raises(ValueError):
        compare_metrics(original, invalid, expected_sample_count=2)

    missing = make_metrics(0.5)
    del missing["test"]["cnn"]["fixed"]["HYP"]
    with pytest.raises(ValueError):
        compare_metrics(original, missing, expected_sample_count=2)

@pytest.fixture
def cli_inputs(tmp_path):
    rows = [[1, 1, 0, 0, 0, 0, *([0.6] * 5)], [2, 0, 1, 0, 0, 0, *([0.3] * 5)]]
    for name in ("source", "repeat"):
        root = tmp_path / name
        for model in ("cnn", "cnn_weighted"):
            write_pred(root / "inference" / f"{model}.csv", rows)
        (root / "results").mkdir()
        (root / "results/metrics.json").write_text(json.dumps(make_metrics()), encoding="utf-8")
    return ["--original-root", str(tmp_path / "source"), "--recheck-root", str(tmp_path / "repeat"),
            "--thresholds", str(_write_thresholds(tmp_path)), "--expected-rows", "2",
            "--expected-sample-count", "2"]


@pytest.mark.parametrize("target", [
    "source/results/metrics.json", "repeat/results/metrics.json", "thresholds.json",
    "source/inference/cnn.csv", "repeat/inference/cnn_weighted.csv", "frozen/best.pt",
    "old.json", "repeat/inference/../results/metrics.json",
])
def test_output_never_replaces_existing_files(tmp_path, cli_inputs, target):
    output = tmp_path / target
    if not output.exists():
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(b"keep original bytes")
    before = output.read_bytes()
    assert main(cli_inputs + ["--output", str(output)]) != 0
    assert output.read_bytes() == before


def test_cli_distinguishes_difference_and_keeps_diagnostic(tmp_path, cli_inputs):
    new = tmp_path / "out/summary.json"
    assert main(cli_inputs + ["--output", str(new)]) == 0
    assert json.loads(new.read_text(encoding="utf-8"))["metrics"]["changed_metric_fields"] == 0
    path = tmp_path / "repeat/results/metrics.json"
    data = make_metrics()
    data["test"]["cnn"]["fixed"]["macro"]["f1"] = 0.42
    path.write_text(json.dumps(data), encoding="utf-8")
    diff = tmp_path / "out/diff.json"
    assert main(cli_inputs + ["--output", str(diff)]) == 3
    assert json.loads(diff.read_text(encoding="utf-8"))["metrics"]["changed_metric_fields"] == 1
