"""Day05 C：正式测试集评分、冻结输入核验、错误案例与回滚测试。"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate as evaluate_module
import src.final_evaluation as final_module
from src.evaluation import (
    FULL_VAL_COUNT,
    PREDICTION_COLUMNS,
    sha256_file,
)
from src.final_evaluation import (
    EXPECTED_FREEZE_MANIFEST_SHA256,
    MODEL_FILES,
    MODEL_NAMES,
    TEST_SAMPLE_COUNT,
    build_final_outputs,
    build_test_reference,
    evaluate_test_predictions,
    select_error_cases,
    validate_day04_freeze,
)
from src.metrics import LABELS, score_labels

ROOT = Path(__file__).resolve().parents[1]
CODE_BY_INDEX = (
    "{'NORM': 100.0}",
    "{'IMI': 100.0}",
    "{'ST1': 100.0}",
    "{'CD1': 100.0}",
    "{'LVH': 100.0}",
)
CNN_POS = [0.90, 0.42, 0.36, 0.35, 0.23]
CNN_NEG = 0.10
WEIGHTED_POS = [0.50, 0.65, 0.59, 0.60, 0.70]
WEIGHTED_NEG = 0.10


def make_statements():
    rows = [
        ("NORM", 1.0, "NORM"),
        ("IMI", 1.0, "MI"),
        ("ST1", 1.0, "STTC"),
        ("CD1", 1.0, "CD"),
        ("LVH", 1.0, "HYP"),
        ("SR", np.nan, np.nan),
    ]
    return pd.DataFrame(
        [
            {"code": code, "diagnostic": diag, "diagnostic_class": cls}
            for code, diag, cls in rows
        ]
    ).set_index("code")


def make_official_rows():
    rows = []
    for index in range(TEST_SAMPLE_COUNT):
        rows.append(
            {
                "ecg_id": 300000 + index,
                "patient_id": 3000000 + index,
                "strat_fold": 10,
                "scp_codes": CODE_BY_INDEX[index % 5],
            }
        )
    rows.extend(
        [
            {
                "ecg_id": 399998,
                "patient_id": 3999998,
                "strat_fold": 10,
                "scp_codes": "{'SR': 100.0}",
            },
            {
                "ecg_id": 399997,
                "patient_id": 3999997,
                "strat_fold": 9,
                "scp_codes": CODE_BY_INDEX[0],
            },
            {
                "ecg_id": 399996,
                "patient_id": 3999996,
                "strat_fold": 1,
                "scp_codes": CODE_BY_INDEX[1],
            },
        ]
    )
    return list(reversed(rows))


@pytest.fixture(scope="module")
def synthetic_data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("day05_data") / "data"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(make_official_rows()).to_csv(
        root / "ptbxl_database.csv", index=False
    )
    make_statements().to_csv(root / "scp_statements.csv")
    return root


def expected_ids() -> list[int]:
    return list(range(300000, 300000 + TEST_SAMPLE_COUNT))


def expected_truth() -> np.ndarray:
    y = np.zeros((TEST_SAMPLE_COUNT, len(LABELS)), dtype=np.int64)
    for index in range(TEST_SAMPLE_COUNT):
        y[index, index % len(LABELS)] = 1
    return y


def scores_for(model_name: str, y: np.ndarray) -> np.ndarray:
    positive = CNN_POS if model_name == "cnn" else WEIGHTED_POS
    negative = CNN_NEG if model_name == "cnn" else WEIGHTED_NEG
    p = np.full_like(y, negative, dtype=float)
    for column in range(len(LABELS)):
        p[y[:, column] == 1, column] = positive[column]
    return p


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def write_prediction_csv(path: Path, ids, y, p, *, reverse: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        [ecg_id, *row_y, *row_p]
        for ecg_id, row_y, row_p in zip(ids, y.tolist(), p.tolist())
    ]
    if reverse:
        rows.reverse()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        writer.writerows(rows)
    return path


def setup_day05_bundle(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    day04 = artifacts / "day04"
    day04.mkdir(parents=True, exist_ok=True)
    write_json(day04 / "metrics.json", {"val": {}})
    thresholds_payload = {
        "split": "val",
        "labels": list(LABELS),
        "thresholds": {
            "cnn": [0.45, 0.38, 0.34, 0.34, 0.23],
            "cnn_weighted": [0.46, 0.63, 0.59, 0.60, 0.74],
        },
    }
    write_json(day04 / "thresholds.json", thresholds_payload)
    sha_map = {
        "metrics.json": sha256_file(day04 / "metrics.json"),
        "thresholds.json": sha256_file(day04 / "thresholds.json"),
    }
    best_hashes = {}
    for model_name in MODEL_NAMES:
        model_dir = artifacts / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        for file_name in MODEL_FILES:
            path = model_dir / file_name
            path.write_bytes(f"{model_name}:{file_name}\n".encode())
            sha_map[f"{model_name}/{file_name}"] = sha256_file(path)
        best_hashes[model_name] = sha256_file(model_dir / "best.pt")
    manifest = {
        "split": "val",
        "sample_count": FULL_VAL_COUNT,
        "labels": list(LABELS),
        "sha256": sha_map,
    }
    manifest_path = write_json(day04 / "manifest.json", manifest)
    freeze_sha = sha256_file(manifest_path)

    inference_dir = artifacts / "day05" / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)
    y = expected_truth()
    ids = expected_ids()
    csv_hashes = {}
    for model_name in MODEL_NAMES:
        path = inference_dir / f"{model_name}.csv"
        write_prediction_csv(path, ids, y, scores_for(model_name, y))
        csv_hashes[f"{model_name}.csv"] = sha256_file(path)
    info = {
        "split": "test",
        "sample_count": TEST_SAMPLE_COUNT,
        "labels": list(LABELS),
        "freeze_sha256": freeze_sha,
        "sha256": csv_hashes,
        "model_sha256": best_hashes,
    }
    info_path = write_json(inference_dir / "inference.json", info)
    return {
        "artifacts": artifacts,
        "freeze_sha": freeze_sha,
        "inference_sha": sha256_file(info_path),
        "info_path": info_path,
        "inference_dir": inference_dir,
        "day04": day04,
        "thresholds_sha": sha_map["thresholds.json"],
    }


def refresh_inference_hashes(artifacts: Path):
    info_path = artifacts / "day05" / "inference" / "inference.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for model_name in MODEL_NAMES:
        name = f"{model_name}.csv"
        info["sha256"][name] = sha256_file(
            artifacts / "day05" / "inference" / name
        )
    write_json(info_path, info)
    return info


def old_outputs(artifacts: Path):
    out_dir = artifacts / "day05" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    content = {
        "metrics.json": b"old metrics\n",
        "comparison.md": b"old comparison\n",
        "manifest.json": b"old manifest\n",
    }
    for name, data in content.items():
        (out_dir / name).write_bytes(data)
    return out_dir, content


def snapshot_inputs(artifacts: Path, data_root: Path):
    paths = []
    for path in sorted(artifacts.rglob("*")):
        if path.is_file() and "results" not in path.parts:
            paths.append(path)
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        paths.append(data_root / name)
    return {str(path.relative_to(path.anchor)): sha256_file(path) for path in paths}


def cli_test_args(data_root, artifacts_root):
    return [
        "--split",
        "test",
        "--data-root",
        str(data_root),
        "--artifacts-root",
        str(artifacts_root),
    ]


def test_small_array_hand_counts_and_threshold_equality():
    y = np.zeros((4, len(LABELS)), dtype=int)
    p = np.zeros((4, len(LABELS)), dtype=float)
    y[:, 0] = [1, 1, 0, 0]
    p[:, 0] = [0.50, 0.4999, 0.50, 0.20]
    result = score_labels(y, p, np.full(len(LABELS), 0.50))
    entry = result["NORM"]
    assert (entry["tp"], entry["fp"], entry["tn"], entry["fn"]) == (1, 1, 1, 1)
    assert entry["precision"] == pytest.approx(0.5)
    assert entry["recall"] == pytest.approx(0.5)
    assert entry["f1"] == pytest.approx(0.5)


def test_test_reference_exact_2158_and_rejects_wrong_count(
    synthetic_data_root, tmp_path
):
    ids, y = build_test_reference(synthetic_data_root)
    assert len(ids) == TEST_SAMPLE_COUNT == 2158
    assert ids == expected_ids()
    assert y.tolist() == expected_truth().tolist()
    assert 399996 not in ids and 399997 not in ids and 399998 not in ids

    small_root = tmp_path / "small_data"
    small_root.mkdir()
    pd.DataFrame(
        [
            {
                "ecg_id": index,
                "patient_id": index,
                "strat_fold": 10,
                "scp_codes": CODE_BY_INDEX[index % 5],
            }
            for index in range(1, 4)
        ]
    ).to_csv(small_root / "ptbxl_database.csv", index=False)
    make_statements().to_csv(small_root / "scp_statements.csv")
    with pytest.raises(ValueError, match="2158"):
        build_test_reference(small_root)


def test_cli_test_success_metrics_manifest_and_comparison(
    tmp_path, synthetic_data_root, monkeypatch, capsys
):
    bundle = setup_day05_bundle(tmp_path)
    monkeypatch.setattr(
        final_module,
        "EXPECTED_FREEZE_MANIFEST_SHA256",
        bundle["freeze_sha"],
    )
    artifacts = bundle["artifacts"]
    before = snapshot_inputs(artifacts, synthetic_data_root)
    assert (
        evaluate_module.main(cli_test_args(synthetic_data_root, artifacts)) == 0
    )
    after = snapshot_inputs(artifacts, synthetic_data_root)
    assert after == before

    out_dir = artifacts / "day05" / "results"
    metrics_path = out_dir / "metrics.json"
    comparison_path = out_dir / "comparison.md"
    manifest_path = out_dir / "manifest.json"
    assert all(path.is_file() for path in (metrics_path, comparison_path, manifest_path))
    assert not list(out_dir.glob("*.tmp"))
    assert not list(out_dir.glob("*.bak"))

    metrics_text = metrics_path.read_text(encoding="utf-8")
    metrics = json.loads(metrics_text)
    assert list(metrics) == ["test"]
    assert list(metrics["test"]) == list(MODEL_NAMES)
    for model_name in MODEL_NAMES:
        assert list(metrics["test"][model_name]) == ["fixed", "tuned"]
        for rule in ("fixed", "tuned"):
            result = metrics["test"][model_name][rule]
            for label in LABELS:
                entry = result[label]
                assert (
                    entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"]
                    == TEST_SAMPLE_COUNT
                )
            micro = result["micro"]
            assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == 10790
        fixed = metrics["test"][model_name]["fixed"]
        tuned = metrics["test"][model_name]["tuned"]
        for key in (*LABELS, "macro", "micro"):
            assert tuned[key]["auroc"] == pytest.approx(fixed[key]["auroc"])
            assert tuned[key]["auprc"] == pytest.approx(fixed[key]["auprc"])

    cnn_fixed = metrics["test"]["cnn"]["fixed"]
    cnn_tuned = metrics["test"]["cnn"]["tuned"]
    weighted_fixed = metrics["test"]["cnn_weighted"]["fixed"]
    weighted_tuned = metrics["test"]["cnn_weighted"]["tuned"]
    assert cnn_fixed["NORM"]["tp"] == 432
    assert cnn_fixed["MI"]["fn"] == 432
    assert cnn_fixed["STTC"]["fn"] == 432
    assert cnn_fixed["CD"]["fn"] == 431
    assert cnn_fixed["HYP"]["fn"] == 431
    for label in LABELS:
        assert cnn_tuned[label]["fn"] == 0
        assert weighted_fixed[label]["fn"] == 0
    assert weighted_tuned["NORM"]["fn"] == 0
    assert weighted_tuned["MI"]["fn"] == 0
    assert weighted_tuned["STTC"]["fn"] == 0
    assert weighted_tuned["CD"]["fn"] == 0
    assert weighted_tuned["HYP"]["fn"] == 431
    assert (cnn_fixed["micro"]["tp"], cnn_fixed["micro"]["fn"]) == (432, 1726)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert list(manifest) == [
        "split",
        "sample_count",
        "labels",
        "freeze_sha256",
        "sha256",
        "inference_sha256",
    ]
    assert manifest["split"] == "test"
    assert manifest["sample_count"] == TEST_SAMPLE_COUNT
    assert manifest["labels"] == list(LABELS)
    assert manifest["freeze_sha256"] == bundle["freeze_sha"]
    assert manifest["inference_sha256"] == bundle["inference_sha"]
    assert list(manifest["sha256"]) == ["metrics.json", "thresholds.json"]
    assert manifest["sha256"]["metrics.json"] == sha256_file(metrics_path)
    assert (
        manifest["sha256"]["thresholds.json"]
        == bundle["thresholds_sha"]
        == sha256_file(bundle["day04"] / "thresholds.json")
    )
    assert "manifest.json" not in manifest["sha256"]

    comparison = comparison_path.read_text(encoding="utf-8")
    for text in (
        "# 正式测试四组成绩",
        "2,158",
        "10,790",
        "## 四组摘要（一行一组）",
        "FN（全部标签）",
        "Macro-F1",
        "Macro-Recall",
        "### A1 · cnn · fixed",
        "### A2 · cnn · tuned",
        "### B1 · cnn_weighted · fixed",
        "### B2 · cnn_weighted · tuned",
        "## 各组七行完整表",
        "不代表临床有效",
    ):
        assert text in comparison
    assert comparison.count("| macro |") == 4
    assert comparison.count("| micro |") == 4
    assert "ecg_id" not in comparison
    assert "300000" not in comparison
    assert "ecg_id" not in metrics_text
    captured = capsys.readouterr()
    assert "正式测试评估通过" in captured.out
    assert "冻结清单 SHA256" in captured.out
    assert "测试结果清单 SHA256" in captured.out


def test_cli_test_shuffled_predictions_same_metrics(
    tmp_path, synthetic_data_root, monkeypatch, capsys
):
    bundle = setup_day05_bundle(tmp_path)
    monkeypatch.setattr(
        final_module,
        "EXPECTED_FREEZE_MANIFEST_SHA256",
        bundle["freeze_sha"],
    )
    artifacts = bundle["artifacts"]
    assert evaluate_module.main(cli_test_args(synthetic_data_root, artifacts)) == 0
    out_dir = artifacts / "day05" / "results"
    first_metrics = (out_dir / "metrics.json").read_bytes()
    capsys.readouterr()

    for model_name in MODEL_NAMES:
        path = artifacts / "day05" / "inference" / f"{model_name}.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        header, data = rows[0], rows[1:]
        data.reverse()
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
    refresh_inference_hashes(artifacts)
    assert evaluate_module.main(cli_test_args(synthetic_data_root, artifacts)) == 0
    assert (out_dir / "metrics.json").read_bytes() == first_metrics


@pytest.mark.parametrize(
    "args",
    [
        ["--split", "test", "--smoke"],
        ["--split", "test", "--compare"],
        ["--split", "test", "--model", "cnn"],
        ["--split", "test", "--predictions", "val.csv"],
    ],
)
def test_cli_test_rejects_mixed_arguments(tmp_path, capsys, args):
    artifacts = tmp_path / "artifacts"
    full_args = args + [
        "--data-root",
        "data",
        "--artifacts-root",
        str(artifacts),
    ]
    assert evaluate_module.main(full_args) == 1
    assert "评估失败" in capsys.readouterr().err
    assert not (artifacts / "day05" / "results").exists()


def test_cli_test_rejects_single_file_output_overrides(tmp_path, capsys):
    assert (
        evaluate_module.run_evaluate(
            split="test",
            data_root=tmp_path / "data",
            artifacts_root=tmp_path / "artifacts",
            out_path=tmp_path / "metrics.json",
        )
        == 1
    )
    assert "评估失败" in capsys.readouterr().err
    assert not (tmp_path / "metrics.json").exists()


@pytest.mark.parametrize(
    "tamper",
    [
        "wrong_id",
        "duplicate_row",
        "missing_row",
        "non_binary_truth",
        "nan_score",
        "out_of_range_score",
        "inference_csv_hash_mismatch",
        "inference_freeze_sha_mismatch",
        "inference_model_sha_mismatch",
        "inference_missing_field",
        "frozen_model_tampered",
        "frozen_manifest_tampered",
        "frozen_thresholds_tampered",
    ],
)
def test_cli_test_validation_tamper_rejected_preserving_old_outputs(
    tmp_path,
    synthetic_data_root,
    monkeypatch,
    capsys,
    tamper,
):
    bundle = setup_day05_bundle(tmp_path)
    monkeypatch.setattr(
        final_module,
        "EXPECTED_FREEZE_MANIFEST_SHA256",
        bundle["freeze_sha"],
    )
    artifacts = bundle["artifacts"]
    out_dir, old = old_outputs(artifacts)
    csv_path = artifacts / "day05" / "inference" / "cnn.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, data = rows[0], rows[1:]
    info_path = artifacts / "day05" / "inference" / "inference.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))

    if tamper == "wrong_id":
        data[-1][0] = "9999999"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "duplicate_row":
        data.append(copy.deepcopy(data[0]))
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "missing_row":
        data.pop()
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "non_binary_truth":
        data[0][1] = "0.8"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "nan_score":
        data[0][6] = "nan"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "out_of_range_score":
        data[0][6] = "1.2"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
        refresh_inference_hashes(artifacts)
    elif tamper == "inference_csv_hash_mismatch":
        data[0][6] = "0.99"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
    elif tamper == "inference_freeze_sha_mismatch":
        info["freeze_sha256"] = "0" * 64
        write_json(info_path, info)
    elif tamper == "inference_model_sha_mismatch":
        info["model_sha256"]["cnn"] = "0" * 64
        write_json(info_path, info)
    elif tamper == "inference_missing_field":
        del info["labels"]
        write_json(info_path, info)
    elif tamper == "frozen_model_tampered":
        (artifacts / "cnn" / "best.pt").write_bytes(b"changed weights")
    elif tamper == "frozen_manifest_tampered":
        manifest = artifacts / "day04" / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    elif tamper == "frozen_thresholds_tampered":
        thresholds = artifacts / "day04" / "thresholds.json"
        thresholds.write_bytes(thresholds.read_bytes() + b"\n")
    else:
        raise AssertionError(tamper)

    before = snapshot_inputs(artifacts, synthetic_data_root)
    assert evaluate_module.main(cli_test_args(synthetic_data_root, artifacts)) == 1
    assert snapshot_inputs(artifacts, synthetic_data_root) == before
    for name, data_bytes in old.items():
        assert (out_dir / name).read_bytes() == data_bytes
    assert not list(out_dir.glob("*.tmp"))
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize("locked_name", ["metrics.json", "comparison.md", "manifest.json"])
def test_cli_test_write_failure_restores_old_outputs(
    tmp_path,
    synthetic_data_root,
    monkeypatch,
    capsys,
    locked_name,
):
    bundle = setup_day05_bundle(tmp_path)
    monkeypatch.setattr(
        final_module,
        "EXPECTED_FREEZE_MANIFEST_SHA256",
        bundle["freeze_sha"],
    )
    artifacts = bundle["artifacts"]
    out_dir, old = old_outputs(artifacts)
    original_replace = evaluate_module.os.replace

    def lock_target(src, dst):
        if Path(dst).name == locked_name:
            raise PermissionError(f"{locked_name} locked")
        original_replace(src, dst)

    monkeypatch.setattr(evaluate_module.os, "replace", lock_target)
    assert evaluate_module.main(cli_test_args(synthetic_data_root, artifacts)) == 1
    assert {path.name: path.read_bytes() for path in out_dir.iterdir()} == old
    assert "评估失败" in capsys.readouterr().err


def test_select_error_cases_round_robin_and_fill():
    ids = [10, 20, 30, 40, 50, 60, 70, 80]
    y = np.zeros((8, len(LABELS)), dtype=int)
    p = np.full((8, len(LABELS)), 0.1, dtype=float)

    y[:, 0] = [1, 0, 1, 0, 0, 0, 0, 0]
    p[:, 0] = [0.4, 0.6, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1]
    y[3, 1] = 1
    p[3, 1] = 0.3
    p[4, 1] = 0.7
    p[5, 3] = 0.9
    y[6, 4] = 1
    y[7, 4] = 1
    thresholds = np.full(len(LABELS), 0.5)

    cases = select_error_cases(ids, y, p, thresholds, max_cases=5)
    assert [case["ecg_id"] for case in cases] == [10, 50, 60, 70, 20]
    assert len({case["ecg_id"] for case in cases}) == 5
    assert {case["error_type"] for case in cases} == {"FN", "FP"}
    assert cases[0]["label"] == "NORM"
    assert cases[0]["error_type"] == "FN"
    assert cases[0]["truth"] == 1
    assert cases[0]["decision"] == 0
    assert cases[0]["threshold"] == pytest.approx(0.5)
    assert "漏报" in cases[0]["explanation"]
    assert cases[2]["label"] == "CD"
    assert cases[2]["error_type"] == "FP"
    assert "误报" in cases[2]["explanation"]

    all_cases = select_error_cases(ids, y, p, thresholds, max_cases=8)
    assert [case["ecg_id"] for case in all_cases] == [
        10,
        50,
        60,
        70,
        20,
        40,
        80,
        30,
    ]
    assert select_error_cases(
        ids, np.zeros((8, 5), dtype=int), np.zeros((8, 5)), thresholds
    ) == []


HAS_REAL_INPUTS = (
    (ROOT / "artifacts" / "day04" / "manifest.json").is_file()
    and (ROOT / "data" / "ptbxl_database.csv").is_file()
)


@pytest.mark.skipif(not HAS_REAL_INPUTS, reason="本机没有真实冻结包和官方 CSV")
def test_real_freeze_and_test_reference_if_available():
    freeze = validate_day04_freeze(ROOT / "artifacts")
    assert freeze["manifest_sha256"] == EXPECTED_FREEZE_MANIFEST_SHA256
    ids, y = build_test_reference(ROOT / "data")
    assert len(ids) == TEST_SAMPLE_COUNT
    assert y.shape == (TEST_SAMPLE_COUNT, len(LABELS))
