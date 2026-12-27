"""Day04 C：阈值搜索、双模型四组对照、清单与回滚测试。"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate as evaluate_module
import src.comparison as comparison_module
from src.comparison import (
    GROUPS,
    MODEL_FILES,
    MODEL_NAMES,
    build_comparison_outputs,
    compute_train_positive_counts,
    render_comparison_markdown,
    search_thresholds,
)
from src.evaluation import (
    FULL_BATCH_SIZE,
    FULL_EPOCHS,
    FULL_SEED,
    FULL_TRAIN_COUNT,
    FULL_VAL_COUNT,
    HISTORY_COLUMNS,
    PREDICTION_COLUMNS,
    build_full_reference,
    sha256_file,
)
from src.metrics import LABELS, score_labels

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "docs" / "03_DSH执行任务书" / "Day01" / "demo.json"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE_BY_INDEX = (
    "{'NORM': 100.0}",
    "{'IMI': 100.0}",
    "{'ST1': 100.0}",
    "{'CD1': 100.0}",
    "{'LVH': 100.0}",
)
ARCHITECTURE = {
    "name": "ECGCNN",
    "conv_blocks": [
        {"in_channels": 12, "out_channels": 16, "kernel_size": 7, "padding": 3, "pool": 2},
        {"in_channels": 16, "out_channels": 32, "kernel_size": 5, "padding": 2, "pool": 2},
        {"in_channels": 32, "out_channels": 64, "kernel_size": 3, "padding": 1, "pool": 2},
    ],
    "activation": "ReLU",
    "global_pool": "AdaptiveAvgPool1d(1)",
    "head": "Linear(64, 5)",
    "output": "logits",
}
SCORE_PROFILES = {
    "cnn": {
        "pos": [0.60, 0.44, 0.70, 0.55, 0.42],
        "neg": [0.20, 0.20, 0.60, 0.49, 0.20],
    },
    "cnn_weighted": {
        "pos": [0.58, 0.52, 0.66, 0.56, 0.54],
        "neg": [0.22, 0.25, 0.58, 0.49, 0.25],
    },
}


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
    for index in range(FULL_TRAIN_COUNT):
        rows.append(
            {
                "ecg_id": 100000 + index,
                "patient_id": 1000000 + index,
                "strat_fold": index % 8 + 1,
                "scp_codes": CODE_BY_INDEX[index % 5],
            }
        )
    rows.append(
        {
            "ecg_id": 999997,
            "patient_id": 9999997,
            "strat_fold": 1,
            "scp_codes": "{'SR': 100.0}",
        }
    )
    for index in range(FULL_VAL_COUNT):
        rows.append(
            {
                "ecg_id": 200000 + index,
                "patient_id": 2000000 + index,
                "strat_fold": 9,
                "scp_codes": CODE_BY_INDEX[index % 5],
            }
        )
    rows.extend(
        [
            {
                "ecg_id": 999998,
                "patient_id": 9999998,
                "strat_fold": 9,
                "scp_codes": "{'SR': 100.0}",
            },
            {
                "ecg_id": 999999,
                "patient_id": 9999999,
                "strat_fold": 10,
                "scp_codes": CODE_BY_INDEX[1],
            },
        ]
    )
    return list(reversed(rows))


@pytest.fixture(scope="module")
def official_data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("day04_data") / "data"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(make_official_rows()).to_csv(
        root / "ptbxl_database.csv", index=False
    )
    make_statements().to_csv(root / "scp_statements.csv")
    return root


@pytest.fixture(scope="module")
def cached_reference(official_data_root):
    return build_full_reference(official_data_root)


@pytest.fixture(scope="module")
def cached_train_counts(official_data_root):
    return compute_train_positive_counts(official_data_root)


@pytest.fixture
def fast_comparison(monkeypatch, cached_reference, cached_train_counts):
    monkeypatch.setattr(
        comparison_module,
        "build_full_reference",
        lambda data_root: cached_reference,
    )
    monkeypatch.setattr(
        comparison_module,
        "compute_train_positive_counts",
        lambda data_root: cached_train_counts,
    )


def expected_val_truth() -> np.ndarray:
    y = np.zeros((FULL_VAL_COUNT, len(LABELS)), dtype=np.int64)
    for index in range(FULL_VAL_COUNT):
        y[index, index % len(LABELS)] = 1
    return y


def expected_val_ids() -> list[int]:
    return list(range(200000, 200000 + FULL_VAL_COUNT))


def scores_for(model_name: str, y: np.ndarray) -> np.ndarray:
    profile = SCORE_PROFILES[model_name]
    p = np.zeros_like(y, dtype=float)
    for column in range(len(LABELS)):
        positive = y[:, column] == 1
        p[positive, column] = profile["pos"][column]
        p[~positive, column] = profile["neg"][column]
    return p


def make_config(model_name: str, train_counts: list[int]):
    config = {
        "run": "full",
        "model": model_name,
        "architecture": ARCHITECTURE,
        "labels": list(LABELS),
        "leads": list(LEADS),
        "seed": FULL_SEED,
        "epochs": FULL_EPOCHS,
        "batch_size": FULL_BATCH_SIZE,
        "lr": 0.001,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "std_floor": 1e-6,
        "selection": {
            "train": "官方 fold 1–8 且至少一个阳性标签，全部记录",
            "val": "官方 fold 9 且至少一个阳性标签，全部记录",
        },
        "train_count": FULL_TRAIN_COUNT,
        "val_count": FULL_VAL_COUNT,
        "best_epoch": 5 if model_name == "cnn" else 3,
        "best_macro_auroc": 1.0,
    }
    if model_name == "cnn_weighted":
        config["train_positive_counts"] = list(train_counts)
        config["pos_weight"] = [
            (FULL_TRAIN_COUNT - count) / count for count in train_counts
        ]
    return config


def make_normalization():
    return {
        "leads": list(LEADS),
        "mean": [0.01 * index for index in range(12)],
        "std": [1.0 + 0.1 * index for index in range(12)],
        "std_floor": 1e-6,
    }


def make_history_rows(best_epoch: int):
    rows = []
    for epoch in range(1, FULL_EPOCHS + 1):
        value = 1.0 if epoch == best_epoch else 0.70 + 0.01 * epoch
        rows.append([epoch, "0.5", "0.4", repr(float(value))])
    return rows


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def write_rows_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def setup_artifacts(
    tmp_path: Path,
    train_counts: list[int],
    *,
    reverse_predictions: bool = True,
    config_modifier=None,
    normalization_modifier=None,
    history_modifier=None,
):
    artifacts = tmp_path / "artifacts"
    y = expected_val_truth()
    ids = expected_val_ids()
    for model_name in MODEL_NAMES:
        model_dir = artifacts / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        p = scores_for(model_name, y)
        rows = [
            [ecg_id, *row_y, *row_p]
            for ecg_id, row_y, row_p in zip(ids, y.tolist(), p.tolist())
        ]
        if reverse_predictions:
            rows.reverse()
        write_rows_csv(model_dir / "val.csv", PREDICTION_COLUMNS, rows)

        config = make_config(model_name, train_counts)
        if config_modifier is not None:
            config = config_modifier(model_name, config) or config
        write_json(model_dir / "config.json", config)

        normalization = make_normalization()
        if normalization_modifier is not None:
            normalization = (
                normalization_modifier(model_name, normalization) or normalization
            )
        write_json(model_dir / "normalization.json", normalization)

        history = make_history_rows(5 if model_name == "cnn" else 3)
        if history_modifier is not None:
            history = history_modifier(model_name, history) or history
        write_rows_csv(model_dir / "history.csv", HISTORY_COLUMNS, history)
        (model_dir / "best.pt").write_bytes(f"weights:{model_name}\n".encode())
    return artifacts


def old_outputs(artifacts: Path):
    out_dir = artifacts / "day04"
    out_dir.mkdir(parents=True, exist_ok=True)
    content = {
        "metrics.json": b"old metrics\n",
        "thresholds.json": b"old thresholds\n",
        "comparison.md": b"old comparison\n",
        "manifest.json": b"old manifest\n",
    }
    for name, data in content.items():
        (out_dir / name).write_bytes(data)
    return out_dir, content


def compare_args(data_root, artifacts_root):
    return [
        "--split",
        "val",
        "--compare",
        "--data-root",
        str(data_root),
        "--artifacts-root",
        str(artifacts_root),
    ]


def test_search_thresholds_examples_ties_and_raising():
    y = np.zeros((10, len(LABELS)), dtype=int)
    p = np.zeros((10, len(LABELS)), dtype=float)

    # y=[1,0], p=[0.42,0.40] -> 0.42
    y[0, 0] = 1
    p[0, 0], p[1, 0] = 0.42, 0.40

    # 并列候选 0.49 与 0.51（0.50 更差）-> 0.51
    y[:4, 1] = 1
    p[:, 1] = [
        0.60,
        0.60,
        0.495,
        0.495,
        0.505,
        0.505,
        0.505,
        0.505,
        0.20,
        0.20,
    ]

    # 反向调高：正例 0.70、负例 0.60 -> 0.61
    y[0, 2] = 1
    p[0, 2], p[1, 2] = 0.70, 0.60

    # 分数正好等于门槛 0.50 -> 0.50
    y[0, 3] = 1
    p[0, 3], p[1, 3] = 0.50, 0.49

    # 普通区间含 0.50 -> 0.50
    y[0, 4] = 1
    p[0, 4], p[1, 4] = 0.60, 0.30

    assert search_thresholds(y, p) == pytest.approx(
        [0.42, 0.51, 0.61, 0.50, 0.50]
    )


def test_search_thresholds_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        search_thresholds(np.zeros((2, 4)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        search_thresholds(
            np.array([[0.5, 0, 0, 0, 0]]), np.zeros((1, 5))
        )
    with pytest.raises(ValueError):
        search_thresholds(
            np.array([[1, 0, 0, 0, 0]]),
            np.array([[np.nan, 0, 0, 0, 0]]),
        )
    with pytest.raises(ValueError):
        search_thresholds(
            np.array([[1, 0, 0, 0, 0]]),
            np.array([[1.2, 0, 0, 0, 0]]),
        )


def test_tuned_f1_not_below_fixed_and_ranking_invariant_on_demo():
    demo = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    records = demo["records"]
    y = np.array([row["y"] for row in records], dtype=int)
    p = np.array([row["p"] for row in records], dtype=float)
    fixed_thresholds = np.full(len(LABELS), 0.5)
    fixed = score_labels(y, p, fixed_thresholds)
    tuned_thresholds = search_thresholds(y, p)
    tuned = score_labels(y, p, np.asarray(tuned_thresholds))
    for label in LABELS:
        assert tuned[label]["f1"] >= fixed[label]["f1"] - 1e-15
        assert tuned[label]["auroc"] == pytest.approx(fixed[label]["auroc"])
        assert tuned[label]["auprc"] == pytest.approx(fixed[label]["auprc"])
    for aggregate in ("macro", "micro"):
        assert tuned[aggregate]["auroc"] == pytest.approx(
            fixed[aggregate]["auroc"]
        )
        assert tuned[aggregate]["auprc"] == pytest.approx(
            fixed[aggregate]["auprc"]
        )


def test_compute_train_positive_counts_from_official_synthetic(
    official_data_root,
):
    assert compute_train_positive_counts(official_data_root) == [
        3417,
        3417,
        3417,
        3417,
        3416,
    ]


def test_build_comparison_outputs_structure_and_invariants(
    tmp_path, fast_comparison, cached_train_counts
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    bundle = build_comparison_outputs(tmp_path, artifacts)
    assert [name for name, _ in bundle["files"]] == [
        "metrics.json",
        "thresholds.json",
        "comparison.md",
        "manifest.json",
    ]
    metrics = bundle["metrics"]
    thresholds = bundle["thresholds"]
    manifest = bundle["manifest"]
    assert list(metrics) == ["val"]
    assert list(metrics["val"]) == list(MODEL_NAMES)
    for model_name in MODEL_NAMES:
        assert list(metrics["val"][model_name]) == ["fixed", "tuned"]
        for rule in ("fixed", "tuned"):
            result = metrics["val"][model_name][rule]
            assert list(result) == list(LABELS) + ["macro", "micro"]
            for label in LABELS:
                entry = result[label]
                assert (
                    entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"]
                    == FULL_VAL_COUNT
                )
                assert entry["f1"] >= 0.0
            micro = result["micro"]
            assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == 10730
        fixed = metrics["val"][model_name]["fixed"]
        tuned = metrics["val"][model_name]["tuned"]
        for key in (*LABELS, "macro", "micro"):
            assert tuned[key]["auroc"] == pytest.approx(fixed[key]["auroc"])
            assert tuned[key]["auprc"] == pytest.approx(fixed[key]["auprc"])
        for label in LABELS:
            assert tuned[label]["f1"] >= fixed[label]["f1"] - 1e-15

    assert thresholds["split"] == "val"
    assert thresholds["labels"] == list(LABELS)
    assert thresholds["thresholds"]["cnn"] == pytest.approx(
        [0.50, 0.44, 0.61, 0.50, 0.42]
    )
    assert thresholds["thresholds"]["cnn_weighted"] == pytest.approx(
        [0.50, 0.50, 0.59, 0.50, 0.50]
    )
    assert metrics["val"]["cnn"]["fixed"]["MI"]["fn"] == 429
    assert metrics["val"]["cnn"]["tuned"]["MI"]["fn"] == 0
    assert metrics["val"]["cnn"]["fixed"]["HYP"]["fn"] == 429
    assert metrics["val"]["cnn"]["tuned"]["HYP"]["fn"] == 0
    assert metrics["val"]["cnn_weighted"]["fixed"]["HYP"]["fn"] == 0

    assert manifest["split"] == "val"
    assert manifest["sample_count"] == FULL_VAL_COUNT
    assert manifest["labels"] == list(LABELS)
    expected_keys = ["metrics.json", "thresholds.json"] + [
        f"{model_name}/{file_name}"
        for model_name in MODEL_NAMES
        for file_name in MODEL_FILES
    ]
    assert list(manifest["sha256"]) == expected_keys
    for key, digest in manifest["sha256"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        if "/" in key:
            assert digest == sha256_file(artifacts / key)
    assert "manifest.json" not in manifest["sha256"]

    comparison = bundle["files"][2][1]
    for heading in (
        "# 验证集四组对照",
        "## 门槛",
        "## 四组总体指标（macro）",
        "## 四组总体指标（micro）",
        "## 五类漏报（FN）与误报（FP）",
        "## 重点类别：HYP 与 MI（区分数量与比例）",
        "漏报比例 FN/(TP+FN)",
        "## 净变化（比较后 − 比较前）",
        "普通版换门槛（A1 → A2）",
        "加权版换门槛（B1 → B2）",
        "固定门槛换训练方法（A1 → B1）",
        "不能断言逐条纠正",
        "不代表临床有效",
    ):
        assert heading in comparison
    for marker in ("A1", "A2", "B1", "B2", "HYP", "MI"):
        assert marker in comparison
    assert "ecg_id" not in comparison
    assert "HYP FN 429 → 0" in comparison
    json.dumps(bundle["metrics"], allow_nan=False)
    json.dumps(bundle["thresholds"], allow_nan=False)
    json.dumps(bundle["manifest"], allow_nan=False)


def test_pos_weight_within_relative_tolerance_accepted(
    tmp_path, fast_comparison, cached_train_counts
):
    def adjust(model_name, config):
        if model_name == "cnn_weighted":
            config["pos_weight"][0] *= 1.0 + 5e-7
        return config

    artifacts = setup_artifacts(
        tmp_path, cached_train_counts, config_modifier=adjust
    )
    bundle = build_comparison_outputs(tmp_path, artifacts)
    assert bundle["sample_count"] == FULL_VAL_COUNT


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_counts",
        "wrong_weight_column",
        "weight_off",
        "missing_counts",
        "missing_weights",
    ],
)
def test_weighted_config_validation_rejects_bad_weights(
    tmp_path, fast_comparison, cached_train_counts, scenario
):
    def mutate(model_name, config):
        if model_name != "cnn_weighted":
            return config
        if scenario == "wrong_counts":
            config["train_positive_counts"] = list(
                reversed(config["train_positive_counts"])
            )
        elif scenario == "wrong_weight_column":
            config["pos_weight"] = list(reversed(config["pos_weight"]))
        elif scenario == "weight_off":
            config["pos_weight"][0] *= 1.00001
        elif scenario == "missing_counts":
            del config["train_positive_counts"]
        elif scenario == "missing_weights":
            del config["pos_weight"]
        return config

    artifacts = setup_artifacts(
        tmp_path, cached_train_counts, config_modifier=mutate
    )
    with pytest.raises(ValueError):
        build_comparison_outputs(tmp_path, artifacts)


@pytest.mark.parametrize(
    "target",
    ["architecture", "lr", "selection", "normalization"],
)
def test_shared_config_and_normalization_mismatch_rejected(
    tmp_path, fast_comparison, cached_train_counts, target
):
    if target == "normalization":
        def adjust_norm(model_name, normalization):
            if model_name == "cnn_weighted":
                normalization["mean"][0] += 0.1
            return normalization

        artifacts = setup_artifacts(
            tmp_path, cached_train_counts, normalization_modifier=adjust_norm
        )
    else:
        def adjust_config(model_name, config):
            if model_name == "cnn_weighted":
                if target == "architecture":
                    config["architecture"] = {"name": "OTHER"}
                elif target == "lr":
                    config["lr"] = 0.002
                elif target == "selection":
                    config["selection"] = {"train": "other", "val": "other"}
            return config

        artifacts = setup_artifacts(
            tmp_path, cached_train_counts, config_modifier=adjust_config
        )
    with pytest.raises(ValueError):
        build_comparison_outputs(tmp_path, artifacts)


def test_compare_cli_success_manifest_matches_actual_bytes(
    tmp_path, official_data_root, cached_train_counts, monkeypatch, capsys
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    day03_metrics = artifacts / "cnn" / "metrics.json"
    day03_metrics.write_bytes(b"day03 sentinel\n")
    input_hashes = {
        f"{model_name}/{file_name}": sha256_file(
            artifacts / model_name / file_name
        )
        for model_name in MODEL_NAMES
        for file_name in MODEL_FILES
    }
    assert (
        evaluate_module.main(
            compare_args(official_data_root, artifacts)
        )
        == 0
    )
    out_dir = artifacts / "day04"
    for name in (
        "metrics.json",
        "thresholds.json",
        "comparison.md",
        "manifest.json",
    ):
        assert (out_dir / name).is_file()
    assert day03_metrics.read_bytes() == b"day03 sentinel\n"
    for key, digest in input_hashes.items():
        assert sha256_file(artifacts / key) == digest

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    thresholds = json.loads(
        (out_dir / "thresholds.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (out_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert list(metrics["val"]) == list(MODEL_NAMES)
    assert thresholds["split"] == "val"
    assert manifest["sample_count"] == FULL_VAL_COUNT
    for key, digest in manifest["sha256"].items():
        if "/" in key:
            path = artifacts / key
        else:
            path = out_dir / key
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert "manifest.json" not in manifest["sha256"]
    assert not list(out_dir.glob("*.tmp"))
    assert not list(out_dir.glob("*.bak"))
    captured = capsys.readouterr()
    assert "对照评估通过" in captured.out
    assert "清单 SHA256" in captured.out


def test_compare_cli_shuffled_predictions_keep_numeric_results(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys
):
    artifacts = setup_artifacts(
        tmp_path, cached_train_counts, reverse_predictions=False
    )
    assert evaluate_module.main(compare_args("data", artifacts)) == 0
    out_dir = artifacts / "day04"
    first_metrics = (out_dir / "metrics.json").read_bytes()
    first_thresholds = (out_dir / "thresholds.json").read_bytes()
    capsys.readouterr()

    for model_name in MODEL_NAMES:
        path = artifacts / model_name / "val.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        header, data = rows[0], rows[1:]
        data.reverse()
        write_rows_csv(path, header, data)

    assert evaluate_module.main(compare_args("data", artifacts)) == 0
    assert (out_dir / "metrics.json").read_bytes() == first_metrics
    assert (out_dir / "thresholds.json").read_bytes() == first_thresholds


@pytest.mark.parametrize(
    "args",
    [
        ["--split", "val", "--compare", "--smoke"],
        ["--split", "val", "--compare", "--model", "cnn"],
        ["--split", "val", "--compare", "--predictions", "val.csv"],
        ["--split", "test", "--compare"],
    ],
)
def test_compare_cli_rejects_mixed_arguments_and_test_split(
    tmp_path, capsys, args
):
    artifacts = tmp_path / "artifacts"
    full_args = args + [
        "--data-root",
        "data",
        "--artifacts-root",
        str(artifacts),
    ]
    assert evaluate_module.main(full_args) == 1
    assert "评估失败" in capsys.readouterr().err
    assert not (artifacts / "day04").exists()


def test_compare_cli_rejects_single_file_output_with_compare(tmp_path, capsys):
    assert (
        evaluate_module.run_evaluate(
            compare=True,
            split="val",
            data_root=tmp_path / "data",
            artifacts_root=tmp_path / "artifacts",
            out_path=tmp_path / "metrics.json",
        )
        == 1
    )
    assert "评估失败" in capsys.readouterr().err
    assert not (tmp_path / "metrics.json").exists()


def test_compare_cli_rejects_smoke_without_required_args(tmp_path, capsys):
    assert evaluate_module.main(["--split", "val", "--smoke"]) == 1
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize(
    "missing",
    [
        ("cnn", "best.pt"),
        ("cnn", "config.json"),
        ("cnn", "normalization.json"),
        ("cnn", "history.csv"),
        ("cnn", "val.csv"),
        ("cnn_weighted", "best.pt"),
    ],
)
def test_compare_cli_missing_model_files_preserve_old_outputs(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys, missing
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    model_name, file_name = missing
    (artifacts / model_name / file_name).unlink()
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    for name, data in old.items():
        assert (out_dir / name).read_bytes() == data
    assert not list(out_dir.glob("*.tmp"))
    assert "评估失败" in capsys.readouterr().err


def test_compare_cli_config_swap_and_weight_column_rejected_preserving_outputs(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    cnn_path = artifacts / "cnn" / "config.json"
    weighted_path = artifacts / "cnn_weighted" / "config.json"
    cnn_bytes = cnn_path.read_bytes()
    weighted_bytes = weighted_path.read_bytes()
    cnn_path.write_bytes(weighted_bytes)
    weighted_path.write_bytes(cnn_bytes)
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    for name, data in old.items():
        assert (out_dir / name).read_bytes() == data
    assert "评估失败" in capsys.readouterr().err


def test_input_hash_change_during_comparison_rejected(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    original = comparison_module._evaluate_model_bundle
    changed = {"done": False}

    def mutate_after_bundle(model_dir, model_name, *args, **kwargs):
        result = original(model_dir, model_name, *args, **kwargs)
        if model_name == "cnn_weighted" and not changed["done"]:
            (artifacts / "cnn" / "best.pt").write_bytes(b"changed during run")
            changed["done"] = True
        return result

    monkeypatch.setattr(
        comparison_module, "_evaluate_model_bundle", mutate_after_bundle
    )
    with pytest.raises(ValueError, match="输入文件在核对期间发生变化"):
        build_comparison_outputs(tmp_path, artifacts)


def test_compare_cli_missing_official_data_preserves_old_outputs(
    tmp_path, cached_train_counts, capsys
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    assert (
        evaluate_module.main(
            compare_args(tmp_path / "missing-data", artifacts)
        )
        == 1
    )
    for name, data in old.items():
        assert (out_dir / name).read_bytes() == data
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize(
    "tamper",
    [
        "replace_id",
        "change_label",
        "delete_row",
        "duplicate_row",
        "non_binary_truth",
        "nan_score",
        "inf_score",
        "wrong_best_epoch",
        "bad_macro_auroc",
    ],
)
def test_compare_cli_prediction_and_best_epoch_tamper_rejected(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys, tamper
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    prediction_path = artifacts / "cnn" / "val.csv"
    with prediction_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.reader(handle))
    header, data = csv_rows[0], csv_rows[1:]
    if tamper == "replace_id":
        data[0][0] = "9999999"
    elif tamper == "change_label":
        data[0][1] = "1" if data[0][1] == "0" else "0"
    elif tamper == "delete_row":
        data = data[:-1]
    elif tamper == "duplicate_row":
        data.append(copy.deepcopy(data[0]))
    elif tamper == "non_binary_truth":
        data[0][1] = "0.8"
    elif tamper == "nan_score":
        data[0][6] = "nan"
    elif tamper == "inf_score":
        data[0][6] = "inf"
    elif tamper == "wrong_best_epoch":
        config_path = artifacts / "cnn" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["best_epoch"] = 4
        write_json(config_path, config)
    elif tamper == "bad_macro_auroc":
        config_path = artifacts / "cnn" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["best_macro_auroc"] = 0.99
        write_json(config_path, config)
    else:
        raise AssertionError(tamper)
    if tamper not in ("wrong_best_epoch", "bad_macro_auroc"):
        write_rows_csv(prediction_path, header, data)

    before_hashes = {
        f"{model_name}/{file_name}": sha256_file(
            artifacts / model_name / file_name
        )
        for model_name in MODEL_NAMES
        for file_name in MODEL_FILES
    }
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    for name, data_bytes in old.items():
        assert (out_dir / name).read_bytes() == data_bytes
    for key, digest in before_hashes.items():
        assert sha256_file(artifacts / key) == digest
    assert not list(out_dir.glob("*.tmp"))
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize("locked_name", ["thresholds.json", "manifest.json"])
def test_compare_cli_locked_output_restores_previous_outputs(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys, locked_name
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    original_replace = evaluate_module.os.replace

    def lock_target(src, dst):
        if Path(dst).name == locked_name:
            raise PermissionError(f"{locked_name} locked")
        original_replace(src, dst)

    monkeypatch.setattr(evaluate_module.os, "replace", lock_target)
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    assert {path.name: path.read_bytes() for path in out_dir.iterdir()} == old
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize("existing", [True, False])
def test_compare_cli_first_write_failure_leaves_no_partial_outputs(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys, existing
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir = artifacts / "day04"
    old = {}
    if existing:
        out_dir, old = old_outputs(artifacts)
    original_replace = evaluate_module.os.replace

    def fail_first(src, dst):
        if Path(dst).name == "metrics.json":
            raise PermissionError("first output locked")
        original_replace(src, dst)

    monkeypatch.setattr(evaluate_module.os, "replace", fail_first)
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    if existing:
        assert {path.name: path.read_bytes() for path in out_dir.iterdir()} == old
    else:
        assert not (out_dir / "metrics.json").exists()
        assert not (out_dir / "manifest.json").exists()
        assert not list(out_dir.glob("*.tmp")) if out_dir.exists() else True
    assert "评估失败" in capsys.readouterr().err


def test_compare_cli_failed_rollback_warns_and_keeps_backup(
    tmp_path, fast_comparison, cached_train_counts, monkeypatch, capsys
):
    artifacts = setup_artifacts(tmp_path, cached_train_counts)
    out_dir, old = old_outputs(artifacts)
    original_replace = evaluate_module.os.replace

    def lock_after_first_write(src, dst):
        dst_path = Path(dst)
        if dst_path.name == "thresholds.json" or (
            dst_path.name == "metrics.json"
            and dst_path.read_bytes() != old["metrics.json"]
        ):
            raise PermissionError("locked")
        original_replace(src, dst)

    monkeypatch.setattr(
        evaluate_module.os, "replace", lock_after_first_write
    )
    assert evaluate_module.main(compare_args("data", artifacts)) == 1
    err = capsys.readouterr().err
    assert "回滚失败" in err
    assert "未更新" not in err
    backup_files = [
        path
        for path in out_dir.iterdir()
        if path.is_file() and ".bak" in path.name
    ]
    assert backup_files
    assert any(path.read_bytes() == old["metrics.json"] for path in backup_files)


@pytest.mark.parametrize("key", ["architecture", "lr", "selection"])
def test_compare_cli_both_configs_missing_required_field_preserves_previous_results(
    tmp_path, fast_comparison, cached_train_counts, capsys, key
):
    def remove_field(model, config):
        del config[key]
        return config

    root = setup_artifacts(tmp_path, cached_train_counts, config_modifier=remove_field)
    output, previous = old_outputs(root)
    assert evaluate_module.main(compare_args("data", root)) == 1
    assert key in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous


@pytest.mark.parametrize("field, value", [
    ("architecture", None), ("architecture", {}), ("architecture", {"name": " "}),
    ("lr", 0), ("lr", -0.001), ("lr", True),
    ("selection", {}), ("selection", {"train": "fold 1-8", "val": " "}),
    ("selection", {"train": "fold 9", "val": "fold 9"}),
])
def test_both_configs_invalid_comparison_fields_rejected(field, value):
    configs = {name: make_config(name, [5] * 5) for name in ("cnn", "cnn_weighted")}
    for config in configs.values():
        config[field] = value
    with pytest.raises(ValueError, match=field):
        comparison_module._validate_shared_config_fields(configs)
