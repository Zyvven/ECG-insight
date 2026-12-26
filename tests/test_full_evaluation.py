"""Day03 C：完整验证集评分、配置/历史核对与输出汇总测试。"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate as evaluate_module
from src.evaluation import (
    FULL_BATCH_SIZE,
    FULL_EPOCHS,
    FULL_SEED,
    FULL_TRAIN_COUNT,
    FULL_VAL_COUNT,
    HISTORY_COLUMNS,
    MAX_BEST_AUROC_DIFF,
    PREDICTION_COLUMNS,
    REQUIRED_FULL_CONFIG_KEYS,
    build_full_reference,
    build_reference,
    check_best_auroc_consistency,
    check_history_budget,
    evaluate_full_validation,
    evaluate_predictions,
    load_full_config,
    load_history,
    render_validation_summary,
    sha256_file,
    validate_full_config,
)
from src.metrics import LABELS, score_labels

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE_BY_INDEX = (
    "{'NORM': 100.0}",
    "{'IMI': 100.0}",
    "{'ST1': 100.0}",
    "{'CD1': 100.0}",
    "{'LVH': 100.0}",
)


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


def write_official_tables(data_root: Path, rows: list[dict]):
    data_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_root / "ptbxl_database.csv", index=False)
    make_statements().to_csv(data_root / "scp_statements.csv")
    return data_root


def make_full_rows(extra_valid: int = 0):
    rows = []
    for index in range(FULL_VAL_COUNT + extra_valid):
        rows.append(
            {
                "ecg_id": index + 1,
                "patient_id": 100000 + index,
                "strat_fold": 9,
                "scp_codes": CODE_BY_INDEX[index % 5],
            }
        )
    rows.extend(
        [
            {
                "ecg_id": 50000,
                "patient_id": 500000,
                "strat_fold": 9,
                "scp_codes": "{'SR': 100.0}",
            },
            {
                "ecg_id": 50001,
                "patient_id": 500001,
                "strat_fold": 1,
                "scp_codes": CODE_BY_INDEX[0],
            },
            {
                "ecg_id": 50002,
                "patient_id": 500002,
                "strat_fold": 10,
                "scp_codes": CODE_BY_INDEX[1],
            },
        ]
    )
    return list(reversed(rows))


def full_truth() -> np.ndarray:
    y = np.zeros((FULL_VAL_COUNT, len(LABELS)), dtype=np.int64)
    for index in range(FULL_VAL_COUNT):
        y[index, index % len(LABELS)] = 1
    return y


def full_scores(y: np.ndarray) -> np.ndarray:
    p = np.where(y == 1, 0.9, 0.1).astype(float)
    hyp = LABELS.index("HYP")
    positive = np.flatnonzero(y[:, hyp] == 1)
    p[positive[::2], hyp] = 0.3
    return p


def full_expected_result():
    y = full_truth()
    p = full_scores(y)
    result = score_labels(y, p, np.full(len(LABELS), 0.5))
    return y, p, result


def rows_from_scores(y: np.ndarray, p: np.ndarray):
    ids = list(range(1, len(y) + 1))
    return [
        [ecg_id, *row_y, *row_p]
        for ecg_id, row_y, row_p in zip(ids, y.tolist(), p.tolist())
    ]


def write_prediction_file(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        writer.writerows(rows)
    return path


def write_history_file(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HISTORY_COLUMNS)
        writer.writerows(rows)
    return path


def write_config_file(path: Path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_config(macro_auroc: float = 1.0, **changes):
    config = {
        "run": "full",
        "model": "cnn",
        "labels": list(LABELS),
        "leads": list(LEADS),
        "seed": FULL_SEED,
        "epochs": FULL_EPOCHS,
        "batch_size": FULL_BATCH_SIZE,
        "best_epoch": 5,
        "best_macro_auroc": float(macro_auroc),
        "train_count": FULL_TRAIN_COUNT,
        "val_count": FULL_VAL_COUNT,
    }
    config.update(changes)
    return config


def make_history_rows(macro_auroc: float = 1.0, best_epoch: int = 5):
    values = [0.65 + 0.01 * index for index in range(FULL_EPOCHS)]
    values[best_epoch - 1] = float(macro_auroc)
    rows = []
    for index, value in enumerate(values):
        rows.append(
            [
                index + 1,
                f"{1.0 - 0.01 * index:.6f}",
                f"{0.9 - 0.01 * index:.6f}",
                repr(float(value)),
            ]
        )
    return rows


def setup_full_run(tmp_path: Path, *, reverse: bool = True):
    artifact_dir = tmp_path / "artifacts" / "cnn"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    y, p, result = full_expected_result()
    rows = rows_from_scores(y, p)
    if reverse:
        rows = list(reversed(rows))
    predictions = write_prediction_file(artifact_dir / "val.csv", rows)
    config = write_config_file(
        artifact_dir / "config.json", make_config(result["macro"]["auroc"])
    )
    history = write_history_file(
        artifact_dir / "history.csv", make_history_rows(result["macro"]["auroc"])
    )
    return {
        "dir": artifact_dir,
        "predictions": predictions,
        "config": config,
        "history": history,
        "rows": rows,
        "expected": result,
        "y": y,
        "p": p,
    }


@pytest.fixture(scope="module")
def full_data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("full_data") / "data"
    write_official_tables(root, make_full_rows())
    return root


@pytest.fixture(scope="module")
def cached_full_reference(full_data_root):
    return build_full_reference(full_data_root)


def test_build_full_reference_exact_count_sorted_and_excludes_others(full_data_root):
    ids, y = build_full_reference(full_data_root)
    assert len(ids) == FULL_VAL_COUNT == 2146
    assert ids == list(range(1, 2147))
    assert y.shape == (FULL_VAL_COUNT, len(LABELS))
    assert y.tolist() == full_truth().tolist()
    assert 50000 not in ids and 50001 not in ids and 50002 not in ids

    smoke_ids, smoke_y = build_reference(full_data_root)
    assert smoke_ids == list(range(1, 9))
    assert smoke_y.shape == (8, len(LABELS))


def test_build_full_reference_rejects_wrong_count(tmp_path):
    small_rows = [
        {
            "ecg_id": ecg_id,
            "patient_id": ecg_id,
            "strat_fold": 9,
            "scp_codes": CODE_BY_INDEX[ecg_id % 5],
        }
        for ecg_id in range(1, 9)
    ]
    small_root = write_official_tables(tmp_path / "small", small_rows)
    with pytest.raises(ValueError, match="2146"):
        build_full_reference(small_root)

    extra_root = write_official_tables(tmp_path / "extra", make_full_rows(1))
    with pytest.raises(ValueError, match="2147"):
        build_full_reference(extra_root)


def test_full_and_smoke_prediction_tables_mutually_rejected(
    tmp_path, cached_full_reference
):
    full_ids, full_y = cached_full_reference
    small_rows = [
        [ecg_id, *full_y[ecg_id - 1].tolist(), 0.9, 0.1, 0.1, 0.1, 0.1]
        for ecg_id in range(1, 9)
    ]
    small_path = write_prediction_file(tmp_path / "val8.csv", small_rows)
    with pytest.raises(ValueError, match="ID"):
        evaluate_predictions(small_path, full_ids, full_y)

    smoke_ids, smoke_y = full_ids[:8], full_y[:8]
    y, p, _ = full_expected_result()
    full_path = write_prediction_file(
        tmp_path / "val2146.csv", rows_from_scores(y, p)
    )
    with pytest.raises(ValueError, match="ID"):
        evaluate_predictions(full_path, smoke_ids, smoke_y)


def test_validate_full_config_accepts_full_model_metadata():
    config = make_config(
        1.0, architecture={"name": "ECGCNN"}, device="cpu", lr=0.001
    )
    normalized = validate_full_config(config)
    assert normalized["run"] == "full"
    assert normalized["model"] == "cnn"
    assert normalized["labels"] == list(LABELS)
    assert normalized["leads"] == LEADS
    assert normalized["seed"] == FULL_SEED
    assert normalized["epochs"] == FULL_EPOCHS
    assert normalized["batch_size"] == FULL_BATCH_SIZE
    assert normalized["best_epoch"] == 5
    assert normalized["best_macro_auroc"] == pytest.approx(1.0)
    assert normalized["train_count"] == FULL_TRAIN_COUNT
    assert normalized["val_count"] == FULL_VAL_COUNT


@pytest.mark.parametrize(
    "key, value",
    [
        ("run", "smoke"),
        ("model", "cnn_weighted"),
        ("labels", list(reversed(LABELS))),
        ("labels", list(LABELS[:-1])),
        ("leads", ["I", "II"]),
        ("leads", ["I"] * 12),
        ("seed", 7),
        ("epochs", 11),
        ("batch_size", 8),
        ("train_count", 17083),
        ("val_count", 8),
        ("best_epoch", 0),
        ("best_epoch", 13),
        ("best_macro_auroc", 1.2),
        ("best_macro_auroc", float("nan")),
        ("best_macro_auroc", "0.9"),
    ],
)
def test_validate_full_config_rejects_bad_values(key, value):
    config = make_config(1.0)
    config[key] = value
    with pytest.raises(ValueError):
        validate_full_config(config)


@pytest.mark.parametrize("key", REQUIRED_FULL_CONFIG_KEYS)
def test_validate_full_config_rejects_missing_keys(key):
    config = make_config(1.0)
    del config[key]
    with pytest.raises(ValueError, match=key):
        validate_full_config(config)


def test_load_full_config_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_full_config(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        load_full_config(write_text(tmp_path / "bad.json", "{"))
    with pytest.raises(ValueError):
        load_full_config(write_text(tmp_path / "list.json", "[]"))
    path = write_config_file(tmp_path / "config.json", make_config(1.0))
    loaded = load_full_config(path)
    assert loaded["run"] == "full"
    assert loaded["best_epoch"] == 5


def test_history_validation_and_best_epoch_tie(tmp_path):
    path = write_history_file(tmp_path / "history.csv", make_history_rows(1.0))
    history = load_history(path)
    assert len(history) == FULL_EPOCHS
    assert [row["epoch"] for row in history] == list(range(1, 13))
    assert history[4]["val_macro_auroc"] == pytest.approx(1.0)

    config = make_config(1.0)
    assert check_history_budget(config, history) == (5, pytest.approx(1.0))

    tied_rows = make_history_rows(1.0)
    tied_rows[6][3] = repr(1.0)
    tied_path = write_history_file(tmp_path / "tied.csv", tied_rows)
    tied = load_history(tied_path)
    assert check_history_budget(config, tied) == (5, pytest.approx(1.0))
    wrong_late = make_config(1.0, best_epoch=7)
    with pytest.raises(ValueError, match="最佳轮次"):
        check_history_budget(wrong_late, tied)

    short_path = write_history_file(tmp_path / "short.csv", make_history_rows(1.0)[:-1])
    short = load_history(short_path)
    with pytest.raises(ValueError, match="应有 12 轮"):
        check_history_budget(config, short)


def test_load_history_rejects_bad_rows(tmp_path):
    base = make_history_rows(1.0)
    cases = []
    rows = copy.deepcopy(base)
    rows[1][0] = "3"
    cases.append(("gap", rows))
    rows = copy.deepcopy(base)
    rows[1][0] = "1"
    cases.append(("duplicate_epoch", rows))
    rows = copy.deepcopy(base)
    rows[1][0] = "2.0"
    cases.append(("non_integer_epoch", rows))
    rows = copy.deepcopy(base)
    rows[1][1] = "nan"
    cases.append(("nan_loss", rows))
    rows = copy.deepcopy(base)
    rows[1][2] = "inf"
    cases.append(("inf_loss", rows))
    rows = copy.deepcopy(base)
    rows[1][3] = "1.2"
    cases.append(("auroc_out_of_range", rows))
    rows = copy.deepcopy(base)
    rows[1][3] = "abc"
    cases.append(("auroc_text", rows))
    rows = copy.deepcopy(base)
    rows[1] = rows[1][:3]
    cases.append(("short_row", rows))
    rows = copy.deepcopy(base)
    rows[1][1] = ""
    cases.append(("empty_cell", rows))

    for name, rows in cases:
        path = write_history_file(tmp_path / f"{name}.csv", rows)
        with pytest.raises(ValueError):
            load_history(path)

    with pytest.raises(ValueError):
        load_history(write_text(tmp_path / "empty.csv", ""))
    with pytest.raises(ValueError):
        load_history(
            write_text(
                tmp_path / "header_only.csv", ",".join(HISTORY_COLUMNS) + "\n"
            )
        )
    with pytest.raises(ValueError):
        load_history(
            write_text(
                tmp_path / "bad_header.csv",
                "epoch,train_loss,val_loss\n1,1,1\n",
            )
        )


def test_check_best_auroc_consistency_threshold():
    assert check_best_auroc_consistency(1.0, 1.0, 1.0) == 0.0
    assert check_best_auroc_consistency(
        1.0, 1.0, 1.0 - 5e-7
    ) == pytest.approx(5e-7)
    with pytest.raises(ValueError, match="超过"):
        check_best_auroc_consistency(
            1.0, 1.0, 1.0 - 2 * MAX_BEST_AUROC_DIFF
        )
    with pytest.raises(ValueError):
        check_best_auroc_consistency(1.0, 1.0, None)


def test_render_validation_summary_contains_required_sections():
    _, _, result = full_expected_result()
    meta = {"sample_count": FULL_VAL_COUNT, "best_epoch": 5, "max_abs_diff": 0.0}
    text = render_validation_summary(result, meta)
    assert "# 验证集 · 普通 CNN · 固定 0.50" in text
    assert "2,146" in text
    assert "10,730" in text
    assert "第 5 轮" in text
    for key in (*LABELS, "macro", "micro"):
        assert f"| {key} |" in text
    assert "召回率最低：HYP" in text
    assert "漏报数" in text and "漏报比例" in text
    assert "临床有效性" in text
    assert "ecg_id" not in text and "p_HYP" not in text


def test_full_cli_success_writes_metrics_and_summary(
    tmp_path, full_data_root, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    run = setup_full_run(tmp_path, reverse=True)
    input_hashes = {
        "predictions": sha256_file(run["predictions"]),
        "config": sha256_file(run["config"]),
        "history": sha256_file(run["history"]),
    }
    args = [
        "--split",
        "val",
        "--model",
        "cnn",
        "--data-root",
        str(full_data_root),
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(args) == 0
    metrics_path = run["dir"] / "metrics.json"
    summary_path = run["dir"] / "validation_summary.md"
    assert metrics_path.is_file() and summary_path.is_file()
    for name in input_hashes:
        assert sha256_file(run[name]) == input_hashes[name]

    metrics_text = metrics_path.read_text(encoding="utf-8")
    payload = json.loads(metrics_text)
    assert list(payload) == ["val"]
    assert list(payload["val"]) == ["cnn"]
    assert list(payload["val"]["cnn"]) == ["fixed"]
    scores = payload["val"]["cnn"]["fixed"]
    assert list(scores) == list(LABELS) + ["macro", "micro"]
    for label in LABELS:
        entry = scores[label]
        assert entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == FULL_VAL_COUNT
    micro = scores["micro"]
    assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == 10730
    expected = run["expected"]
    assert micro["tp"] == expected["micro"]["tp"]
    assert micro["fp"] == expected["micro"]["fp"]
    assert micro["fn"] == expected["micro"]["fn"]
    assert scores["macro"]["auroc"] == pytest.approx(
        expected["macro"]["auroc"]
    )
    assert scores["macro"]["valid_ranking_labels"] == 5
    assert "ecg_id" not in metrics_text
    assert "p_HYP" not in metrics_text

    summary = summary_path.read_text(encoding="utf-8")
    assert "# 验证集 · 普通 CNN · 固定 0.50" in summary
    assert "2,146" in summary and "10,730" in summary
    assert "召回率最低：HYP" in summary
    assert "ecg_id" not in summary
    captured = capsys.readouterr()
    assert "评估通过" in captured.out
    assert "最佳轮次：第 5 轮" in captured.out
    assert "SHA256" in captured.out
    assert not list(run["dir"].glob("*.tmp"))


def test_full_cli_shuffled_predictions_give_same_metrics(
    tmp_path, cached_full_reference, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.evaluation.build_full_reference",
        lambda data_root: cached_full_reference,
    )
    run = setup_full_run(tmp_path, reverse=False)
    args = [
        "--split",
        "val",
        "--model",
        "cnn",
        "--data-root",
        "data",
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(args) == 0
    metrics_path = run["dir"] / "metrics.json"
    summary_path = run["dir"] / "validation_summary.md"
    first_metrics = metrics_path.read_text(encoding="utf-8")
    first_summary = summary_path.read_text(encoding="utf-8")
    capsys.readouterr()

    rows = copy.deepcopy(run["rows"])
    rows.reverse()
    write_prediction_file(run["predictions"], rows)
    assert evaluate_module.main(args) == 0
    assert metrics_path.read_text(encoding="utf-8") == first_metrics
    assert summary_path.read_text(encoding="utf-8") == first_summary


@pytest.mark.parametrize(
    "mutation",
    [
        "replace_id",
        "change_label",
        "delete_row",
        "duplicate_row",
        "smoke_8_rows",
        "non_binary_truth",
        "nan_score",
        "inf_score",
        "wrong_best_epoch",
        "auroc_mismatch",
        "history_auroc_mismatch",
    ],
)
def test_full_cli_tamper_rejected_without_overwriting(
    tmp_path, cached_full_reference, monkeypatch, capsys, mutation
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.evaluation.build_full_reference",
        lambda data_root: cached_full_reference,
    )
    run = setup_full_run(tmp_path, reverse=True)
    metrics_path = run["dir"] / "metrics.json"
    summary_path = run["dir"] / "validation_summary.md"
    metrics_path.write_text("previous metrics\n", encoding="utf-8")
    summary_path.write_text("previous summary\n", encoding="utf-8")

    rows = copy.deepcopy(run["rows"])
    if mutation == "replace_id":
        rows[0][0] = 999999
        write_prediction_file(run["predictions"], rows)
    elif mutation == "change_label":
        rows[0][1] = 1 - int(rows[0][1])
        write_prediction_file(run["predictions"], rows)
    elif mutation == "delete_row":
        write_prediction_file(run["predictions"], rows[:-1])
    elif mutation == "duplicate_row":
        write_prediction_file(run["predictions"], rows + [copy.deepcopy(rows[0])])
    elif mutation == "smoke_8_rows":
        write_prediction_file(run["predictions"], rows[:8])
    elif mutation == "non_binary_truth":
        rows[0][1] = 0.8
        write_prediction_file(run["predictions"], rows)
    elif mutation == "nan_score":
        rows[0][6] = "nan"
        write_prediction_file(run["predictions"], rows)
    elif mutation == "inf_score":
        rows[0][6] = "inf"
        write_prediction_file(run["predictions"], rows)
    elif mutation == "wrong_best_epoch":
        config = json.loads(run["config"].read_text(encoding="utf-8"))
        config["best_epoch"] = 6
        write_config_file(run["config"], config)
    elif mutation == "auroc_mismatch":
        config = json.loads(run["config"].read_text(encoding="utf-8"))
        config["best_macro_auroc"] = 1.0 - 1e-5
        write_config_file(run["config"], config)
    elif mutation == "history_auroc_mismatch":
        with run["history"].open("r", encoding="utf-8", newline="") as handle:
            history_rows = list(csv.reader(handle))
        history_rows[5][3] = repr(1.0 - 1e-5)
        with run["history"].open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(history_rows)
    else:
        raise AssertionError(f"unknown mutation: {mutation}")

    input_hashes = {
        "predictions": sha256_file(run["predictions"]),
        "config": sha256_file(run["config"]),
        "history": sha256_file(run["history"]),
    }
    args = [
        "--split",
        "val",
        "--model",
        "cnn",
        "--data-root",
        "data",
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(args) == 1
    assert metrics_path.read_text(encoding="utf-8") == "previous metrics\n"
    assert summary_path.read_text(encoding="utf-8") == "previous summary\n"
    for name in input_hashes:
        assert sha256_file(run[name]) == input_hashes[name]
    assert not list(run["dir"].glob("*.tmp"))
    captured = capsys.readouterr()
    assert "评估失败" in captured.err
    assert "未更新" in captured.err


@pytest.mark.parametrize("missing", ["config.json", "history.csv", "val.csv"])
def test_full_cli_missing_inputs_return_nonzero(
    tmp_path, monkeypatch, capsys, missing
):
    monkeypatch.chdir(tmp_path)
    run = setup_full_run(tmp_path)
    (run["dir"] / missing).unlink()
    metrics_path = run["dir"] / "metrics.json"
    summary_path = run["dir"] / "validation_summary.md"
    metrics_path.write_text("previous metrics\n", encoding="utf-8")
    summary_path.write_text("previous summary\n", encoding="utf-8")
    args = [
        "--split",
        "val",
        "--model",
        "cnn",
        "--data-root",
        "data",
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(args) == 1
    assert metrics_path.read_text(encoding="utf-8") == "previous metrics\n"
    assert summary_path.read_text(encoding="utf-8") == "previous summary\n"
    assert "评估失败" in capsys.readouterr().err


def test_full_cli_missing_official_tables_returns_nonzero(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    run = setup_full_run(tmp_path)
    metrics_path = run["dir"] / "metrics.json"
    summary_path = run["dir"] / "validation_summary.md"
    args = [
        "--split",
        "val",
        "--model",
        "cnn",
        "--data-root",
        "missing-data",
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(args) == 1
    assert not metrics_path.exists() and not summary_path.exists()
    assert "评估失败" in capsys.readouterr().err


def test_full_cli_rejects_test_split_and_wrong_model(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    run = setup_full_run(tmp_path)
    base = [
        "--data-root",
        "data",
        "--predictions",
        str(run["predictions"]),
    ]
    assert evaluate_module.main(["--split", "test", "--model", "cnn", *base]) == 1
    assert (
        evaluate_module.main(["--split", "val", "--model", "cnn_weighted", *base])
        == 1
    )
    assert not (run["dir"] / "metrics.json").exists()
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize("existing", [True, False])
def test_summary_locked_restores_previous_outputs(tmp_path, monkeypatch, existing):
    metrics = tmp_path / "metrics.json"
    summary = tmp_path / "validation_summary.md"
    if existing:
        metrics.write_bytes(b"old metrics")
        summary.write_bytes(b"old summary")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replace = evaluate_module.os.replace

    def lock_summary(src, dst):
        if dst == summary:
            raise PermissionError("summary locked")
        replace(src, dst)

    monkeypatch.setattr(evaluate_module.os, "replace", lock_summary)
    with pytest.raises(PermissionError, match="summary locked"):
        evaluate_module._write_atomic_files([(metrics, "new"), (summary, "new")])
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_failed_rollback_warns_and_keeps_backup(
    tmp_path, cached_full_reference, monkeypatch, capsys
):
    monkeypatch.setattr(
        "src.evaluation.build_full_reference", lambda data_root: cached_full_reference
    )
    run = setup_full_run(tmp_path, reverse=True)
    metrics = run["dir"] / "metrics.json"
    summary = run["dir"] / "validation_summary.md"
    metrics.write_bytes(b"old metrics")
    replace = evaluate_module.os.replace

    def lock_after_first_write(src, dst):
        if dst == summary or (dst == metrics and metrics.read_bytes() != b"old metrics"):
            raise PermissionError("locked")
        replace(src, dst)

    monkeypatch.setattr(evaluate_module.os, "replace", lock_after_first_write)
    assert evaluate_module.main([
        "--split", "val", "--model", "cnn", "--predictions", str(run["predictions"])
    ]) == 1
    err = capsys.readouterr().err
    assert "回滚失败" in err and "未更新" not in err
    assert any(p.read_bytes() == b"old metrics" and p.name in err
               for p in run["dir"].iterdir() if p.is_file())
