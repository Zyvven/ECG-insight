"""Day02 C：预测表读取、独立参考构造与评分命令测试。"""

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
    PREDICTION_COLUMNS,
    build_reference,
    evaluate_predictions,
    read_predictions,
    sha256_file,
)
from src.metrics import LABELS

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "docs" / "03_DSH执行任务书" / "Day01" / "demo.json"
HEADER = ",".join(PREDICTION_COLUMNS)
BASE_ROW = [1, 0, 1, 1, 0, 0, 0.08, 0.91, 0.42, 0.16, 0.07]
METRICS_RELATIVE = Path("artifacts") / "day02" / "cnn" / "metrics.json"


def load_demo():
    return json.loads(DEMO_PATH.read_text(encoding="utf-8"))


def demo_reference(demo=None, ids=None):
    demo = load_demo() if demo is None else demo
    if ids is None:
        ids = list(range(1, len(demo["records"]) + 1))
    y = np.array([record["y"] for record in demo["records"]], dtype=int)
    return ids, y


def demo_rows(demo=None, ids=None, reverse=False):
    demo = load_demo() if demo is None else demo
    if ids is None:
        ids = list(range(1, len(demo["records"]) + 1))
    rows = [
        [ecg_id, *record["y"], *record["p"]]
        for ecg_id, record in zip(ids, demo["records"])
    ]
    if reverse:
        rows.reverse()
    return rows


def write_csv(path: Path, rows, header=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS if header is None else header)
        for row in rows:
            writer.writerow(row)
    return path


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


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


DAY02_CODES = {
    101: "{'NORM': 100.0}",
    102: "{'IMI': 100.0}",
    103: "{'ST1': 100.0}",
    104: "{'CD1': 100.0}",
    105: "{'LVH': 100.0}",
    106: "{'NORM': 100.0, 'IMI': 100.0}",
    107: "{'ST1': 100.0, 'CD1': 100.0}",
    108: "{'NORM': 100.0, 'LVH': 100.0}",
}


def make_day02_rows():
    rows = [
        {
            "ecg_id": 100,
            "patient_id": 2100,
            "strat_fold": 9,
            "scp_codes": "{'SR': 100.0}",
        }
    ]
    for ecg_id in [110, 101, 105, 103, 108, 102, 107, 104, 106, 109]:
        rows.append(
            {
                "ecg_id": ecg_id,
                "patient_id": 2000 + ecg_id,
                "strat_fold": 9,
                "scp_codes": DAY02_CODES.get(ecg_id, "{'NORM': 100.0}"),
            }
        )
    rows.extend(
        [
            {
                "ecg_id": 50,
                "patient_id": 150,
                "strat_fold": 1,
                "scp_codes": "{'NORM': 100.0}",
            },
            {
                "ecg_id": 60,
                "patient_id": 160,
                "strat_fold": 10,
                "scp_codes": "{'NORM': 100.0}",
            },
        ]
    )
    return rows


def setup_cli_run(tmp_path: Path):
    data_root = write_official_tables(tmp_path / "data", make_day02_rows())
    ids, reference_y = build_reference(data_root)
    rows = []
    for ecg_id, row_y in zip(ids, reference_y.tolist()):
        rows.append(
            [ecg_id, *row_y, *[0.6 if value else 0.4 for value in row_y]]
        )
    predictions = write_csv(tmp_path / "artifacts" / "day02" / "cnn" / "val.csv", rows)
    return data_root, predictions


def cli_args(predictions_path, *, data_root="data", split="val", model="cnn", smoke=True):
    args = []
    if smoke:
        args.append("--smoke")
    args.extend(
        [
            "--split",
            split,
            "--model",
            model,
            "--data-root",
            str(data_root),
            "--predictions",
            str(predictions_path),
        ]
    )
    return args


def test_read_predictions_reads_demo_rows_and_sha(tmp_path):
    demo = load_demo()
    rows = demo_rows(demo, reverse=True)
    path = write_csv(tmp_path / "val.csv", rows)
    ids, y, p = read_predictions(path)
    assert ids == [4, 3, 2, 1]
    assert y.shape == (4, 5) and p.shape == (4, 5)
    assert y[0].tolist() == demo["records"][3]["y"]
    assert p[0].tolist() == demo["records"][3]["p"]
    assert y.dtype.kind in "iu" and p.dtype == float
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_read_predictions_keeps_raw_04999(tmp_path):
    path = write_text(
        tmp_path / "val.csv",
        HEADER + "\n" + "1,0,0,0,0,0,0.4999,0,0,0,0\n",
    )
    ids, y, p = read_predictions(path)
    assert ids == [1]
    assert y.tolist() == [[0, 0, 0, 0, 0]]
    assert p[0, 0] == 0.4999


def test_demo_fixed_scores_match_hand_table(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    path = write_csv(tmp_path / "val.csv", demo_rows(demo))
    result = evaluate_predictions(path, ids, reference_y)
    micro = result["micro"]
    assert (micro["tp"], micro["fp"], micro["tn"], micro["fn"]) == (5, 0, 14, 1)
    assert micro["f1"] == pytest.approx(10 / 11)
    assert result["macro"]["f1"] == pytest.approx(14 / 15)
    assert result["STTC"]["f1"] == pytest.approx(2 / 3)
    assert result["STTC"]["auroc"] == pytest.approx(0.875)
    assert result["STTC"]["auprc"] == pytest.approx(11 / 12)
    assert result["macro"]["valid_ranking_labels"] == 5
    for label in LABELS:
        entry = result[label]
        assert entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == 4
    assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == 20
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_demo_example_threshold_sttc_f1(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    path = write_csv(tmp_path / "val.csv", demo_rows(demo))
    result = evaluate_predictions(
        path, ids, reference_y, thresholds=demo["thresholds"]["example"]
    )
    assert result["STTC"]["f1"] == pytest.approx(0.800)


def test_shuffled_prediction_rows_produce_same_scores(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    normal = write_csv(tmp_path / "normal.csv", demo_rows(demo))
    shuffled = write_csv(
        tmp_path / "shuffled.csv", demo_rows(demo, reverse=True)
    )
    assert evaluate_predictions(normal, ids, reference_y) == evaluate_predictions(
        shuffled, ids, reference_y
    )


def test_changed_truth_bit_rejected(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    rows = demo_rows(demo)
    rows[0][3] = 0  # demo-01 的 STTC 真值 1 -> 0
    path = write_csv(tmp_path / "truth.csv", rows)
    with pytest.raises(ValueError, match="真值"):
        evaluate_predictions(path, ids, reference_y)


def test_replaced_id_rejected_with_same_row_count(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    rows = demo_rows(demo)
    rows[-1][0] = 5  # demo-04 的编号换成 5，行数仍是 4
    path = write_csv(tmp_path / "id.csv", rows)
    with pytest.raises(ValueError, match="ID"):
        evaluate_predictions(path, ids, reference_y)


def test_missing_prediction_row_rejected(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    path = write_csv(tmp_path / "missing.csv", demo_rows(demo)[:-1])
    with pytest.raises(ValueError, match="ID"):
        evaluate_predictions(path, ids, reference_y)


def test_duplicate_prediction_row_rejected(tmp_path):
    demo = load_demo()
    ids, reference_y = demo_reference(demo)
    rows = demo_rows(demo)
    rows.append(copy.deepcopy(rows[0]))
    path = write_csv(tmp_path / "duplicate.csv", rows)
    with pytest.raises(ValueError, match="重复编号"):
        evaluate_predictions(path, ids, reference_y)


@pytest.mark.parametrize(
    "header",
    [
        list(PREDICTION_COLUMNS[:-1]),
        list(PREDICTION_COLUMNS) + ["extra"],
        list(PREDICTION_COLUMNS[:-1]) + ["ecg_id"],
        list(PREDICTION_COLUMNS[:-2])
        + [PREDICTION_COLUMNS[-1], PREDICTION_COLUMNS[-2]],
    ],
)
def test_rejects_bad_headers(tmp_path, header):
    row = ",".join(str(value) for value in BASE_ROW)
    path = write_text(tmp_path / "bad.csv", ",".join(header) + "\n" + row + "\n")
    with pytest.raises(ValueError):
        read_predictions(path)


def test_rejects_empty_file_and_header_only_file(tmp_path):
    with pytest.raises(ValueError):
        read_predictions(write_text(tmp_path / "empty.csv", ""))
    with pytest.raises(ValueError):
        read_predictions(write_text(tmp_path / "header.csv", HEADER + "\n"))


ROW_TEXTS = [
    ",".join(str(value) for value in BASE_ROW[:-1]),
    ",".join(str(value) for value in BASE_ROW + [0]),
    ",".join(
        "" if index == 6 else str(value)
        for index, value in enumerate(BASE_ROW)
    ),
    ",".join(
        "   " if index == 6 else str(value)
        for index, value in enumerate(BASE_ROW)
    ),
]


@pytest.mark.parametrize("row_text", ROW_TEXTS)
def test_rejects_bad_row_shape_or_empty_cell(tmp_path, row_text):
    path = write_text(tmp_path / "bad.csv", HEADER + "\n" + row_text + "\n")
    with pytest.raises(ValueError):
        read_predictions(path)


@pytest.mark.parametrize("raw_id", ["1.0", "abc", "1.5", " 1", "1 "])
def test_rejects_non_integer_ids(tmp_path, raw_id):
    row = [raw_id, *BASE_ROW[1:]]
    text = ",".join(str(value) for value in row)
    path = write_text(tmp_path / "bad.csv", HEADER + "\n" + text + "\n")
    with pytest.raises(ValueError, match="ecg_id"):
        read_predictions(path)


def test_rejects_duplicate_id_rows(tmp_path):
    row = ",".join(str(value) for value in BASE_ROW)
    path = write_text(
        tmp_path / "bad.csv", HEADER + "\n" + row + "\n" + row + "\n"
    )
    with pytest.raises(ValueError, match="重复编号"):
        read_predictions(path)


@pytest.mark.parametrize("bad_y", ["0.8", "2", "-1", "nan", "inf", "abc"])
def test_rejects_non_binary_truth(tmp_path, bad_y):
    row = list(BASE_ROW)
    row[1] = bad_y
    text = ",".join(str(value) for value in row)
    path = write_text(tmp_path / "bad.csv", HEADER + "\n" + text + "\n")
    with pytest.raises(ValueError, match="y_NORM"):
        read_predictions(path)


@pytest.mark.parametrize("bad_p", ["nan", "inf", "-inf", "-0.01", "1.01", "abc"])
def test_rejects_bad_scores(tmp_path, bad_p):
    row = list(BASE_ROW)
    row[6] = bad_p
    text = ",".join(str(value) for value in row)
    path = write_text(tmp_path / "bad.csv", HEADER + "\n" + text + "\n")
    with pytest.raises(ValueError, match="p_NORM"):
        read_predictions(path)


def test_missing_predictions_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_predictions(tmp_path / "missing.csv")


def test_build_reference_selects_fold9_first8_sorted_valid_ids(tmp_path):
    data_root = write_official_tables(tmp_path / "data", make_day02_rows())
    ids, y = build_reference(data_root)
    assert ids == list(range(101, 109))
    assert y.shape == (8, 5)
    assert y.tolist() == [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [1, 0, 0, 0, 1],
    ]


def test_build_reference_rejects_insufficient_val_records(tmp_path):
    rows = [
        {
            "ecg_id": ecg_id,
            "patient_id": ecg_id,
            "strat_fold": 9,
            "scp_codes": "{'NORM': 100.0}",
        }
        for ecg_id in range(1, 8)
    ]
    data_root = write_official_tables(tmp_path / "data", rows)
    with pytest.raises(ValueError, match="不足 8 条"):
        build_reference(data_root)


def test_build_reference_missing_tables(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_reference(tmp_path / "missing")


def test_single_class_labels_export_null_and_valid_count(tmp_path):
    rows = [
        {
            "ecg_id": ecg_id,
            "patient_id": ecg_id,
            "strat_fold": 9,
            "scp_codes": "{'NORM': 100.0}",
        }
        for ecg_id in range(1, 9)
    ]
    data_root = write_official_tables(tmp_path / "data", rows)
    ids, reference_y = build_reference(data_root)
    prediction_rows = [
        [ecg_id, *row, 0.9, 0.1, 0.1, 0.1, 0.1]
        for ecg_id, row in zip(ids, reference_y.tolist())
    ]
    path = write_csv(tmp_path / "val.csv", prediction_rows)
    result = evaluate_predictions(path, ids, reference_y)
    for label in LABELS:
        assert result[label]["auroc"] is None
        assert result[label]["auprc"] is None
    assert result["macro"]["valid_ranking_labels"] == 0
    assert result["macro"]["auroc"] is None
    assert result["macro"]["auprc"] is None
    # 展平后同时有正例与负例，micro 排序指标仍可计算。
    assert result["micro"]["auroc"] == pytest.approx(1.0)
    assert result["micro"]["auprc"] == pytest.approx(1.0)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert "null" in payload


def test_cli_success_writes_nested_metrics_and_keeps_input(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    _, predictions = setup_cli_run(tmp_path)
    before_bytes = predictions.read_bytes()
    digest = hashlib.sha256(before_bytes).hexdigest()
    out = tmp_path / METRICS_RELATIVE

    assert evaluate_module.main(cli_args(predictions)) == 0
    assert predictions.read_bytes() == before_bytes
    captured = capsys.readouterr()
    assert "评估通过" in captured.out
    assert digest in captured.out

    text = out.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert list(payload) == ["val"]
    assert list(payload["val"]) == ["cnn"]
    assert list(payload["val"]["cnn"]) == ["fixed"]
    scores = payload["val"]["cnn"]["fixed"]
    assert list(scores) == list(LABELS) + ["macro", "micro"]
    for label in LABELS:
        entry = scores[label]
        assert entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == 8
        assert set(entry) >= {
            "tp",
            "fp",
            "tn",
            "fn",
            "precision",
            "recall",
            "f1",
            "auroc",
            "auprc",
        }
    micro = scores["micro"]
    assert (micro["tp"], micro["fp"], micro["tn"], micro["fn"]) == (11, 0, 29, 0)
    assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == 40
    assert scores["macro"]["valid_ranking_labels"] == 5
    assert "ecg_id" not in text
    assert "p_NORM" not in text
    assert not list(out.parent.glob("*.tmp"))


def test_cli_failure_keeps_existing_metrics_and_input(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    _, predictions = setup_cli_run(tmp_path)
    assert evaluate_module.main(cli_args(predictions)) == 0
    out = tmp_path / METRICS_RELATIVE
    previous = out.read_text(encoding="utf-8")
    capsys.readouterr()

    with predictions.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    rows[1][3] = "0" if rows[1][3] == "1" else "1"  # 改一位 y_STTC
    with predictions.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    corrupted_bytes = predictions.read_bytes()

    assert evaluate_module.main(cli_args(predictions)) == 1
    assert out.read_text(encoding="utf-8") == previous
    assert predictions.read_bytes() == corrupted_bytes
    captured = capsys.readouterr()
    assert "评估失败" in captured.err
    assert "未更新" in captured.err
    assert not list(out.parent.glob("*.tmp"))


def test_cli_missing_predictions_returns_nonzero_without_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    write_official_tables(tmp_path / "data", make_day02_rows())
    out = tmp_path / METRICS_RELATIVE
    missing = tmp_path / "artifacts" / "day02" / "cnn" / "val.csv"
    assert evaluate_module.main(cli_args(missing)) == 1
    assert not out.exists()
    assert "评估失败" in capsys.readouterr().err


def test_cli_missing_official_tables_returns_nonzero_without_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    _, predictions = setup_cli_run(tmp_path)
    out = tmp_path / METRICS_RELATIVE
    assert (
        evaluate_module.main(cli_args(predictions, data_root="missing-data"))
        == 1
    )
    assert not out.exists()
    assert "评估失败" in capsys.readouterr().err


@pytest.mark.parametrize(
    "split, model, smoke",
    [
        ("test", "cnn", True),
        ("val", "cnn_weighted", True),
        ("val", "cnn", False),
    ],
)
def test_cli_rejects_unsupported_scope(
    tmp_path, monkeypatch, capsys, split, model, smoke
):
    monkeypatch.chdir(tmp_path)
    _, predictions = setup_cli_run(tmp_path)
    out = tmp_path / METRICS_RELATIVE
    assert (
        evaluate_module.main(
            cli_args(predictions, split=split, model=model, smoke=smoke)
        )
        == 1
    )
    assert not out.exists()
    assert "评估失败" in capsys.readouterr().err
