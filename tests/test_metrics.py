"""C 角色 Day01 第一轮测试：用四条模拟题核对 score_labels。"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.metrics import LABELS, align_records, score_labels

DEMO_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "03_DSH执行任务书"
    / "Day01"
    / "demo.json"
)


def load_demo():
    with DEMO_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def build_arrays(demo):
    """按记录 ID 关联 y 与 p，不依赖行号。"""
    records = demo["records"]
    y_by_id = {r["ecg_id"]: np.asarray(r["y"], dtype=int) for r in records}
    p_by_id = {r["ecg_id"]: np.asarray(r["p"], dtype=float) for r in records}
    assert y_by_id.keys() == p_by_id.keys()
    ids = sorted(y_by_id)
    y = np.stack([y_by_id[i] for i in ids])
    p = np.stack([p_by_id[i] for i in ids])
    return ids, y, p


def test_demo_contract():
    assert DEMO_PATH.exists()
    demo = load_demo()
    assert demo["synthetic"] is True
    assert demo["labels"] == list(LABELS)
    ids = [r["ecg_id"] for r in demo["records"]]
    assert len(ids) == 4
    assert len(set(ids)) == 4
    _, y, p = build_arrays(demo)
    assert y.shape == (4, 5)
    assert p.shape == (4, 5)


def test_sttc_fixed_matches_hand_calculation():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    result = score_labels(y, p, demo["thresholds"]["fixed"])
    sttc = result["STTC"]
    assert sttc["tp"] == 1
    assert sttc["fp"] == 0
    assert sttc["tn"] == 2
    assert sttc["fn"] == 1
    assert sttc["precision"] == pytest.approx(1.0)
    assert sttc["recall"] == pytest.approx(1 / 2)
    assert sttc["f1"] == pytest.approx(2 / 3)


def test_sttc_example_matches_hand_calculation():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    result = score_labels(y, p, demo["thresholds"]["example"])
    sttc = result["STTC"]
    assert sttc["tp"] == 2
    assert sttc["fp"] == 1
    assert sttc["tn"] == 1
    assert sttc["fn"] == 0
    assert sttc["precision"] == pytest.approx(2 / 3)
    assert sttc["recall"] == pytest.approx(1.0)
    assert sttc["f1"] == pytest.approx(4 / 5)


def test_sttc_per_record_predictions_and_counts_agree():
    """逐条判断与整体计数分别核对：fixed 中 01 漏报、02 正确排除；example 中方向相反。"""
    demo = load_demo()
    ids, y, p = build_arrays(demo)
    sttc_col = list(LABELS).index("STTC")

    verdicts = {}
    for rule in ("fixed", "example"):
        threshold = demo["thresholds"][rule][sttc_col]
        selected = p[:, sttc_col] >= threshold
        truth = y[:, sttc_col] == 1
        per_id = {}
        for ecg_id, hit, is_pos in zip(ids, selected, truth):
            if hit and is_pos:
                per_id[ecg_id] = "tp"
            elif hit and not is_pos:
                per_id[ecg_id] = "fp"
            elif not hit and is_pos:
                per_id[ecg_id] = "fn"
            else:
                per_id[ecg_id] = "tn"
        verdicts[rule] = per_id
        result = score_labels(y, p, demo["thresholds"][rule])["STTC"]
        for key in ("tp", "fp", "tn", "fn"):
            assert result[key] == sum(1 for v in per_id.values() if v == key)

    assert verdicts["fixed"] == {
        "demo-01": "fn",
        "demo-02": "tn",
        "demo-03": "tp",
        "demo-04": "tn",
    }
    assert verdicts["example"] == {
        "demo-01": "tp",
        "demo-02": "fp",
        "demo-03": "tp",
        "demo-04": "tn",
    }


def test_threshold_equality_uses_raw_value_not_rounded():
    demo = load_demo()
    threshold = np.array(demo["thresholds"]["fixed"])
    y = np.array([[1, 0, 0, 0, 0]])

    equal = np.array([[0.50, 0.0, 0.0, 0.0, 0.0]])
    hit = score_labels(y, equal, threshold)["NORM"]
    assert (hit["tp"], hit["fn"]) == (1, 0)

    nearly = np.array([[0.4999, 0.0, 0.0, 0.0, 0.0]])
    assert round(float(nearly[0, 0]), 2) == 0.50
    miss = score_labels(y, nearly, threshold)["NORM"]
    assert (miss["tp"], miss["fn"]) == (0, 1)


def test_changing_one_score_in_copy_changes_output():
    demo = load_demo()
    original = copy.deepcopy(demo)
    ids, y, p = build_arrays(demo)
    sttc_col = list(LABELS).index("STTC")

    fixed_before = score_labels(y, p, demo["thresholds"]["fixed"])["STTC"]
    example_before = score_labels(y, p, demo["thresholds"]["example"])["STTC"]

    changed = copy.deepcopy(demo)
    row = next(r for r in changed["records"] if r["ecg_id"] == "demo-01")
    row["p"][sttc_col] = 0.34
    _, y2, p2 = build_arrays(changed)
    fixed_after = score_labels(y2, p2, changed["thresholds"]["fixed"])["STTC"]
    example_after = score_labels(y2, p2, changed["thresholds"]["example"])["STTC"]

    # demo-01 在 fixed 下本来就是漏报，改低分数后结果不变；
    # 在 example 下原本命中，改成 0.34 后变成漏报，输出必须随输入变化。
    for key in ("tp", "fp", "tn", "fn", "precision", "recall", "f1"):
        assert fixed_after[key] == fixed_before[key]
    assert example_after != example_before
    assert example_after["tp"] == 1
    assert example_after["fp"] == 1
    assert example_after["tn"] == 1
    assert example_after["fn"] == 1
    assert example_after["f1"] == pytest.approx(0.500)
    assert demo == original


@pytest.mark.parametrize(
    "y, p, thresholds",
    [
        (np.zeros((4, 4)), np.zeros((4, 4)), np.full(4, 0.5)),
        (np.zeros((4, 5)), np.zeros((4, 4)), np.full(5, 0.5)),
        (np.zeros((4, 5)), np.zeros((3, 5)), np.full(5, 0.5)),
        (np.zeros((4, 5)), np.zeros((4, 5)), np.full(4, 0.5)),
        (np.array([[2, 0, 0, 0, 0]]), np.zeros((1, 5)), np.full(5, 0.5)),
        (np.array([[0.5, 0, 0, 0, 0]]), np.zeros((1, 5)), np.full(5, 0.5)),
        (np.zeros((1, 5)), np.array([[-0.1, 0, 0, 0, 0]]), np.full(5, 0.5)),
        (np.zeros((1, 5)), np.array([[1.01, 0, 0, 0, 0]]), np.full(5, 0.5)),
        (np.zeros((1, 5)), np.array([[np.nan, 0, 0, 0, 0]]), np.full(5, 0.5)),
        (np.zeros((1, 5)), np.zeros((1, 5)), np.array([np.nan, 0.5, 0.5, 0.5, 0.5])),
        (np.zeros((1, 5)), np.zeros((1, 5)), np.array([1.2, 0.5, 0.5, 0.5, 0.5])),
    ],
)
def test_rejects_invalid_inputs(y, p, thresholds):
    with pytest.raises(ValueError):
        score_labels(y, p, thresholds)


def test_matches_sklearn_independently():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    sttc_col = list(LABELS).index("STTC")
    for rule in ("fixed", "example"):
        th = np.asarray(demo["thresholds"][rule], dtype=float)
        pred = (p >= th[None, :]).astype(int)  # 独立计算，不调用待测函数
        result = score_labels(y, p, th)
        for i, label in enumerate(LABELS):
            tn, fp, fn, tp = confusion_matrix(
                y[:, i], pred[:, i], labels=[0, 1]
            ).ravel()
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[:, i], pred[:, i], average="binary", zero_division=0
            )
            entry = result[label]
            assert (entry["tp"], entry["fp"], entry["tn"], entry["fn"]) == (
                int(tp),
                int(fp),
                int(tn),
                int(fn),
            )
            assert entry["precision"] == pytest.approx(float(precision))
            assert entry["recall"] == pytest.approx(float(recall))
            assert entry["f1"] == pytest.approx(float(f1))


def test_return_structure_and_types():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    result = score_labels(y, p, demo["thresholds"]["fixed"])
    assert list(result.keys()) == list(LABELS) + ["macro", "micro"]
    for label in LABELS:
        entry = result[label]
        assert set(entry) == {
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
        for key in ("tp", "fp", "tn", "fn"):
            assert isinstance(entry[key], int)
        for key in ("precision", "recall", "f1"):
            assert isinstance(entry[key], float)
        for key in ("auroc", "auprc"):
            assert isinstance(entry[key], float)
        assert entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == len(y)

    macro = result["macro"]
    assert set(macro) == {
        "precision",
        "recall",
        "f1",
        "auroc",
        "auprc",
        "valid_ranking_labels",
    }
    assert isinstance(macro["valid_ranking_labels"], int)
    for key in ("precision", "recall", "f1", "auroc", "auprc"):
        assert isinstance(macro[key], float)

    micro = result["micro"]
    assert set(micro) == {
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
    for key in ("tp", "fp", "tn", "fn"):
        assert isinstance(micro[key], int)
    for key in ("precision", "recall", "f1", "auroc", "auprc"):
        assert isinstance(micro[key], float)
    assert micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == y.size
    json.dumps(result, allow_nan=False)


def test_macro_micro_and_sttc_hand_table():
    """四条手工模拟题的整套成绩单：micro 计数、micro/macro F1 与 STTC 排序指标。"""
    demo = load_demo()
    _, y, p = build_arrays(demo)
    expected = {
        "fixed": {
            "micro_counts": (5, 0, 14, 1),
            "micro_f1": 10 / 11,
            "macro_f1": 14 / 15,
            "sttc_f1": 2 / 3,
        },
        "example": {
            "micro_counts": (6, 1, 13, 0),
            "micro_f1": 12 / 13,
            "macro_f1": 24 / 25,
            "sttc_f1": 4 / 5,
        },
    }
    for rule, exp in expected.items():
        result = score_labels(y, p, demo["thresholds"][rule])
        micro = result["micro"]
        assert (micro["tp"], micro["fp"], micro["tn"], micro["fn"]) == exp[
            "micro_counts"
        ]
        assert micro["f1"] == pytest.approx(exp["micro_f1"])
        assert result["macro"]["f1"] == pytest.approx(exp["macro_f1"])
        assert result["STTC"]["f1"] == pytest.approx(exp["sttc_f1"])

        for label in LABELS:
            entry = result[label]
            assert (
                entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == len(y)
            )
        assert (
            micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"] == y.size
        )

        assert result["STTC"]["auroc"] == pytest.approx(0.875)
        assert result["STTC"]["auprc"] == pytest.approx(11 / 12)
        assert result["macro"]["valid_ranking_labels"] == 5
        for key in ("precision", "recall", "f1"):
            assert result["macro"][key] == pytest.approx(
                np.mean([result[label][key] for label in LABELS])
            )
        assert result["macro"]["auroc"] == pytest.approx(
            np.mean([result[label]["auroc"] for label in LABELS])
        )
        assert result["macro"]["auprc"] == pytest.approx(
            np.mean([result[label]["auprc"] for label in LABELS])
        )
        json.dumps(result, allow_nan=False)


def test_ranking_metrics_invariant_to_threshold():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    base = score_labels(y, p, demo["thresholds"]["fixed"])
    for th in ([0.35] * 5, [0.1] * 5, [0.9] * 5, demo["thresholds"]["example"]):
        result = score_labels(y, p, th)
        for label in LABELS:
            assert result[label]["auroc"] == pytest.approx(base[label]["auroc"])
            assert result[label]["auprc"] == pytest.approx(base[label]["auprc"])
        assert result["macro"]["auroc"] == pytest.approx(base["macro"]["auroc"])
        assert result["macro"]["auprc"] == pytest.approx(base["macro"]["auprc"])
        assert result["macro"]["valid_ranking_labels"] == 5
        assert result["micro"]["auroc"] == pytest.approx(base["micro"]["auroc"])
        assert result["micro"]["auprc"] == pytest.approx(base["micro"]["auprc"])


def test_all_negative_and_all_positive():
    th = np.full(5, 0.5)
    y_zero = np.zeros((3, 5), dtype=int)
    p_zero = np.full((3, 5), 0.2)
    result = score_labels(y_zero, p_zero, th)
    for label in LABELS:
        entry = result[label]
        assert (entry["tp"], entry["fp"], entry["tn"], entry["fn"]) == (0, 0, 3, 0)
        assert entry["precision"] == 0.0
        assert entry["recall"] == 0.0
        assert entry["f1"] == 0.0
        assert entry["auroc"] is None
        assert entry["auprc"] is None
    assert result["macro"]["valid_ranking_labels"] == 0
    assert result["macro"]["auroc"] is None
    assert result["macro"]["auprc"] is None
    assert result["micro"]["auroc"] is None
    assert result["micro"]["auprc"] is None
    assert result["micro"]["precision"] == 0.0
    assert result["micro"]["recall"] == 0.0
    assert result["micro"]["f1"] == 0.0
    json.dumps(result, allow_nan=False)

    p_with_fp = np.full((3, 5), 0.2)
    p_with_fp[0, 0] = 0.8
    with_fp = score_labels(y_zero, p_with_fp, th)
    assert with_fp["NORM"]["fp"] == 1
    assert with_fp["NORM"]["precision"] == 0.0
    assert with_fp["NORM"]["recall"] == 0.0
    assert with_fp["NORM"]["f1"] == 0.0

    y_one = np.ones((3, 5), dtype=int)
    p_one = np.full((3, 5), 0.9)
    positive = score_labels(y_one, p_one, th)
    for label in LABELS:
        entry = positive[label]
        assert (entry["tp"], entry["fp"], entry["tn"], entry["fn"]) == (3, 0, 0, 0)
        assert entry["precision"] == 1.0
        assert entry["recall"] == 1.0
        assert entry["f1"] == 1.0
        assert entry["auroc"] is None
        assert entry["auprc"] is None
    assert positive["macro"]["valid_ranking_labels"] == 0
    assert positive["micro"]["auroc"] is None
    assert positive["micro"]["auprc"] is None
    json.dumps(positive, allow_nan=False)


def test_single_class_labels_macro_uses_valid_labels():
    demo = load_demo()
    y = np.array(
        [
            [0, 1, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 0, 1],
            [0, 1, 0, 0, 0],
        ]
    )
    p = np.array([r["p"] for r in demo["records"]])
    result = score_labels(y, p, demo["thresholds"]["fixed"])
    for label in ("NORM", "MI"):
        assert result[label]["auroc"] is None
        assert result[label]["auprc"] is None
    assert result["macro"]["valid_ranking_labels"] == 3
    assert result["macro"]["auroc"] == pytest.approx(
        np.mean([result[label]["auroc"] for label in ("STTC", "CD", "HYP")])
    )
    assert result["macro"]["auprc"] == pytest.approx(
        np.mean([result[label]["auprc"] for label in ("STTC", "CD", "HYP")])
    )
    json.dumps(result, allow_nan=False)


def test_empty_batch_rejected():
    with pytest.raises(ValueError):
        score_labels(np.zeros((0, 5)), np.zeros((0, 5)), np.full(5, 0.5))


def test_no_predicted_positives_still_has_ranking_metrics():
    demo = load_demo()
    _, y, p = build_arrays(demo)
    result = score_labels(y, p, np.ones(5))
    for label in LABELS:
        entry = result[label]
        assert (entry["tp"], entry["fp"]) == (0, 0)
        assert entry["precision"] == 0.0
        assert entry["recall"] == 0.0
        assert entry["f1"] == 0.0
        assert entry["auroc"] is not None
        assert entry["auprc"] is not None
    micro = result["micro"]
    assert (micro["tp"], micro["fp"], micro["tn"], micro["fn"]) == (0, 0, 14, 6)
    assert micro["auroc"] is not None
    assert micro["auprc"] is not None
    assert result["STTC"]["auroc"] == pytest.approx(0.875)


def test_tied_scores():
    y = np.array(
        [
            [0, 1, 1, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ]
    )
    p = np.full((4, 5), 0.5)
    result = score_labels(y, p, np.full(5, 0.5))
    for label in LABELS:
        assert result[label]["auroc"] == pytest.approx(0.5)
    assert result["STTC"]["auprc"] == pytest.approx(0.75)
    assert result["NORM"]["auprc"] == pytest.approx(0.625)
    json.dumps(result, allow_nan=False)


def test_align_records_by_id_and_shuffle():
    demo = load_demo()
    truth_records = [
        {"ecg_id": r["ecg_id"], "y": r["y"]} for r in demo["records"]
    ]
    pred_records = [{"ecg_id": r["ecg_id"], "p": r["p"]} for r in demo["records"]]
    ids, y, p = align_records(truth_records, pred_records)
    assert ids == ["demo-01", "demo-02", "demo-03", "demo-04"]
    _, expected_y, expected_p = build_arrays(demo)
    assert np.array_equal(y, expected_y)
    assert np.array_equal(p, expected_p)

    shuffled_truth = [truth_records[i] for i in (2, 0, 3, 1)]
    shuffled_pred = [pred_records[i] for i in (1, 3, 0, 2)]
    ids2, y2, p2 = align_records(shuffled_truth, shuffled_pred)
    assert ids2 == ["demo-03", "demo-01", "demo-04", "demo-02"]
    base = score_labels(y, p, demo["thresholds"]["example"])
    shuffled = score_labels(y2, p2, demo["thresholds"]["example"])
    assert shuffled == base


@pytest.mark.parametrize(
    "truth_ids, pred_ids",
    [
        (["demo-01", "", "demo-03", "demo-04"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
        (["demo-01", None, "demo-03", "demo-04"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
        (["demo-01", "   ", "demo-03", "demo-04"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
        (["demo-01", "demo-02", "demo-02", "demo-04"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
        (["demo-01", "demo-02", "demo-03", "demo-04"], ["demo-01", "demo-02", "demo-02", "demo-04"]),
        (["demo-01", "demo-02", "demo-03", "demo-05"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
        (["demo-01", "demo-03", "demo-03", "demo-04"], ["demo-01", "demo-02", "demo-03", "demo-04"]),
    ],
)
def test_align_records_rejects_bad_ids(truth_ids, pred_ids):
    y = np.zeros((4, 5), dtype=int)
    p = np.zeros((4, 5), dtype=float)
    truth = [{"ecg_id": i, "y": y[j].tolist()} for j, i in enumerate(truth_ids)]
    pred = [{"ecg_id": i, "p": p[j].tolist()} for j, i in enumerate(pred_ids)]
    with pytest.raises(ValueError):
        align_records(truth, pred)


@pytest.mark.parametrize("value", [0.8, 1.2, -0.1, np.nan])
def test_align_records_validates_truth_before_integer_conversion(value):
    with pytest.raises(ValueError, match="0/1"):
        align_records(
            [{"ecg_id": 1, "y": [value, 0, 0, 0, 0]}],
            [{"ecg_id": 1, "p": [0.7, 0, 0, 0, 0]}],
        )


@pytest.mark.parametrize("width", [0, 4, 6])
def test_align_records_rejects_wrong_label_width(width):
    with pytest.raises(ValueError, match="形状"):
        align_records(
            [{"ecg_id": 1, "y": [0] * width}],
            [{"ecg_id": 1, "p": [0] * width}],
        )


@pytest.mark.parametrize(
    "truth_id, pred_id, side",
    [
        (np.nan, np.nan, "真值"),
        (float("nan"), 1, "真值"),
        (1, np.float32("nan"), "预测"),
        (np.inf, np.inf, "真值"),
        (1, -np.inf, "预测"),
    ],
)
def test_align_records_rejects_nonfinite_ids_before_matching(truth_id, pred_id, side):
    with pytest.raises(ValueError, match=side + ".*ID.*有限"):
        align_records(
            [{"ecg_id": truth_id, "y": [0] * 5}],
            [{"ecg_id": pred_id, "p": [0] * 5}],
        )


def test_align_records_preserves_valid_numeric_ids_and_binary_floats():
    ids, y, p = align_records(
        [{"ecg_id": np.int64(2), "y": [1.0, 0, 0, 0, 0]}],
        [{"ecg_id": 2, "p": [0.4999, 0, 0, 0, 0]}],
    )
    assert ids == [2]
    assert y.dtype.kind in "iu"
    assert y.tolist() == [[1, 0, 0, 0, 0]]
    assert p[0, 0] == 0.4999
