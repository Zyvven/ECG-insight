"""C 角色 Day01 第一轮测试：用四条模拟题核对 score_labels。"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.metrics import LABELS, score_labels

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
    assert fixed_after == fixed_before
    assert example_after != example_before
    assert example_after["tp"] == 1
    assert example_after["fp"] == 1
    assert example_after["tn"] == 1
    assert example_after["fn"] == 1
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
    assert list(result.keys()) == list(LABELS)
    for entry in result.values():
        assert set(entry) == {"tp", "fp", "tn", "fn", "precision", "recall", "f1"}
        for key in ("tp", "fp", "tn", "fn"):
            assert isinstance(entry[key], int)
        for key in ("precision", "recall", "f1"):
            assert isinstance(entry[key], float)
        assert entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] == len(y)
