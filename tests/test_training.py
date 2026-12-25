"""Day02 A：最小 CNN、标准化、保存重载与导出表头的手写小例子测试。

主要用人工张量验证，不依赖真实波形；缺文件与选样规则用小表验证。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train as train_module  # noqa: E402
from src.data import (  # noqa: E402
    CLASSES,
    build_labeled_table,
    load_many_samples,
    select_ids,
)
from src.model import build_model  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def test_model_output_shape_is_batch_by_five() -> None:
    torch.manual_seed(42)
    model = build_model()
    x = torch.randn(8, 12, 1000)
    logits = model(x)
    assert logits.shape == (8, len(CLASSES))
    assert torch.isfinite(logits).all()
    scores = torch.sigmoid(logits)
    assert torch.all(scores >= 0) and torch.all(scores <= 1)


def test_model_rejects_wrong_input_shape() -> None:
    model = build_model()
    with pytest.raises(ValueError):
        model(torch.randn(8, 5, 1000))
    with pytest.raises(ValueError):
        model(torch.randn(8, 12, 100))


def test_single_batch_loss_is_finite_and_parameter_updates() -> None:
    torch.manual_seed(42)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    x = torch.randn(8, 12, 1000)
    y = (torch.rand(8, 5) > 0.5).float()

    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    losses = train_module.fit_epoch(model, optimizer, criterion, x, y, batch_size=8)

    assert len(losses) == 1
    assert np.isfinite(losses[0])
    changed = any(
        not torch.equal(param.detach(), before[name])
        for name, param in model.named_parameters()
    )
    assert changed, "反向传播后应至少有一个参数发生变化"


def test_32_samples_become_four_updates() -> None:
    torch.manual_seed(42)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    x = torch.randn(32, 12, 1000)
    y = (torch.rand(32, 5) > 0.5).float()

    losses = train_module.fit_epoch(model, optimizer, criterion, x, y, batch_size=8)

    assert len(losses) == 4
    assert all(np.isfinite(value) for value in losses)


def test_normalization_is_fitted_on_train_only() -> None:
    rng = np.random.default_rng(0)
    train_x = (rng.normal(size=(4, 12, 1000)) + 1.0).astype(np.float32)
    val_x = (rng.normal(size=(2, 12, 1000)) * 10.0).astype(np.float32)

    normalization = train_module.compute_normalization(train_x, LEADS)
    assert normalization["leads"] == LEADS
    assert len(normalization["mean"]) == 12 and len(normalization["std"]) == 12
    assert np.allclose(
        normalization["mean"], train_x.astype(np.float64).mean(axis=(0, 2))
    )

    # 修改验证波形（甚至全改）不会影响训练集算出的参数
    val_modified = val_x.copy()
    val_modified[:] = 123.0
    again = train_module.compute_normalization(train_x, LEADS)
    assert again == normalization

    # 只变换一次，且不修改原始波形
    original = val_modified.copy()
    normalized = train_module.normalize_signals(val_modified, normalization, leads=LEADS)
    assert np.array_equal(val_modified, original)
    assert normalized.shape == val_modified.shape
    assert normalized.dtype == np.float32
    mean = np.asarray(normalization["mean"])[None, :, None]
    std = np.asarray(normalization["std"])[None, :, None]
    assert np.allclose(
        normalized.astype(np.float64),
        (val_modified.astype(np.float64) - mean) / std,
        atol=1e-4,
    )


def test_std_floor_is_applied_and_recorded() -> None:
    train_x = np.zeros((2, 12, 1000), dtype=np.float32)
    normalization = train_module.compute_normalization(train_x, LEADS, std_floor=1e-6)
    assert normalization["std_floor"] == 1e-6
    assert all(value == 1e-6 for value in normalization["std"])
    assert all(value == 0.0 for value in normalization["mean"])


def test_non_finite_normalization_input_rejected() -> None:
    bad = np.zeros((2, 12, 1000), dtype=np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        train_module.compute_normalization(bad, LEADS)
    good = np.zeros((2, 12, 1000), dtype=np.float32)
    with pytest.raises(ValueError):
        train_module.compute_normalization(good, LEADS, std_floor=0.0)


def test_validate_normalization_rejects_wrong_leads_and_missing_fields() -> None:
    normalization = {
        "leads": LEADS,
        "mean": [0.0] * 12,
        "std": [1.0] * 12,
        "std_floor": 1e-6,
    }
    train_module.validate_normalization(normalization, LEADS)

    wrong_order = dict(normalization, leads=list(reversed(LEADS)))
    with pytest.raises(ValueError):
        train_module.validate_normalization(wrong_order, LEADS)

    missing = {"leads": LEADS, "mean": [0.0] * 12, "std": [1.0] * 12}
    with pytest.raises(ValueError):
        train_module.validate_normalization(missing, LEADS)

    below_floor = dict(normalization, std=[1e-9] * 12)
    with pytest.raises(ValueError):
        train_module.validate_normalization(below_floor, LEADS)


def test_save_and_reload_state_dict_gives_same_scores(tmp_path) -> None:
    torch.manual_seed(42)
    model = build_model()
    x = torch.randn(8, 12, 1000)
    before = train_module.predict_scores(model, x)

    path = tmp_path / "smoke.pt"
    torch.save(model.state_dict(), path)

    reloaded = build_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(state, strict=True)
    after = train_module.predict_scores(reloaded, x)

    assert after.shape == (8, len(CLASSES))
    assert np.array_equal(before, after)


def test_val_csv_header_and_roundtrip(tmp_path) -> None:
    ids = [1, 2]
    y = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.int64)
    scores = np.array(
        [[0.1234567, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 0.999]],
        dtype=np.float32,
    )
    path = tmp_path / "val.csv"
    train_module.write_val_csv(path, ids, y, scores)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == (
        "ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP"
    )
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 3
    assert all(len(row) == 11 for row in rows)

    got_ids, got_scores = train_module.read_val_csv(path)
    assert got_ids == ids
    assert np.array_equal(got_scores, scores.astype(np.float64))

    bad = tmp_path / "bad.csv"
    bad.write_text("ecg_id,a\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        train_module.read_val_csv(bad)


def test_max_abs_diff_by_id() -> None:
    before = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float64)
    after = np.array([[0.1, 0.2, 0.300004, 0.4, 0.5]], dtype=np.float64)
    assert train_module.max_abs_diff_by_id([10], before, [10], after) == pytest.approx(4e-6)
    with pytest.raises(ValueError):
        train_module.max_abs_diff_by_id([10], before, [11], after)


def _statements() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diagnostic": [1.0, 1.0, np.nan],
            "diagnostic_class": ["NORM", "MI", np.nan],
        },
        index=["NORM", "IMI", "SR"],
    )


def test_select_ids_folds_and_no_overlap() -> None:
    database = pd.DataFrame(
        [
            {"ecg_id": 5, "patient_id": 1, "strat_fold": 1, "scp_codes": "{'NORM': 100.0}"},
            {"ecg_id": 2, "patient_id": 2, "strat_fold": 8, "scp_codes": "{'IMI': 100.0}"},
            {"ecg_id": 3, "patient_id": 3, "strat_fold": 9, "scp_codes": "{'NORM': 100.0}"},
            {"ecg_id": 4, "patient_id": 4, "strat_fold": 9, "scp_codes": "{'SR': 100.0}"},
            {"ecg_id": 6, "patient_id": 5, "strat_fold": 10, "scp_codes": "{'NORM': 100.0}"},
        ]
    )
    table, labels = build_labeled_table(database, _statements())
    train_ids = select_ids(table, labels, fold_min=1, fold_max=8, count=2)
    val_ids = select_ids(table, labels, fold_min=9, fold_max=9, count=1)

    assert train_ids == [2, 5]
    assert val_ids == [3]
    assert set(train_ids).isdisjoint(val_ids)


def test_load_many_samples_reports_missing_files(tmp_path) -> None:
    database = pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "patient_id": 10,
                "strat_fold": 1,
                "filename_lr": "records100/00000/00001_lr",
                "scp_codes": "{'NORM': 100.0}",
            }
        ]
    )
    database.to_csv(tmp_path / "ptbxl_database.csv", index=False)
    _statements().to_csv(tmp_path / "scp_statements.csv")

    with pytest.raises(FileNotFoundError) as excinfo:
        load_many_samples([1], data_root=tmp_path)
    message = str(excinfo.value)
    assert "00001_lr.hea" in message
    assert "00001_lr.dat" in message


def test_reload_only_without_artifacts_returns_nonzero(tmp_path) -> None:
    assert train_module.run_reload_only(tmp_path, tmp_path / "missing") == 1


@pytest.mark.parametrize(
    "labels",
    [None, list(reversed(CLASSES)), list(CLASSES[:-1]), [CLASSES[0]] * len(CLASSES)],
    ids=["missing", "reversed", "short", "duplicate"],
)
def test_reload_rejects_incompatible_labels_before_inference(tmp_path, labels):
    config = {"run": "smoke", "model": "cnn", "train_ids": [], "val_ids": [], "leads": LEADS}
    if labels is not None:
        config["labels"] = labels
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "normalization.json").write_text("{}", encoding="utf-8")
    (tmp_path / "smoke.pt").touch()
    (tmp_path / "val_before_reload.csv").touch()
    previous = tmp_path / "val.csv"
    previous.write_bytes(b"previous output")

    with pytest.raises(ValueError, match="labels"):
        train_module.run_reload_only(tmp_path, tmp_path)
    assert previous.read_bytes() == b"previous output"


def test_smoke_with_missing_waveforms_returns_nonzero(tmp_path) -> None:
    rows = [
        {
            "ecg_id": i,
            "patient_id": 1000 + i,
            "strat_fold": 1,
            "filename_lr": f"records100/00000/{i:05d}_lr",
            "scp_codes": "{'NORM': 100.0}",
        }
        for i in range(1, 33)
    ]
    rows += [
        {
            "ecg_id": 100 + i,
            "patient_id": 2000 + i,
            "strat_fold": 9,
            "filename_lr": f"records100/00000/{100 + i:05d}_lr",
            "scp_codes": "{'NORM': 100.0}",
        }
        for i in range(1, 9)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "ptbxl_database.csv", index=False)
    _statements().to_csv(tmp_path / "scp_statements.csv")

    code = train_module.main(
        [
            "--model", "cnn", "--smoke",
            "--data-root", str(tmp_path),
            "--artifact-dir", str(tmp_path / "artifacts"),
        ]
    )
    assert code == 1
