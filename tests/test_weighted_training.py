"""Day04 A：加权训练（pos_weight）与产物保护的手写小例子测试。

不跑完整训练、不读取真实文件、不联网。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.training as training  # noqa: E402
import train as train_module  # noqa: E402
from src.model import build_model  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def one_positive_each() -> np.ndarray:
    """4 条记录、每列恰有 1 个阳性 → pos_weight 应为 (4-1)/1 = 3。"""
    return np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 1],
        ],
        dtype=int,
    )


def test_pos_weight_four_rows_one_positive_is_three() -> None:
    counts, weights = training.compute_pos_weight(one_positive_each())
    assert counts == [1, 1, 1, 1, 1]
    assert weights == [3.0, 3.0, 3.0, 3.0, 3.0]


@pytest.mark.parametrize("column, label", [(0, "NORM"), (4, "HYP")])
def test_pos_weight_rejects_missing_positive_or_negative(column: int, label: str) -> None:
    no_positive = one_positive_each()
    no_positive[:, column] = 0
    with pytest.raises(ValueError, match=label):
        training.compute_pos_weight(no_positive)

    no_negative = one_positive_each()
    no_negative[:, column] = 1
    with pytest.raises(ValueError, match=label):
        training.compute_pos_weight(no_negative)


def test_pos_weight_rejects_bad_labels_and_expected_mismatch() -> None:
    fractional = one_positive_each().astype(float)
    fractional[0, 0] = 0.5
    with pytest.raises(ValueError, match="0/1"):
        training.compute_pos_weight(fractional)

    with pytest.raises(ValueError):
        training.compute_pos_weight(np.zeros((4,), dtype=int))

    with pytest.raises(ValueError, match="预期"):
        training.compute_pos_weight(
            one_positive_each(), expected_counts=[1, 1, 1, 1, 0]
        )


def test_weighted_loss_only_multiplies_positive_terms() -> None:
    torch.manual_seed(0)
    labels = torch.tensor(one_positive_each(), dtype=torch.float32)
    logits = torch.randn(4, 5)
    pos_weight = torch.tensor([3.0] * 5)

    per_element = nn.BCEWithLogitsLoss(reduction="none")(logits, labels)
    manual = (
        per_element * torch.where(labels == 1, pos_weight, torch.ones_like(labels))
    ).mean()
    weighted = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits, labels)
    plain = nn.BCEWithLogitsLoss()(logits, labels)

    assert torch.allclose(weighted, manual)
    assert not torch.allclose(weighted, plain)


def test_validation_labels_do_not_change_pos_weight() -> None:
    train_labels = one_positive_each()
    val_labels_a = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=int)
    val_labels_b = np.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=int)
    assert not np.array_equal(val_labels_a, val_labels_b)

    counts_a, weights_a = training.compute_pos_weight(train_labels)
    counts_b, weights_b = training.compute_pos_weight(train_labels)
    assert counts_a == counts_b
    assert weights_a == weights_b
    assert weights_a == [3.0, 3.0, 3.0, 3.0, 3.0]


def test_validation_loss_stays_unweighted() -> None:
    """验证损失沿用传入的未加权 BCE：与手工 unweighted 计算一致。"""
    torch.manual_seed(42)
    model = build_model()
    x = torch.randn(6, 12, 1000)
    y = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [1, 1, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    criterion = nn.BCEWithLogitsLoss()
    result = training.evaluate_split(model, x, y, criterion, batch_size=4)

    model.eval()
    with torch.no_grad():
        manual = float(criterion(model(x), y).item())
    assert result["mean_loss"] == pytest.approx(manual, abs=1e-6)
    assert result["samples"] == 6


@pytest.mark.parametrize(
    "names",
    [
        ("best.pt",),
        ("config.json",),
        ("normalization.json",),
        ("history.csv",),
        ("val_before_reload.csv",),
        ("val.csv",),
        (
            "best.pt",
            "config.json",
            "normalization.json",
            "history.csv",
            "val_before_reload.csv",
            "val.csv",
        ),
    ],
)
def test_weighted_training_protects_existing_partial_artifacts(tmp_path, names, capsys) -> None:
    for name in names:
        (tmp_path / name).write_bytes(name.encode("utf-8"))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    assert train_module.run_weighted_training(tmp_path / "missing_data", tmp_path) == 1
    output = capsys.readouterr().out
    assert "--reload-only" in output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_weighted_training_refuses_ordinary_model_directory(tmp_path, monkeypatch) -> None:
    ordinary_dir = tmp_path / "artifacts" / "cnn"
    weighted_dir = tmp_path / "artifacts" / "cnn_weighted"
    ordinary_dir.mkdir(parents=True)
    monkeypatch.setattr(train_module, "FULL_DEFAULT_ARTIFACT_DIR", ordinary_dir)
    monkeypatch.setattr(train_module, "FULL_WEIGHTED_DEFAULT_ARTIFACT_DIR", weighted_dir)

    with pytest.raises(ValueError, match="artifacts/cnn"):
        train_module.run_weighted_training(tmp_path / "missing_data", ordinary_dir)
    assert list(ordinary_dir.iterdir()) == []


def test_ordinary_training_refuses_weighted_model_directory(tmp_path, monkeypatch) -> None:
    ordinary_dir = tmp_path / "artifacts" / "cnn"
    weighted_dir = tmp_path / "artifacts" / "cnn_weighted"
    weighted_dir.mkdir(parents=True)
    monkeypatch.setattr(train_module, "FULL_DEFAULT_ARTIFACT_DIR", ordinary_dir)
    monkeypatch.setattr(train_module, "FULL_WEIGHTED_DEFAULT_ARTIFACT_DIR", weighted_dir)

    with pytest.raises(ValueError, match="artifacts/cnn_weighted"):
        train_module.run_full_training(tmp_path / "missing_data", weighted_dir)
    assert list(weighted_dir.iterdir()) == []


def test_cnn_weighted_smoke_combination_rejected(tmp_path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        train_module.main(
            ["--model", "cnn_weighted", "--smoke", "--data-root", str(tmp_path)]
        )
    assert excinfo.value.code == 2


def test_weighted_reload_rejects_wrong_model_before_reading_data(tmp_path) -> None:
    artifact_dir = tmp_path / "artifacts" / "cnn_weighted"
    artifact_dir.mkdir(parents=True)
    config = {
        "run": "full",
        "model": "cnn",
        "labels": list(training.LABELS),
        "leads": LEADS,
        "seed": 42,
        "epochs": 12,
        "batch_size": 64,
        "best_epoch": 3,
        "best_macro_auroc": 0.8,
        "train_count": 17084,
        "val_count": 2146,
    }
    (artifact_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (artifact_dir / "normalization.json").write_text(
        json.dumps({"leads": LEADS, "mean": [0.0] * 12, "std": [1.0] * 12, "std_floor": 1e-6}),
        encoding="utf-8",
    )
    (artifact_dir / "best.pt").write_bytes(b"weights")
    (artifact_dir / "val_before_reload.csv").write_text("old", encoding="utf-8")

    with pytest.raises(ValueError, match="cnn_weighted"):
        train_module.run_weighted_reload_only(tmp_path / "missing_data", artifact_dir)
    assert (artifact_dir / "val_before_reload.csv").read_bytes() == b"old"
    assert not (artifact_dir / "val.csv").exists()


def test_weighted_reload_missing_artifacts_returns_nonzero(tmp_path) -> None:
    assert train_module.run_weighted_reload_only(tmp_path, tmp_path / "missing") == 1


def _weighted_config() -> dict:
    return {
        "run": "full",
        "model": "cnn_weighted",
        "labels": list(training.LABELS),
        "leads": LEADS,
        "seed": 42,
        "epochs": 12,
        "batch_size": 64,
        "best_epoch": 3,
        "best_macro_auroc": 0.8,
        "train_count": 17084,
        "val_count": 2146,
        "train_positive_counts": [7596, 4379, 4186, 3907, 2119],
        "pos_weight": [
            (17084 - 7596) / 7596,
            (17084 - 4379) / 4379,
            (17084 - 4186) / 4186,
            (17084 - 3907) / 3907,
            (17084 - 2119) / 2119,
        ],
    }


def _validate(config: dict) -> None:
    counts = [7596, 4379, 4186, 3907, 2119]
    weights = [
        (17084 - count) / count for count in counts
    ]
    training.validate_weighted_config(
        config,
        leads=LEADS,
        train_count=17084,
        val_count=2146,
        positive_counts=counts,
        pos_weight=weights,
    )


def test_validate_weighted_config_accepts_and_rejects_mismatches() -> None:
    _validate(_weighted_config())

    missing_fields = _weighted_config()
    del missing_fields["pos_weight"]
    with pytest.raises(ValueError, match="pos_weight"):
        _validate(missing_fields)

    wrong_counts = dict(_weighted_config(), train_positive_counts=[1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="train_positive_counts"):
        _validate(wrong_counts)

    wrong_weights = dict(_weighted_config(), pos_weight=[1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="pos_weight"):
        _validate(wrong_weights)

    wrong_model = dict(_weighted_config(), model="cnn")
    with pytest.raises(ValueError, match="cnn_weighted"):
        _validate(wrong_model)

    short_weights = dict(_weighted_config(), pos_weight=[1.0, 2.0])
    with pytest.raises(ValueError, match="长度"):
        _validate(short_weights)


def test_day03_artifact_check_detects_tampering(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(train_module, "DAY03_ARTIFACT_DIR", tmp_path)

    with pytest.raises(FileNotFoundError):
        train_module.check_day03_artifacts()

    (tmp_path / "best.pt").write_bytes(b"changed")
    monkeypatch.setattr(
        train_module, "DAY03_SHA256", {"best.pt": "0" * 64}
    )
    with pytest.raises(ValueError, match="best.pt"):
        train_module.check_day03_artifacts()


@pytest.fixture
def fresh_ordinary(tmp_path, monkeypatch):
    """仅替换数据读取，使用小数组实跑 CNN 训练、落盘和新模型重载。"""
    monkeypatch.chdir(tmp_path)
    a = train_module
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 12, 1000)).astype(np.float32)
    y = np.eye(5, dtype=np.int64)
    ids = {"train": list(range(1, 6)), "val": list(range(6, 11))}
    monkeypatch.setattr(training, "EPOCHS", 1)
    monkeypatch.setattr(a, "FULL_TRAIN_COUNT", 5)
    monkeypatch.setattr(a, "FULL_VAL_COUNT", 5)
    monkeypatch.setattr(a, "EXPECTED_TRAIN_POSITIVE_COUNTS", (1,) * 5)
    monkeypatch.setattr(a, "prepare_full_data", lambda root: dict(
        train_ids=ids["train"], val_ids=ids["val"], leads=LEADS,
        x_train=x[:5], x_val=x[5:], y_train=y, y_val=y,
    ))
    monkeypatch.setattr(a, "load_database", lambda root: None)
    monkeypatch.setattr(a, "load_statements", lambda root: None)
    monkeypatch.setattr(a, "build_labeled_table", lambda db, scp: (None, None))
    monkeypatch.setattr(a, "split_ids", lambda table, labels: ids)
    monkeypatch.setattr(a, "load_many_samples", lambda ids, **kw: (x[5:], LEADS, y))
    ordinary = a.FULL_DEFAULT_ARTIFACT_DIR
    assert a.run_full_training(tmp_path, ordinary) == 0
    config = ordinary / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    cfg["train_seconds"] = 262.7
    config.write_text(json.dumps(cfg), encoding="utf-8")
    assert a.run_full_reload_only(tmp_path, ordinary) == 0
    return ordinary


def test_fresh_ordinary_allows_weighted_training_and_protects_files(tmp_path, fresh_ordinary):
    ordinary = fresh_ordinary
    old = {p.name: p.read_bytes() for p in ordinary.iterdir()}
    weighted = tmp_path / "weighted"
    assert train_module.run_weighted_training(tmp_path, weighted) == 0
    assert (weighted / "best.pt").is_file()
    assert {p.name: p.read_bytes() for p in ordinary.iterdir()} == old
    (ordinary / "history.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="history.csv"):
        train_module.run_weighted_training(tmp_path, tmp_path / "retry")


def test_fresh_ordinary_cannot_replace_baseline_during_training(
    tmp_path, fresh_ordinary, monkeypatch
):
    original = training.train_one_epoch

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        (fresh_ordinary / "val.csv").write_text("changed", encoding="utf-8")
        return result

    monkeypatch.setattr(training, "train_one_epoch", mutate)
    weighted = tmp_path / "weighted"
    with pytest.raises(ValueError, match="val.csv"):
        train_module.run_weighted_training(tmp_path, weighted)
    assert not (weighted / "config.json").exists()


def test_fresh_ordinary_rejects_incomplete_manifest(tmp_path, fresh_ordinary):
    (fresh_ordinary / "baseline.sha256.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="baseline.sha256.json"):
        train_module.run_weighted_training(tmp_path, tmp_path / "weighted")
