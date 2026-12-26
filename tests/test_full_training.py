"""Day03 A：完整训练纯函数的手写小例子测试（不启动完整训练、不联网）。"""

from __future__ import annotations

import csv
import math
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
from src.model import build_model  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def make_tensor_data(n: int = 10, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 12, 1000, generator=generator)
    y = (torch.rand(n, 5, generator=generator) > 0.5).float()
    return x, y


class BatchSizeModel(nn.Module):
    """记录每批大小，并让 loss 依赖参数以便反向传播。"""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.sizes: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.sizes.append(int(x.shape[0]))
        mean = x.mean(dim=(1, 2))
        return (mean * self.weight).unsqueeze(1).expand(-1, 5)


def test_train_one_epoch_last_batch_and_update_count() -> None:
    x, y = make_tensor_data(10)
    model = BatchSizeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    result = training.train_one_epoch(
        model, optimizer, criterion, x, y, batch_size=4, seed=42
    )

    assert model.sizes == [4, 4, 2]  # 最后一批保留不足的 2 条
    assert result["updates"] == 3
    assert result["epoch_samples"] == 10
    assert math.isfinite(result["mean_loss"])


def test_train_one_epoch_shuffle_is_seeded() -> None:
    x = torch.arange(10, dtype=torch.float32).reshape(10, 1, 1).expand(10, 12, 1000).contiguous()
    y = torch.zeros(10, 5)

    def first_batch_means(seed: int) -> list[float]:
        seen: list[torch.Tensor] = []

        class Recorder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.1))

            def forward(self, xb: torch.Tensor) -> torch.Tensor:
                seen.append(xb[:, 0, 0].clone())
                mean = xb.mean(dim=(1, 2))
                return (mean * self.weight).unsqueeze(1).expand(-1, 5)

        model = Recorder()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        training.train_one_epoch(
            model, optimizer, nn.BCEWithLogitsLoss(), x, y, batch_size=4, seed=seed
        )
        return [value for batch in seen for value in batch.tolist()]

    assert first_batch_means(42) == first_batch_means(42)
    order = first_batch_means(42)
    assert sorted(order) == [float(i) for i in range(10)]  # 覆盖全部样本且无重复


def test_select_best_epoch_not_last_and_tie_earlier() -> None:
    history = [
        {"epoch": 1, "val_macro_auroc": 0.80},
        {"epoch": 2, "val_macro_auroc": 0.90},
        {"epoch": 3, "val_macro_auroc": 0.85},
    ]
    assert training.select_best(history) == (2, 0.90)

    tie = [
        {"epoch": 1, "val_macro_auroc": 0.9},
        {"epoch": 2, "val_macro_auroc": 0.9},
    ]
    assert training.select_best(tie) == (1, 0.9)

    with pytest.raises(ValueError):
        training.select_best([])
    with pytest.raises(ValueError):
        training.select_best(
            [
                {"epoch": 2, "val_macro_auroc": 0.9},
                {"epoch": 1, "val_macro_auroc": 0.8},
            ]
        )
    with pytest.raises(ValueError):
        training.select_best([{"epoch": 1, "val_macro_auroc": float("nan")}])


def test_macro_auroc_uses_score_labels_and_requires_five_valid_classes() -> None:
    good_y = np.array(
        [
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [1, 1, 0, 0, 1],
            [0, 0, 1, 0, 0],
            [1, 0, 0, 1, 1],
            [0, 1, 1, 1, 0],
        ],
        dtype=int,
    )
    good_p = np.random.default_rng(1).random((6, 5))
    value = training.macro_auroc(good_y, good_p)
    assert 0.0 <= value <= 1.0 and math.isfinite(value)

    bad_y = good_y.copy()
    bad_y[:, 4] = 0  # HYP 只有一类，macro AUROC 无定义
    with pytest.raises(ValueError, match="macro AUROC"):
        training.macro_auroc(bad_y, good_p)


def test_evaluate_split_covers_all_and_is_deterministic() -> None:
    torch.manual_seed(42)
    model = build_model()
    x, y = make_tensor_data(10)
    criterion = nn.BCEWithLogitsLoss()

    first = training.evaluate_split(model, x, y, criterion, batch_size=4)
    second = training.evaluate_split(model, x, y, criterion, batch_size=4)

    assert first["samples"] == 10
    assert first["scores"].shape == (10, 5)
    assert first["scores"].dtype == np.float32
    assert np.isfinite(first["mean_loss"])
    assert np.all(first["scores"] >= 0) and np.all(first["scores"] <= 1)
    assert not model.training
    assert np.array_equal(first["scores"], second["scores"])


def test_write_history_csv_header_and_atomic(tmp_path) -> None:
    history = [
        {"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "val_macro_auroc": 0.7},
        {"epoch": 2, "train_loss": 0.4, "val_loss": 0.55, "val_macro_auroc": 0.75},
    ]
    path = tmp_path / "history.csv"
    training.write_history_csv(path, history)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "epoch,train_loss,val_loss,val_macro_auroc"
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert [row[0] for row in rows[1:]] == ["1", "2"]
    assert float(rows[1][3]) == 0.7
    assert not (tmp_path / "history.csv.tmp").exists()

    with pytest.raises(ValueError):
        training.write_history_csv(
            tmp_path / "bad.csv", [{"epoch": 2, "train_loss": 0.1, "val_loss": 0.1, "val_macro_auroc": 0.5}]
        )
    with pytest.raises(ValueError):
        training.write_history_csv(
            tmp_path / "bad2.csv",
            [{"epoch": 1, "train_loss": float("nan"), "val_loss": 0.1, "val_macro_auroc": 0.5}],
        )


def test_decision_diff_count_threshold_boundary() -> None:
    before = np.array([[0.5, 0.4999, 0.2], [0.7, 0.3, 0.1]])
    after = np.array([[0.5, 0.5001, 0.2], [0.7, 0.3, 0.1]])
    assert training.decision_diff_count(before, after) == 1
    assert training.decision_diff_count(before, before) == 0
    with pytest.raises(ValueError):
        training.decision_diff_count(before, after[:, :2])
    with pytest.raises(ValueError):
        training.decision_diff_count(before, after + 1.0)


def _full_config() -> dict:
    return {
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


def test_validate_full_config_accepts_and_rejects_bad_order() -> None:
    config = _full_config()
    training.validate_full_config(config, leads=LEADS, train_count=17084, val_count=2146)

    reversed_labels = dict(config, labels=list(reversed(training.LABELS)))
    with pytest.raises(ValueError, match="labels"):
        training.validate_full_config(
            reversed_labels, leads=LEADS, train_count=17084, val_count=2146
        )

    short_labels = dict(config, labels=list(training.LABELS)[:-1])
    with pytest.raises(ValueError, match="labels"):
        training.validate_full_config(
            short_labels, leads=LEADS, train_count=17084, val_count=2146
        )

    reversed_leads = dict(config, leads=list(reversed(LEADS)))
    with pytest.raises(ValueError, match="leads"):
        training.validate_full_config(
            reversed_leads, leads=LEADS, train_count=17084, val_count=2146
        )

    missing = {key: value for key, value in config.items() if key != "best_epoch"}
    with pytest.raises(ValueError, match="best_epoch"):
        training.validate_full_config(
            missing, leads=LEADS, train_count=17084, val_count=2146
        )

    wrong_run = dict(config, run="smoke")
    with pytest.raises(ValueError, match="run"):
        training.validate_full_config(
            wrong_run, leads=LEADS, train_count=17084, val_count=2146
        )

    wrong_count = dict(config, train_count=1)
    with pytest.raises(ValueError, match="样本数"):
        training.validate_full_config(
            wrong_count, leads=LEADS, train_count=17084, val_count=2146
        )

    bad_best = dict(config, best_epoch=13)
    with pytest.raises(ValueError, match="best_epoch"):
        training.validate_full_config(
            bad_best, leads=LEADS, train_count=17084, val_count=2146
        )


@pytest.mark.parametrize("names", [
    ("best.pt", "config.json", "normalization.json", "history.csv", "val_before_reload.csv"),
    ("best.pt",), ("normalization.json",), ("history.csv",), ("config.json",),
    ("val_before_reload.csv",), ("val.csv",),
])
def test_partial_training_protected_before_reading_data(tmp_path, names, capsys):
    import train

    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    assert train.run_full_training(tmp_path / "missing", tmp_path) == 1
    assert "--overwrite" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        name: name.encode() for name in names
    }


def test_partial_training_explicit_overwrite_allows_data_check(tmp_path):
    import train

    (tmp_path / "best.pt").write_bytes(b"old")
    with pytest.raises(FileNotFoundError):
        train.run_full_training(tmp_path / "missing", tmp_path, overwrite=True)
    assert (tmp_path / "best.pt").read_bytes() == b"old"
