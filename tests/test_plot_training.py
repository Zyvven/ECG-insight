"""Day06 A：绘图/素材脚本 plot_training.py 的手写小例子测试。

不联网、不训练、不推理；用临时小日志与小汇总验证列校验、出图可读与按集合统计。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plot_training as plot_module  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def write_history(path: Path, rows: list[dict], header: str | None = None) -> None:
    header = header or "epoch,train_loss,val_loss,val_macro_auroc"
    lines = [header]
    for row in rows:
        lines.append(
            ",".join(str(row[col]) for col in plot_module.HISTORY_COLUMNS)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def small_rows(n: int = 3) -> list[dict]:
    return [
        {
            "epoch": epoch,
            "train_loss": 0.8 - 0.1 * epoch,
            "val_loss": 0.6 - 0.01 * epoch + 0.02 * (epoch % 2),
            "val_macro_auroc": 0.7 + 0.05 * epoch,
        }
        for epoch in range(1, n + 1)
    ]


def small_summary() -> dict:
    counts = [10, 6, 5, 4, 3]
    return {
        "labels": list(plot_module.LABELS),
        "before": {"records": 35, "patients": 30},
        "after": {"records": 28, "patients": 25},
        "excluded_no_label": 7,
        "multi_label_records": 4,
        "positive_counts": counts,
        "positive_rates": [count / 28 for count in counts],
        "cooccurrence": [
            [10, 1, 0, 0, 0],
            [1, 6, 1, 0, 0],
            [0, 1, 5, 0, 0],
            [0, 0, 0, 4, 0],
            [0, 0, 0, 0, 3],
        ],
    }


def small_split_stats() -> dict:
    return {
        "splits": {
            "train": {
                "records": 16,
                "patients": 12,
                "positive_counts": [8, 5, 4, 3, 2],
                "positive_rates": [0.5, 0.3125, 0.25, 0.1875, 0.125],
            },
            "val": {
                "records": 6,
                "patients": 5,
                "positive_counts": [3, 2, 2, 1, 1],
                "positive_rates": [0.5, 0.333, 0.333, 0.167, 0.167],
            },
            "test": {
                "records": 6,
                "patients": 5,
                "positive_counts": [3, 2, 2, 1, 1],
                "positive_rates": [0.5, 0.333, 0.333, 0.167, 0.167],
            },
        },
        "label_count_distribution": {1: 12, 2: 3, 3: 1, 4: 0},
        "patient_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "valid_records": 16,
    }


def small_configs() -> dict:
    return {
        "cnn": {
            "model": "cnn",
            "best_epoch": 3,
            "best_macro_auroc": 0.85,
            "train_seconds": 10.0,
            "device": "cpu",
            "threads": 8,
            "batch_size": 64,
            "python_version": "3.12.10",
            "torch_version": "2.16.0+cpu",
            "numpy_version": "2.5.5",
        },
        "cnn_weighted": {
            "model": "cnn_weighted",
            "best_epoch": 3,
            "best_macro_auroc": 0.85,
            "train_seconds": 11.0,
            "device": "cpu",
            "threads": 8,
            "batch_size": 64,
            "python_version": "3.12.10",
            "torch_version": "2.16.0+cpu",
            "numpy_version": "2.5.5",
            "train_positive_counts": [8, 5, 4, 3, 2],
            "pos_weight": [1.0, 2.2, 3.0, 4.33, 7.0],
        },
    }


HAS_REAL_LOGS = (
    (ROOT / "artifacts" / "cnn" / "history.csv").is_file()
    and (ROOT / "artifacts" / "cnn_weighted" / "history.csv").is_file()
)


@pytest.mark.skipif(not HAS_REAL_LOGS, reason="本机没有真实训练日志")
def test_read_history_real_logs_are_complete() -> None:
    for name in ("cnn", "cnn_weighted"):
        rows = plot_module.read_history(ROOT / "artifacts" / name / "history.csv")
        assert len(rows) == 12
        assert [row["epoch"] for row in rows] == list(range(1, 13))
        assert all(np.isfinite(row["train_loss"]) for row in rows)
        assert all(np.isfinite(row["val_macro_auroc"]) for row in rows)


def test_read_history_rejects_missing_column(tmp_path) -> None:
    path = tmp_path / "history.csv"
    path.write_text("epoch,train_loss,val_macro_auroc\n1,0.5,0.7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少列"):
        plot_module.read_history(path)


def test_read_history_rejects_missing_epoch_and_nonfinite(tmp_path) -> None:
    gap = tmp_path / "gap.csv"
    write_history(gap, [small_rows()[0], small_rows()[2]])
    with pytest.raises(ValueError, match="轮次"):
        plot_module.read_history(gap)

    bad = tmp_path / "nan.csv"
    rows = small_rows()
    rows[1]["val_loss"] = float("nan")
    bad.write_text(
        "epoch,train_loss,val_loss,val_macro_auroc\n"
        + "\n".join(f"{r['epoch']},{r['train_loss']},{r['val_loss']},{r['val_macro_auroc']}" for r in rows)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="非有限"):
        plot_module.read_history(bad)

    empty = tmp_path / "empty.csv"
    empty.write_text("epoch,train_loss,val_loss,val_macro_auroc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="为空"):
        plot_module.read_history(empty)


def test_figures_are_readable_png(tmp_path) -> None:
    summary = small_summary()
    histories = {"cnn": small_rows(), "cnn_weighted": small_rows()}
    best_epochs = {"cnn": 3, "cnn_weighted": 3}
    split_stats = small_split_stats()

    targets = {
        "cooccurrence.png": lambda p: plot_module.plot_cooccurrence(summary, p),
        "training_curves.png": lambda p: plot_module.plot_curves(histories, best_epochs, p),
        "train_loss_cnn.png": lambda p: plot_module.plot_train_loss(
            histories["cnn"], 3, "cnn", p
        ),
        "train_loss_cnn_weighted.png": lambda p: plot_module.plot_train_loss(
            histories["cnn_weighted"], 3, "cnn_weighted", p
        ),
        "label_distribution.png": lambda p: plot_module.plot_label_distribution(
            summary, split_stats["label_count_distribution"], p
        ),
        "split_label_rates.png": lambda p: plot_module.plot_split_rates(split_stats, p),
    }
    for name, draw in targets.items():
        out = tmp_path / name
        draw(out)
        data = out.read_bytes()
        assert out.is_file() and len(data) > 1000, name
        assert data[:8] == PNG_MAGIC, name


def test_build_materials_md_mentions_required_parts() -> None:
    text = plot_module.build_materials_md(
        small_summary(),
        small_split_stats(),
        {"cnn": small_rows(), "cnn_weighted": small_rows()},
        small_configs(),
        {"cnn": 3, "cnn_weighted": 3},
    )
    assert "不能比较绝对高低" in text
    assert "train_val=0" in text
    assert "1 个标签 12 条" in text
    assert "best" in text or "最佳轮" in text


def test_main_writes_outputs_with_synthetic_inputs(tmp_path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    for name in ("cnn", "cnn_weighted"):
        model_dir = artifacts / name
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(small_configs()[name], ensure_ascii=False), encoding="utf-8"
        )
        write_history(model_dir / "history.csv", small_rows())
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(small_summary()), encoding="utf-8")
    monkeypatch.setattr(plot_module, "compute_split_stats", lambda root: small_split_stats())
    out_dir = tmp_path / "out"

    code = plot_module.main(
        [
            "--artifacts-root", str(artifacts),
            "--summary", str(summary_path),
            "--data-root", str(tmp_path / "data"),
            "--out", str(out_dir),
        ]
    )
    assert code == 0
    expected = {
        "cooccurrence.png",
        "training_curves.png",
        "train_loss_cnn.png",
        "train_loss_cnn_weighted.png",
        "label_distribution.png",
        "split_label_rates.png",
        "materials.md",
        "README.txt",
    }
    assert expected <= {p.name for p in out_dir.iterdir()}
    assert "Day06" in (out_dir / "materials.md").read_text(encoding="utf-8")


def _small_dataset(tmp_path: Path, *, n_train=2, n_val=1, n_test=1):
    root = tmp_path / "data"
    root.mkdir(parents=True)
    rows = []
    for index in range(1, n_train + 1):
        rows.append({"ecg_id": index, "patient_id": 100 + index, "strat_fold": 1,
                     "filename_lr": f"records100/00000/{index:05d}_lr",
                     "scp_codes": "{'NORM': 100.0, 'IMI': 0.0}"})
    for index in range(n_train + 1, n_train + n_val + 1):
        rows.append({"ecg_id": index, "patient_id": 100 + index, "strat_fold": 9,
                     "filename_lr": f"records100/00000/{index:05d}_lr",
                     "scp_codes": "{'NORM': 100.0}"})
    for index in range(n_train + n_val + 1, n_train + n_val + n_test + 1):
        rows.append({"ecg_id": index, "patient_id": 100 + index, "strat_fold": 10,
                     "filename_lr": f"records100/00000/{index:05d}_lr",
                     "scp_codes": "{'IMI': 100.0}"})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    pd.DataFrame(
        {"diagnostic": [1.0, 1.0], "diagnostic_class": ["NORM", "MI"]},
        index=["NORM", "IMI"],
    ).to_csv(root / "scp_statements.csv")
    return root


def test_compute_split_stats_counts_and_patient_isolation(tmp_path, monkeypatch) -> None:
    root = _small_dataset(tmp_path)
    monkeypatch.setattr(
        plot_module, "EXPECTED_SPLIT_COUNTS", {"train": 2, "val": 1, "test": 1}
    )
    stats = plot_module.compute_split_stats(root)
    assert stats["splits"]["train"]["records"] == 2
    assert stats["splits"]["train"]["positive_counts"] == [2, 2, 0, 0, 0]
    assert stats["splits"]["train"]["positive_rates"] == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert stats["splits"]["val"]["positive_counts"] == [1, 0, 0, 0, 0]
    assert stats["splits"]["test"]["positive_counts"] == [0, 1, 0, 0, 0]
    assert stats["patient_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert stats["label_count_distribution"] == {1: 2, 2: 2, 3: 0, 4: 0, 5: 0}
    assert stats["valid_records"] == 4

    monkeypatch.setattr(
        plot_module, "EXPECTED_SPLIT_COUNTS", {"train": 3, "val": 1, "test": 1}
    )
    with pytest.raises(ValueError, match="train 有效记录数"):
        plot_module.compute_split_stats(root)


def test_compute_split_stats_rejects_patient_overlap(tmp_path, monkeypatch) -> None:
    root = _small_dataset(tmp_path)
    monkeypatch.setattr(
        plot_module, "EXPECTED_SPLIT_COUNTS", {"train": 2, "val": 1, "test": 1}
    )
    path = root / "ptbxl_database.csv"
    database = pd.read_csv(path)
    database.loc[database["ecg_id"] == 3, "patient_id"] = 101  # 与 train 的 ecg_id=1 同一患者
    database.to_csv(path, index=False)
    with pytest.raises(ValueError, match="患者"):
        plot_module.compute_split_stats(root)

def test_materials_use_log_epochs_and_make_no_verification_claims():
    histories = {"cnn": small_rows(), "cnn_weighted": small_rows()}
    histories["cnn"][0]["val_macro_auroc"] = 0.85  # exact tie, first wins
    configs = small_configs()
    configs["cnn"]["best_epoch"] = 1
    text = plot_module.build_materials_md(
        small_summary(), small_split_stats(), histories, configs, {"cnn": 1, "cnn_weighted": 3}
    )
    assert "普通模型第 1 轮" in text and "加权模型第 3 轮" in text
    for claim in ("第 12 轮", "15 项", "补齐并校验", "i7-13650HX", "星标"):
        assert claim not in text
    assert "未核验" in text


@pytest.mark.parametrize("key, value", [("best_epoch", 1), ("best_macro_auroc", 0.91), ("epochs", 4)])
def test_reject_inconsistent_history_before_drawing(key, value):
    config = small_configs()["cnn"]
    config[key] = value
    with pytest.raises(ValueError, match="cnn"):
        plot_module.checked_best_epoch("cnn", small_rows(), config)
