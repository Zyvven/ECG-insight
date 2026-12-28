"""Day05 A：冻结清单核验、冻结模型推理与成套发布的手写小例子测试。

全部用临时小文件与人工数组，不联网、不跑正式推理、不读真实波形。
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.frozen_inference as frozen  # noqa: E402
import train as train_module  # noqa: E402
from src.model import build_model  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
HEADER = "ecg_id,y_NORM,y_MI,y_STTC,y_CD,y_HYP,p_NORM,p_MI,p_STTC,p_CD,p_HYP"


def full_config(model_name: str) -> dict:
    config = {
        "run": "full",
        "model": model_name,
        "labels": list(frozen.CLASSES),
        "leads": LEADS,
        "seed": 42,
        "epochs": 12,
        "batch_size": 64,
        "best_epoch": 3,
        "best_macro_auroc": 0.9,
        "train_count": train_module.FULL_TRAIN_COUNT,
        "val_count": train_module.FULL_VAL_COUNT,
    }
    if model_name == "cnn_weighted":
        config["train_positive_counts"] = [7596, 4379, 4186, 3907, 2119]
        config["pos_weight"] = [
            (train_module.FULL_TRAIN_COUNT - p) / p
            for p in (7596, 4379, 4186, 3907, 2119)
        ]
    return config


def normalization_dict() -> dict:
    return {
        "leads": LEADS,
        "mean": [0.0] * 12,
        "std": [1.0] * 12,
        "std_floor": 1e-6,
    }


def write_frozen_tree(tmp_path: Path) -> tuple[Path, str]:
    """构造临时冻结目录（12 项文件）与 manifest.json，返回 (artifacts_root, manifest_sha)。"""
    artifacts = tmp_path / "artifacts"
    (artifacts / "day04").mkdir(parents=True)
    (artifacts / "day04" / "metrics.json").write_text('{"val": {}}', encoding="utf-8")
    (artifacts / "day04" / "thresholds.json").write_text(
        json.dumps({"split": "val", "labels": list(frozen.CLASSES), "thresholds": {}}),
        encoding="utf-8",
    )
    torch.manual_seed(42)
    state = build_model().state_dict()
    sha: dict[str, str] = {}
    for name in ("metrics.json", "thresholds.json"):
        sha[name] = frozen.sha256_file(artifacts / "day04" / name)
    for model_name in frozen.MODEL_NAMES:
        model_dir = artifacts / model_name
        model_dir.mkdir(parents=True)
        torch.save(state, model_dir / "best.pt")
        (model_dir / "config.json").write_text(
            json.dumps(full_config(model_name), ensure_ascii=False), encoding="utf-8"
        )
        (model_dir / "normalization.json").write_text(
            json.dumps(normalization_dict()), encoding="utf-8"
        )
        (model_dir / "history.csv").write_text(
            "epoch,train_loss,val_loss,val_macro_auroc\n1,0.5,0.6,0.7\n", encoding="utf-8"
        )
        (model_dir / "val.csv").write_text(HEADER + "\n", encoding="utf-8")
        for file_name in frozen.MODEL_FILES:
            sha[f"{model_name}/{file_name}"] = frozen.sha256_file(model_dir / file_name)
    manifest = {
        "split": "val",
        "sample_count": frozen.FREEZE_SAMPLE_COUNT,
        "labels": list(frozen.CLASSES),
        "sha256": sha,
    }
    manifest_path = artifacts / "day04" / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return artifacts, frozen.sha256_file(manifest_path)


def test_verify_freeze_manifest_ok_and_rejects_changes(tmp_path) -> None:
    artifacts, manifest_sha = write_frozen_tree(tmp_path)
    result = frozen.verify_freeze_manifest(artifacts, expected_manifest_sha256=manifest_sha)
    assert result["verified_files"] == 12
    assert result["manifest_sha256"] == manifest_sha

    with pytest.raises(ValueError, match="冻结清单 SHA256"):
        frozen.verify_freeze_manifest(artifacts, expected_manifest_sha256="0" * 64)

    (artifacts / "cnn" / "best.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="哈希不符"):
        frozen.verify_freeze_manifest(artifacts, expected_manifest_sha256=manifest_sha)


def test_verify_freeze_manifest_rejects_missing_file_and_extra_key(tmp_path) -> None:
    artifacts, manifest_sha = write_frozen_tree(tmp_path)
    (artifacts / "cnn_weighted" / "history.csv").unlink()
    with pytest.raises(FileNotFoundError, match="history.csv"):
        frozen.verify_freeze_manifest(artifacts, expected_manifest_sha256=manifest_sha)

    artifacts2, _ = write_frozen_tree(tmp_path / "second")
    manifest_path = artifacts2 / "day04" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"]["day02/cnn/best.pt"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="文件项不符"):
        frozen.verify_freeze_manifest(
            artifacts2, expected_manifest_sha256=frozen.sha256_file(manifest_path)
        )


def test_load_frozen_model_rejects_swapped_and_bad_config(tmp_path) -> None:
    artifacts, _ = write_frozen_tree(tmp_path)
    loaded = frozen.load_frozen_model(artifacts, "cnn")
    assert loaded["leads"] == LEADS
    assert loaded["model_sha256"] == frozen.sha256_file(artifacts / "cnn" / "best.pt")

    # 两套目录对调：cnn 目录里放 cnn_weighted 的配置
    swapped = full_config("cnn_weighted")
    (artifacts / "cnn" / "config.json").write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError, match="cnn"):
        frozen.load_frozen_model(artifacts, "cnn")

    bad_labels = full_config("cnn")
    bad_labels["labels"] = list(reversed(frozen.CLASSES))
    (artifacts / "cnn" / "config.json").write_text(json.dumps(bad_labels), encoding="utf-8")
    with pytest.raises(ValueError, match="labels"):
        frozen.load_frozen_model(artifacts, "cnn")

    bad_leads = full_config("cnn")
    bad_leads["leads"] = list(reversed(LEADS))
    (artifacts / "cnn" / "config.json").write_text(json.dumps(bad_leads), encoding="utf-8")
    with pytest.raises(ValueError, match="导联"):
        frozen.load_frozen_model(artifacts, "cnn")

    bad_norm = normalization_dict()
    bad_norm["leads"] = list(reversed(LEADS))
    (artifacts / "cnn" / "config.json").write_text(
        json.dumps(full_config("cnn")), encoding="utf-8"
    )
    (artifacts / "cnn" / "normalization.json").write_text(json.dumps(bad_norm), encoding="utf-8")
    with pytest.raises(ValueError, match="导联"):
        frozen.load_frozen_model(artifacts, "cnn")


def test_load_frozen_model_rejects_bad_weight_shape(tmp_path) -> None:
    artifacts, _ = write_frozen_tree(tmp_path)
    state = {"classifier.weight": torch.zeros(5, 63)}  # 缺键且形状错误的 state_dict
    torch.save(state, artifacts / "cnn" / "best.pt")
    with pytest.raises(ValueError, match="不匹配"):
        frozen.load_frozen_model(artifacts, "cnn")
    with pytest.raises(ValueError, match="未知模型"):
        frozen.load_frozen_model(artifacts, "other")


def test_predict_scores_shape_tail_batch_range_and_single_transform() -> None:
    torch.manual_seed(42)
    model = build_model()
    frozen_model = {
        "model_name": "cnn",
        "model": model,
        "normalization": normalization_dict(),
        "leads": LEADS,
    }
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(10, 12, 1000)).astype(np.float32)
    original = signals.copy()

    scores = frozen.predict_scores_for_model(frozen_model, signals, batch_size=4, threads=1)
    again = frozen.predict_scores_for_model(frozen_model, signals, batch_size=4, threads=1)

    assert scores.shape == (10, 5)
    assert scores.dtype == np.float32
    assert np.all(scores >= 0) and np.all(scores <= 1)
    assert np.array_equal(signals, original)  # 不修改原始波形
    assert np.array_equal(scores, again)

    # 只按已保存参数变换一次：结果等于手工标准化后一次性前向
    tensor = torch.from_numpy(signals)
    with torch.no_grad():
        expected = torch.sigmoid(model(tensor)).numpy().astype(np.float32)
    assert np.allclose(scores, expected, atol=1e-6)


def test_predict_scores_rejects_bad_inputs() -> None:
    torch.manual_seed(42)
    frozen_model = {
        "model_name": "cnn",
        "model": build_model(),
        "normalization": normalization_dict(),
        "leads": LEADS,
    }
    with pytest.raises(ValueError, match="原始波形"):
        frozen.predict_scores_for_model(
            frozen_model, np.zeros((2, 5, 1000), dtype=np.float32)
        )
    bad = np.zeros((2, 12, 1000), dtype=np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        frozen.predict_scores_for_model(frozen_model, bad)
    with pytest.raises(ValueError, match="batch_size"):
        frozen.predict_scores_for_model(
            frozen_model, np.zeros((1, 12, 1000), dtype=np.float32), batch_size=0
        )


def _test_arrays(n: int = frozen.TEST_SAMPLE_COUNT):
    ids = list(range(1, n + 1))
    rng = np.random.default_rng(1)
    y = (rng.random((n, 5)) > 0.5).astype(np.int64)
    scores = {
        "cnn": rng.random((n, 5)).astype(np.float32),
        "cnn_weighted": rng.random((n, 5)).astype(np.float32),
    }
    return ids, y, scores


def test_validate_inference_inputs_rejects_bad_arrays() -> None:
    ids, y, scores = _test_arrays()
    frozen.validate_inference_inputs(ids, y, scores)

    with pytest.raises(ValueError, match="重复"):
        bad_ids = ids[:-1] + [ids[0]]
        frozen.validate_inference_inputs(bad_ids, y, scores)
    with pytest.raises(ValueError, match="升序"):
        frozen.validate_inference_inputs(list(reversed(ids)), y, scores)
    with pytest.raises(ValueError, match="样本数"):
        frozen.validate_inference_inputs(ids[:-1], y[:-1], {k: v[:-1] for k, v in scores.items()})
    with pytest.raises(ValueError, match="标签"):
        bad_y = y.copy()
        bad_y[0, 0] = 2
        frozen.validate_inference_inputs(ids, bad_y, scores)
    bad_scores = {k: v.copy() for k, v in scores.items()}
    bad_scores["cnn"][0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        frozen.validate_inference_inputs(ids, y, bad_scores)
    bad_scores = {k: v.copy() for k, v in scores.items()}
    bad_scores["cnn_weighted"][0, 0] = 1.5
    with pytest.raises(ValueError, match="0, 1|\\[0, 1\\]"):
        frozen.validate_inference_inputs(ids, y, bad_scores)
    with pytest.raises(ValueError, match="scores_by_model"):
        frozen.validate_inference_inputs(ids, y, {"cnn": scores["cnn"]})


def test_publish_outputs_manifest_and_refuses_existing(tmp_path) -> None:
    ids, y, scores = _test_arrays()
    out_dir = tmp_path / "artifacts" / "day05" / "inference"
    model_sha = {"cnn": "a" * 64, "cnn_weighted": "b" * 64}
    manifest = frozen.publish_inference_outputs(
        out_dir,
        ids,
        y,
        scores,
        freeze_sha256=frozen.FREEZE_MANIFEST_SHA256,
        model_sha256=model_sha,
    )

    for name in frozen.OUTPUT_FILES:
        assert (out_dir / name).is_file()
    with open(out_dir / "cnn.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == HEADER.split(",")
    assert len(rows) == frozen.TEST_SAMPLE_COUNT + 1
    assert all(len(row) == 11 for row in rows)
    assert [int(row[0]) for row in rows[1:]] == ids

    assert manifest["split"] == "test"
    assert manifest["sample_count"] == frozen.TEST_SAMPLE_COUNT
    assert manifest["labels"] == list(frozen.CLASSES)
    assert manifest["freeze_sha256"] == frozen.FREEZE_MANIFEST_SHA256.lower()
    assert manifest["sha256"]["cnn.csv"] == frozen.sha256_file(out_dir / "cnn.csv")
    assert manifest["sha256"]["cnn_weighted.csv"] == frozen.sha256_file(
        out_dir / "cnn_weighted.csv"
    )
    assert manifest["model_sha256"] == model_sha
    assert "inference.json" not in manifest["sha256"]

    with pytest.raises(FileExistsError, match="overwrite"):
        frozen.publish_inference_outputs(
            out_dir,
            ids,
            y,
            scores,
            freeze_sha256=frozen.FREEZE_MANIFEST_SHA256,
            model_sha256=model_sha,
        )

    changed = {k: np.clip(v * 0.5, 0, 1).astype(np.float32) for k, v in scores.items()}
    frozen.publish_inference_outputs(
        out_dir,
        ids,
        y,
        changed,
        freeze_sha256=frozen.FREEZE_MANIFEST_SHA256,
        model_sha256=model_sha,
        overwrite=True,
    )
    with open(out_dir / "cnn.csv", encoding="utf-8", newline="") as fh:
        new_rows = list(csv.reader(fh))
    assert len(new_rows) == frozen.TEST_SAMPLE_COUNT + 1
    assert not list(out_dir.glob(".backup-*"))
    assert not list(out_dir.glob("*.tmp"))


def test_publish_second_file_failure_rolls_back_previous(tmp_path, monkeypatch) -> None:
    ids, y, scores = _test_arrays()
    out_dir = tmp_path / "artifacts" / "day05" / "inference"
    model_sha = {"cnn": "a" * 64, "cnn_weighted": "b" * 64}
    frozen.publish_inference_outputs(
        out_dir, ids, y, scores,
        freeze_sha256=frozen.FREEZE_MANIFEST_SHA256, model_sha256=model_sha,
    )
    before = {name: (out_dir / name).read_bytes() for name in frozen.OUTPUT_FILES}

    changed = {k: np.clip(v * 0.5, 0, 1).astype(np.float32) for k, v in scores.items()}
    real_replace = frozen.os.replace

    def failing_replace(src, dst):
        if Path(dst).name == "cnn_weighted.csv":
            raise OSError("模拟第二份写出失败")
        return real_replace(src, dst)

    monkeypatch.setattr(frozen.os, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="回滚|恢复"):
        frozen.publish_inference_outputs(
            out_dir, ids, y, changed,
            freeze_sha256=frozen.FREEZE_MANIFEST_SHA256, model_sha256=model_sha,
            overwrite=True,
        )
    monkeypatch.undo()

    assert {name: (out_dir / name).read_bytes() for name in frozen.OUTPUT_FILES} == before
    assert not list(out_dir.glob(".backup-*"))
    assert not list(out_dir.glob("*.tmp"))


def test_publish_rollback_failure_keeps_backup_and_reports_path(tmp_path, monkeypatch) -> None:
    ids, y, scores = _test_arrays()
    out_dir = tmp_path / "artifacts" / "day05" / "inference"
    model_sha = {"cnn": "a" * 64, "cnn_weighted": "b" * 64}
    frozen.publish_inference_outputs(
        out_dir, ids, y, scores,
        freeze_sha256=frozen.FREEZE_MANIFEST_SHA256, model_sha256=model_sha,
    )
    before = {name: (out_dir / name).read_bytes() for name in frozen.OUTPUT_FILES}

    changed = {k: np.clip(v * 0.5, 0, 1).astype(np.float32) for k, v in scores.items()}
    real_replace = frozen.os.replace
    state = {"cnn_replaced": 0}

    def nasty_replace(src, dst):
        if Path(dst).name == "cnn.csv":
            state["cnn_replaced"] += 1
            if state["cnn_replaced"] >= 2:  # 第一次替换成功，回滚失败
                raise OSError("模拟回滚失败")
        if Path(dst).name == "cnn_weighted.csv":
            raise OSError("模拟第二份写出失败")
        return real_replace(src, dst)

    monkeypatch.setattr(frozen.os, "replace", nasty_replace)
    with pytest.raises(RuntimeError, match="回滚未完成") as excinfo:
        frozen.publish_inference_outputs(
            out_dir, ids, y, changed,
            freeze_sha256=frozen.FREEZE_MANIFEST_SHA256, model_sha256=model_sha,
            overwrite=True,
        )
    message = str(excinfo.value)
    backups = list(out_dir.glob(".backup-*"))
    assert backups and str(backups[0]) in message
    kept = {p.name: p.read_bytes() for p in backups[0].iterdir()}
    assert kept["cnn.csv"] == before["cnn.csv"]
    assert kept["cnn_weighted.csv"] == before["cnn_weighted.csv"]
    assert kept["inference.json"] == before["inference.json"]


def _small_dataset(tmp_path: Path, *, n_train=2, n_val=1, n_test=2) -> Path:
    root = tmp_path / "data"
    root.mkdir(parents=True)
    rows = []
    for index in range(1, n_train + 1):
        rows.append({"ecg_id": index, "patient_id": 100 + index, "strat_fold": 1,
                     "filename_lr": f"records100/00000/{index:05d}_lr", "scp_codes": "{'NORM': 100.0}"})
    for index in range(n_train + 1, n_train + n_val + 1):
        rows.append({"ecg_id": index, "patient_id": 100 + index, "strat_fold": 9,
                     "filename_lr": f"records100/00000/{index:05d}_lr", "scp_codes": "{'NORM': 100.0}"})
    for offset in range(1, n_test + 1):
        index = 50 + offset
        rows.append({"ecg_id": index, "patient_id": 200 + offset, "strat_fold": 10,
                     "filename_lr": f"records100/00000/{index:05d}_lr", "scp_codes": "{'NORM': 100.0}"})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    pd.DataFrame({"diagnostic": [1.0], "diagnostic_class": ["NORM"]}, index=["NORM"]).to_csv(
        root / "scp_statements.csv"
    )
    return root


def test_load_test_records_loads_only_test_ids(tmp_path, monkeypatch) -> None:
    root = _small_dataset(tmp_path)
    monkeypatch.setattr(train_module, "FULL_TRAIN_COUNT", 2)
    monkeypatch.setattr(train_module, "FULL_VAL_COUNT", 1)
    monkeypatch.setattr(frozen, "TEST_SAMPLE_COUNT", 2)
    calls = []

    def fake_load(ids, *, data_root, database, statements, progress_every=0):
        calls.append(list(ids))
        n = len(ids)
        return (
            np.zeros((n, 12, 1000), dtype=np.float32),
            LEADS,
            np.zeros((n, 5), dtype=np.int64),
        )

    monkeypatch.setattr(frozen, "load_many_samples", fake_load)
    records = frozen.load_test_records(root)
    assert records["ids"] == [51, 52]
    assert records["x"].shape == (2, 12, 1000)
    assert calls == [[51, 52]]

    monkeypatch.setattr(frozen, "TEST_SAMPLE_COUNT", 3)
    with pytest.raises(ValueError, match="有效记录数"):
        frozen.load_test_records(root)
