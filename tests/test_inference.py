"""Day03 B：本地 CNN 推理的人工夹具测试。

测试模型和波形都是临时构造的人工数据，不依赖本机 PTB-XL 文件或 A 的真实
权重；真实权重与 val.csv 的联调另行记录。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.inference as inference_module  # noqa: E402
import train as train_module  # noqa: E402
from src.data import CLASSES  # noqa: E402
from src.inference import (  # noqa: E402
    InferenceInputError,
    InferenceService,
    ModelUnavailableError,
)
from src.model import build_model  # noqa: E402

LEADS = [
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]


def fake_signal(ecg_id: int) -> np.ndarray:
    rng = np.random.default_rng(int(ecg_id))
    return rng.normal(0, 0.2, size=(12, 1000)).astype(np.float32)


def fake_loader(ecg_id: int, *, data_root):
    return (
        fake_signal(ecg_id),
        list(LEADS),
        np.array([0, 1, 0, 0, 0], dtype=np.int64),
    )


def base_config(run: str = "smoke") -> dict:
    return {
        "run": run,
        "model": "cnn",
        "labels": list(CLASSES),
        "leads": list(LEADS),
    }


def base_normalization() -> dict:
    return {
        "leads": list(LEADS),
        "mean": [0.1] * 12,
        "std": [0.5] * 12,
        "std_floor": 1e-6,
    }


def write_artifacts(
    root: Path,
    *,
    run: str = "smoke",
    config: dict | None = None,
    normalization: dict | None = None,
    weights_name: str | None = None,
) -> Path:
    artifact_dir = root / "model"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = build_model()
    weights = weights_name or ("smoke.pt" if run == "smoke" else "best.pt")
    torch.save(model.state_dict(), artifact_dir / weights)
    (artifact_dir / "config.json").write_text(
        json.dumps(config if config is not None else base_config(run)),
        encoding="utf-8",
    )
    (artifact_dir / "normalization.json").write_text(
        json.dumps(
            normalization if normalization is not None else base_normalization()
        ),
        encoding="utf-8",
    )
    return artifact_dir


def make_service(
    tmp_path: Path,
    *,
    run: str = "smoke",
    loader=fake_loader,
    config: dict | None = None,
    normalization: dict | None = None,
) -> InferenceService:
    weights = "smoke.pt" if run == "smoke" else "best.pt"
    artifact_dir = write_artifacts(
        tmp_path,
        run=run,
        config=config,
        normalization=normalization,
    )
    return InferenceService(
        tmp_path,
        artifact_dir,
        run,
        weights,
        sample_loader=loader,
    )


@pytest.fixture
def service(tmp_path: Path) -> InferenceService:
    return make_service(tmp_path)


def test_predict_payload_matches_manual_pipeline(
    service: InferenceService,
    tmp_path: Path,
) -> None:
    assert service.available() is True
    assert service.info() == {
        "mode": "inference",
        "model": "cnn",
        "run": "smoke",
        "available": True,
    }

    payload = service.predict_payload(8)
    assert set(payload) == {
        "ecg_id",
        "model_id",
        "run",
        "labels",
        "p",
        "thresholds",
    }
    assert payload["ecg_id"] == 8
    assert payload["model_id"] == "cnn"
    assert payload["run"] == "smoke"
    assert payload["labels"] == list(CLASSES)
    assert payload["thresholds"] == [0.5, 0.5, 0.5, 0.5, 0.5]
    assert len(payload["p"]) == len(CLASSES)
    assert all(type(value) is float for value in payload["p"])
    assert all(np.isfinite(value) for value in payload["p"])
    assert all(0 <= value <= 1 for value in payload["p"])

    signal = fake_signal(8)
    normalized = train_module.normalize_signals(
        signal[np.newaxis, :, :],
        base_normalization(),
        leads=list(LEADS),
    )
    model = build_model()
    state = torch.load(
        tmp_path / "model" / "smoke.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    expected = train_module.predict_scores(model, torch.from_numpy(normalized))[0]
    np.testing.assert_allclose(payload["p"], expected, rtol=0, atol=1e-7)


def test_predict_normalizes_once_with_full_batch(
    service: InferenceService,
    monkeypatch,
) -> None:
    calls: list[tuple[tuple[int, ...], list[str]]] = []

    def spy(
        signals: np.ndarray,
        normalization: dict,
        *,
        leads: list[str],
    ) -> np.ndarray:
        calls.append((np.asarray(signals).shape, list(leads)))
        return np.asarray(signals, dtype=np.float32)

    monkeypatch.setattr(inference_module, "normalize_signals", spy)
    scores = service.predict(8)
    assert len(scores) == len(CLASSES)
    assert calls == [((1, 12, 1000), LEADS)]


def test_supervision_labels_do_not_affect_scores(
    tmp_path: Path,
) -> None:
    counter = {"value": 0}

    def varying_label_loader(ecg_id: int, *, data_root):
        y = (
            np.zeros(len(CLASSES), dtype=np.int64)
            if counter["value"] % 2 == 0
            else np.ones(len(CLASSES), dtype=np.int64)
        )
        counter["value"] += 1
        return fake_signal(ecg_id), list(LEADS), y

    service = make_service(tmp_path, loader=varying_label_loader)
    first = service.predict(8)
    second = service.predict(8)
    np.testing.assert_array_equal(first, second)


def test_runtime_does_not_read_val_csv(tmp_path: Path) -> None:
    artifact_dir = write_artifacts(tmp_path)
    (artifact_dir / "val.csv").write_text("not a valid prediction table\n", encoding="utf-8")
    service = InferenceService(
        tmp_path,
        artifact_dir,
        "smoke",
        "smoke.pt",
        sample_loader=fake_loader,
    )
    assert service.available() is True
    assert len(service.predict(8)) == len(CLASSES)


@pytest.mark.parametrize("filename", ["config.json", "normalization.json", "smoke.pt"])
def test_missing_artifact_files_report_unavailable(
    tmp_path: Path,
    filename: str,
) -> None:
    artifact_dir = write_artifacts(tmp_path)
    (artifact_dir / filename).unlink()
    service = InferenceService(
        tmp_path,
        artifact_dir,
        "smoke",
        "smoke.pt",
        sample_loader=fake_loader,
    )
    assert service.available() is False
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


@pytest.mark.parametrize("filename", ["config.json", "normalization.json"])
def test_malformed_json_artifacts_report_unavailable(
    tmp_path: Path,
    filename: str,
) -> None:
    artifact_dir = write_artifacts(tmp_path)
    (artifact_dir / filename).write_text("{broken json", encoding="utf-8")
    service = InferenceService(
        tmp_path,
        artifact_dir,
        "smoke",
        "smoke.pt",
        sample_loader=fake_loader,
    )
    assert service.available() is False
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


@pytest.mark.parametrize(
    "case",
    [
        "run",
        "model",
        "labels_missing",
        "labels_short",
        "labels_duplicate",
        "labels_reversed",
        "leads_missing",
        "leads_reversed",
        "leads_duplicate",
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, case: str) -> None:
    config = base_config()
    if case == "run":
        config["run"] = "full"
    elif case == "model":
        config["model"] = "cnn_weighted"
    elif case == "labels_missing":
        config.pop("labels")
    elif case == "labels_short":
        config["labels"] = list(CLASSES)[:-1]
    elif case == "labels_duplicate":
        config["labels"] = ["NORM", "MI", "STTC", "CD", "CD"]
    elif case == "labels_reversed":
        config["labels"] = list(reversed(CLASSES))
    elif case == "leads_missing":
        config.pop("leads")
    elif case == "leads_reversed":
        config["leads"] = list(reversed(LEADS))
    elif case == "leads_duplicate":
        config["leads"] = list(LEADS[:-1]) + ["V5"]
    service = make_service(tmp_path, config=config)
    assert service.available() is False
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


@pytest.mark.parametrize(
    "case",
    ["leads_reversed", "mean_short", "std_missing", "std_below_floor", "std_nan"],
)
def test_bad_normalization_is_rejected(tmp_path: Path, case: str) -> None:
    normalization = base_normalization()
    if case == "leads_reversed":
        normalization["leads"] = list(reversed(LEADS))
    elif case == "mean_short":
        normalization["mean"] = [0.1] * 11
    elif case == "std_missing":
        normalization.pop("std")
    elif case == "std_below_floor":
        normalization["std"][0] = 0.0
    elif case == "std_nan":
        normalization["std"][0] = float("nan")
    service = make_service(tmp_path, normalization=normalization)
    assert service.available() is False
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


@pytest.mark.parametrize("case", ["missing_key", "wrong_shape", "not_state_dict"])
def test_incompatible_state_dict_is_rejected(tmp_path: Path, case: str) -> None:
    artifact_dir = write_artifacts(tmp_path)
    weights_path = artifact_dir / "smoke.pt"
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if case == "missing_key":
        state.pop("classifier.bias")
        torch.save(state, weights_path)
    elif case == "wrong_shape":
        state["classifier.weight"] = torch.zeros((5, 4))
        torch.save(state, weights_path)
    else:
        torch.save(torch.zeros(5), weights_path)
    service = InferenceService(
        tmp_path,
        artifact_dir,
        "smoke",
        "smoke.pt",
        sample_loader=fake_loader,
    )
    assert service.available() is False
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


@pytest.mark.parametrize("case", ["loader_error", "shape", "non_finite", "leads"])
def test_bad_sample_input_is_rejected(tmp_path: Path, case: str) -> None:
    def bad_loader(ecg_id: int, *, data_root):
        signal, leads, y = fake_loader(ecg_id, data_root=data_root)
        if case == "loader_error":
            raise FileNotFoundError(r"C:\private\waveforms\missing.dat")
        if case == "shape":
            return signal[:, :-1], leads, y
        if case == "non_finite":
            signal[0, 0] = np.nan
            return signal, leads, y
        return signal, list(reversed(leads)), y

    service = make_service(tmp_path, loader=bad_loader)
    assert service.available() is True
    with pytest.raises(InferenceInputError):
        service.predict(8)


@pytest.mark.parametrize("case", ["shape", "nan", "range"])
def test_bad_model_output_is_rejected(
    service: InferenceService,
    monkeypatch,
    case: str,
) -> None:
    def bad_predict(model, tensor):
        if case == "shape":
            return np.zeros((1, len(CLASSES) - 1), dtype=np.float32)
        if case == "nan":
            return np.full((1, len(CLASSES)), np.nan, dtype=np.float32)
        return np.full((1, len(CLASSES)), 1.1, dtype=np.float32)

    monkeypatch.setattr(inference_module, "predict_scores", bad_predict)
    with pytest.raises(ModelUnavailableError):
        service.predict(8)


def test_full_run_uses_best_weights(tmp_path: Path) -> None:
    service = make_service(tmp_path, run="full")
    assert service.available() is True
    payload = service.predict_payload(10)
    assert payload["run"] == "full"
    assert len(payload["p"]) == len(CLASSES)


def test_for_run_selects_fixed_directories(tmp_path: Path) -> None:
    smoke = InferenceService.for_run(tmp_path, "smoke", repo_root=tmp_path)
    full = InferenceService.for_run(tmp_path, "full", repo_root=tmp_path)
    assert smoke.artifact_dir == tmp_path / "artifacts" / "day02" / "cnn"
    assert smoke.weights_path.name == "smoke.pt"
    assert full.artifact_dir == tmp_path / "artifacts" / "cnn"
    assert full.weights_path.name == "best.pt"
    assert smoke.info() == {
        "mode": "inference",
        "model": "cnn",
        "run": "smoke",
        "available": False,
    }
    with pytest.raises(ValueError):
        InferenceService.for_run(tmp_path, "unknown", repo_root=tmp_path)


def test_failed_load_is_not_cached(tmp_path: Path) -> None:
    artifact_dir = write_artifacts(tmp_path)
    weights = artifact_dir / "smoke.pt"
    backup = artifact_dir / "smoke.pt.bak"
    weights.rename(backup)
    service = InferenceService(
        tmp_path,
        artifact_dir,
        "smoke",
        "smoke.pt",
        sample_loader=fake_loader,
    )
    assert service.available() is False
    backup.rename(weights)
    assert service.available() is True
    assert len(service.predict(8)) == len(CLASSES)
