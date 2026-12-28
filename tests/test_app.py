"""Day02–Day05 B：本地只读接口、可选推理、验证/测试汇总与静态文件边界的单元测试。

接口测试用人工数组，不依赖本机 PTB-XL 波形；选择规则用小型 CSV
验证复用 src/data.py 的校验与映射。
"""

from __future__ import annotations

import http.client
import hashlib
import json
import math
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from src.data import CLASSES  # noqa: E402
from src.inference import (  # noqa: E402
    InferenceInputError,
    ModelUnavailableError,
)
from src.results import (  # noqa: E402
    FROZEN_DAY04_MANIFEST_SHA256,
    INVALID_MESSAGE,
    MANIFEST_FILE,
    MANIFEST_SHA_KEYS,
    METRICS_FILE,
    MISSING_MESSAGE,
    MODEL_SHA_KEYS,
    TEST_INVALID_MESSAGE,
    TEST_MICRO_COUNT,
    TEST_MISSING_MESSAGE,
    TEST_SAMPLE_COUNT,
    THRESHOLDS_FILE,
)

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_KEYS = {
    "source",
    "ecg_id",
    "fs",
    "unit",
    "leads",
    "signal",
    "labels",
    "y",
}
FAKE_P = [0.08, 0.91, 0.4999, 0.16, 0.07]


@contextmanager
def running_server(
    service: app.SampleService,
    web_dist: Path,
    inference=None,
    metrics_dir: Path | None = None,
    test_metrics_dir: Path | None = None,
):
    server = app.create_server(
        "unused",
        0,
        web_dist=web_dist,
        service=service,
        inference=inference,
        metrics_dir=metrics_dir,
        test_metrics_dir=test_metrics_dir,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def http_get(
    server: app.AppHTTPServer, path: str
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_address[1], timeout=5
    )
    connection.request("GET", path)
    response = connection.getresponse()
    body = response.read()
    headers = {key.lower(): value for key, value in response.getheaders()}
    connection.close()
    return response.status, headers, body


def http_post(
    server: app.AppHTTPServer,
    path: str,
    body: bytes,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_address[1], timeout=5
    )
    connection.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    response_body = response.read()
    headers = {key.lower(): value for key, value in response.getheaders()}
    connection.close()
    return response.status, headers, response_body


def json_post(
    server: app.AppHTTPServer,
    path: str,
    payload: Any = None,
    *,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    body = raw_body if raw_body is not None else json.dumps(payload).encode("utf-8")
    status, _headers, response_body = http_post(server, path, body)
    return status, json.loads(response_body.decode("utf-8"))


def json_response(server: app.AppHTTPServer, path: str) -> tuple[int, dict[str, Any]]:
    status, _headers, body = http_get(server, path)
    return status, json.loads(body.decode("utf-8"))


def fake_sample(ecg_id: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    signal = np.zeros((12, 1000), dtype=np.float32)
    signal[0, 0] = float(ecg_id)
    signal[11, 999] = -0.25
    y = np.array([1, 0, 1, 0, 1], dtype=int) if ecg_id == 1 else np.array(
        [0, 1, 0, 1, 0], dtype=int
    )
    return signal, list(LEADS), y


def fake_service(
    data_root: Path,
    *,
    loader=None,
    id_selector=None,
) -> app.SampleService:
    return app.SampleService(
        data_root,
        sample_loader=loader or (lambda ecg_id, *, data_root: fake_sample(ecg_id)),
        id_selector=id_selector or (lambda root: [2, 1]),
    )


class FakeInference:
    def __init__(
        self,
        *,
        run: str = "smoke",
        available: bool = True,
        error: Exception | None = None,
    ) -> None:
        self.run = run
        self.model_id = "cnn"
        self.available_value = available
        self.error = error
        self.calls = 0

    def available(self) -> bool:
        return self.available_value

    def info(self) -> dict[str, Any]:
        return {
            "mode": "inference",
            "model": self.model_id,
            "run": self.run,
            "available": self.available_value,
        }

    def predict_payload(self, ecg_id: int) -> dict[str, Any]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {
            "ecg_id": int(ecg_id),
            "model_id": self.model_id,
            "run": self.run,
            "labels": list(CLASSES),
            "p": list(FAKE_P),
            "thresholds": [0.5] * len(CLASSES),
        }


@pytest.fixture
def web_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><title>ECG test</title>", encoding="utf-8"
    )
    (dist / "assets" / "app.js").write_text(
        "console.log('ok')", encoding="utf-8"
    )
    return dist


@pytest.fixture
def server(tmp_path: Path, web_dist: Path):
    with running_server(fake_service(tmp_path), web_dist) as value:
        yield value


@pytest.fixture
def inference_server(tmp_path: Path, web_dist: Path):
    with running_server(
        fake_service(tmp_path, id_selector=lambda root: [10, 8]),
        web_dist,
        FakeInference(),
    ) as value:
        yield value


def test_list_and_detail_shapes(server: app.AppHTTPServer) -> None:
    status, data = json_response(server, "/api/samples")
    assert status == 200
    assert data == {"source": "ptbxl", "ids": [1, 2]}

    status, headers, body = http_get(server, "/api/samples/1")
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    detail = json.loads(body.decode("utf-8"))
    assert set(detail) == EXPECTED_KEYS
    assert detail["source"] == "ptbxl"
    assert detail["ecg_id"] == 1
    assert detail["fs"] == 100
    assert detail["unit"] == "mV"
    assert detail["leads"] == LEADS
    assert detail["labels"] == list(CLASSES)
    assert detail["y"] == [1, 0, 1, 0, 1]
    assert len(detail["signal"]) == 12
    assert all(len(row) == 1000 for row in detail["signal"])
    assert all(
        isinstance(value, (int, float)) and math.isfinite(value)
        for row in detail["signal"]
        for value in row
    )
    assert detail["signal"][0][0] == 1.0
    assert detail["signal"][11][999] == -0.25
    assert "patient_id" not in detail
    assert not any(key.startswith("p_") for key in detail)


@pytest.mark.parametrize("path", ["abc", "1.5", "-1", "1/extra"])
def test_invalid_sample_id_returns_400(
    server: app.AppHTTPServer, path: str
) -> None:
    status, data = json_response(server, f"/api/samples/{path}")
    assert status == 400
    assert data["error"]
    assert "/" not in data["error"]


def test_out_of_range_id_returns_404(server: app.AppHTTPServer) -> None:
    status, data = json_response(server, "/api/samples/999999")
    assert status == 404
    assert data["error"]


def test_unknown_api_returns_404(server: app.AppHTTPServer) -> None:
    status, data = json_response(server, "/api/unknown")
    assert status == 404
    assert data["error"]


def test_missing_tables_return_503(tmp_path: Path, web_dist: Path) -> None:
    with running_server(app.SampleService(tmp_path / "empty"), web_dist) as server:
        status, data = json_response(server, "/api/samples")
    assert status == 503
    assert "C:" not in data["error"]
    assert "empty" not in data["error"]


def test_missing_waveform_returns_503_without_local_path(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    def missing_loader(ecg_id: int, *, data_root: Path):
        raise FileNotFoundError(r"C:\private\data\records100\missing.dat")

    service = fake_service(tmp_path, loader=missing_loader)
    with running_server(service, web_dist) as server:
        status, data = json_response(server, "/api/samples/1")
    assert status == 503
    assert "private" not in data["error"]
    assert "C:" not in data["error"]


def test_invalid_signal_shape_returns_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    def bad_loader(ecg_id: int, *, data_root: Path):
        signal, leads, y = fake_sample(ecg_id)
        return signal[:, :-1], leads, y

    service = fake_service(tmp_path, loader=bad_loader)
    with running_server(service, web_dist) as server:
        status, data = json_response(server, "/api/samples/1")
    assert status == 503
    assert data["error"]


@pytest.mark.parametrize(
    "bad_labels",
    [
        [0.8, 1, 0, 0, 0],
        [1.2, 1, 0, 0, 0],
        [-0.1, 1, 0, 0, 0],
        [np.nan, 1, 0, 0, 0],
        [np.inf, 1, 0, 0, 0],
        ["1", "0", "0", "0", "0"],
        [1, 0, 0, 0],
        np.zeros((5, 1)),
    ],
)
def test_invalid_labels_return_503_without_caching(tmp_path, web_dist, bad_labels):
    labels = iter([bad_labels, np.array([0, 1, 0, 0, 1], dtype=np.float32)])

    def loader(ecg_id, *, data_root):
        signal, leads, _ = fake_sample(ecg_id)
        return signal, leads, next(labels)

    with running_server(fake_service(tmp_path, loader=loader), web_dist) as server:
        status, data = json_response(server, "/api/samples/1")
        assert status == 503
        assert set(data) == {"error"}
        status, data = json_response(server, "/api/samples/1")
        assert status == 200
        assert data["y"] == [0, 1, 0, 0, 1]
        assert all(type(value) is int for value in data["y"])


def test_non_finite_signal_returns_503(tmp_path: Path, web_dist: Path) -> None:
    def nan_loader(ecg_id: int, *, data_root: Path):
        signal, leads, y = fake_sample(ecg_id)
        signal[0, 0] = np.nan
        return signal, leads, y

    service = fake_service(tmp_path, loader=nan_loader)
    with running_server(service, web_dist) as server:
        status, data = json_response(server, "/api/samples/1")
    assert status == 503
    assert data["error"]


def test_static_files_only_inside_web_dist(
    server: app.AppHTTPServer,
    tmp_path: Path,
) -> None:
    status, headers, body = http_get(server, "/")
    assert status == 200
    assert headers["content-type"].startswith("text/html")
    assert b"ECG test" in body

    status, headers, body = http_get(server, "/assets/app.js")
    assert status == 200
    assert "javascript" in headers["content-type"]
    assert b"console.log" in body

    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%5csecret.txt"):
        status, _headers, body = http_get(server, path)
        assert status == 404
        assert b"TOP-SECRET" not in body

    status, _headers, body = http_get(server, "/missing.js")
    assert status == 404


def test_server_binds_loopback_only(server: app.AppHTTPServer) -> None:
    assert server.server_address[0] == "127.0.0.1"


def write_selection_tables(root: Path, rows: list[dict[str, Any]]) -> None:
    statements = pd.DataFrame(
        [
            ("NORM", 1, "NORM"),
            ("MI", 1, "MI"),
            ("STTC", 1, "STTC"),
            ("CD", 1, "CD"),
            ("HYP", 1, "HYP"),
            ("SR", 0, None),
        ],
        columns=["code", "diagnostic", "diagnostic_class"],
    ).set_index("code")
    statements.to_csv(root / "scp_statements.csv", index_label="code")
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)


def write_metrics_files(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    labels = list(CLASSES)

    def leaf() -> dict[str, Any]:
        return {
            "tp": 1000,
            "fp": 100,
            "tn": 1000,
            "fn": 46,
            "precision": 0.9,
            "recall": 0.95,
            "f1": 0.92,
            "auroc": 0.93,
            "auprc": 0.82,
        }

    def group() -> dict[str, Any]:
        result = {label: leaf() for label in labels}
        result["macro"] = {
            "precision": 0.9,
            "recall": 0.9,
            "f1": 0.9,
            "auroc": 0.93,
            "auprc": 0.82,
            "valid_ranking_labels": len(labels),
        }
        result["micro"] = {
            "tp": 5000,
            "fp": 500,
            "tn": 5000,
            "fn": 230,
            "precision": 0.9,
            "recall": 0.95,
            "f1": 0.92,
            "auroc": 0.93,
            "auprc": 0.82,
        }
        return result

    metrics = {
        "val": {
            "cnn": {"fixed": group(), "tuned": group()},
            "cnn_weighted": {"fixed": group(), "tuned": group()},
        }
    }
    thresholds = {
        "split": "val",
        "labels": labels,
        "thresholds": {
            "cnn": [0.5, 0.35, 0.6, 0.7, 0.4],
            "cnn_weighted": [0.5, 0.3, 0.55, 0.65, 0.35],
        },
    }
    metrics_bytes = json.dumps(
        metrics,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    thresholds_bytes = json.dumps(
        thresholds,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    (root / METRICS_FILE).write_bytes(metrics_bytes)
    (root / THRESHOLDS_FILE).write_bytes(thresholds_bytes)
    manifest = {
        "split": "val",
        "sample_count": 2146,
        "labels": labels,
        "sha256": {
            METRICS_FILE: hashlib.sha256(metrics_bytes).hexdigest(),
            THRESHOLDS_FILE: hashlib.sha256(thresholds_bytes).hexdigest(),
            **{key: "a" * 64 for key in MODEL_SHA_KEYS},
        },
    }
    (root / MANIFEST_FILE).write_bytes(
        json.dumps(
            manifest,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return metrics, thresholds, manifest


def write_test_metrics_files(
    day04_root: Path,
    test_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    _, thresholds, _ = write_metrics_files(day04_root)
    test_root.mkdir(parents=True, exist_ok=True)
    labels = list(CLASSES)

    def leaf() -> dict[str, Any]:
        return {
            "tp": 1010,
            "fp": 90,
            "tn": 1010,
            "fn": 48,
            "precision": 0.9,
            "recall": 0.95,
            "f1": 0.92,
            "auroc": 0.93,
            "auprc": 0.82,
        }

    def group() -> dict[str, Any]:
        result = {label: leaf() for label in labels}
        result["macro"] = {
            "precision": 0.9,
            "recall": 0.9,
            "f1": 0.9,
            "auroc": 0.93,
            "auprc": 0.82,
            "valid_ranking_labels": len(labels),
        }
        result["micro"] = {
            "tp": 5050,
            "fp": 450,
            "tn": 5050,
            "fn": 240,
            "precision": 0.9,
            "recall": 0.95,
            "f1": 0.92,
            "auroc": 0.93,
            "auprc": 0.82,
        }
        return result

    metrics = {
        "test": {
            "cnn": {"fixed": group(), "tuned": group()},
            "cnn_weighted": {"fixed": group(), "tuned": group()},
        }
    }
    metrics_bytes = json.dumps(
        metrics,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    thresholds_bytes = (day04_root / THRESHOLDS_FILE).read_bytes()
    (test_root / METRICS_FILE).write_bytes(metrics_bytes)
    manifest = {
        "split": "test",
        "sample_count": TEST_SAMPLE_COUNT,
        "labels": labels,
        "freeze_sha256": FROZEN_DAY04_MANIFEST_SHA256,
        "sha256": {
            METRICS_FILE: hashlib.sha256(metrics_bytes).hexdigest(),
            THRESHOLDS_FILE: hashlib.sha256(thresholds_bytes).hexdigest(),
        },
        "inference_sha256": "b" * 64,
    }
    (test_root / MANIFEST_FILE).write_bytes(
        json.dumps(
            manifest,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return metrics, thresholds, manifest


def test_select_locked_ids_uses_training_filter_and_numeric_order(
    tmp_path: Path,
) -> None:
    rows = [
        {"ecg_id": 10, "patient_id": "p10", "strat_fold": 1, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 2, "patient_id": "p2", "strat_fold": 3, "scp_codes": "{'MI': 100.0}", "filename_lr": "x"},
        {"ecg_id": 100, "patient_id": "p100", "strat_fold": 9, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 1, "patient_id": "p1", "strat_fold": 10, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 3, "patient_id": "p3", "strat_fold": 4, "scp_codes": "{'SR': 0.0}", "filename_lr": "x"},
        {"ecg_id": 4, "patient_id": "p4", "strat_fold": 5, "scp_codes": "{'STTC': 0.0}", "filename_lr": "x"},
        {"ecg_id": 5, "patient_id": "p5", "strat_fold": 6, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 12, "patient_id": "p12", "strat_fold": 7, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
    ]
    write_selection_tables(tmp_path, rows)
    assert app.select_locked_sample_ids(tmp_path) == [2, 4]
    assert app.select_locked_sample_ids(tmp_path, count=3) == [2, 4, 5]


def test_select_locked_ids_rejects_shortage(tmp_path: Path) -> None:
    rows = [
        {"ecg_id": 2, "patient_id": "p2", "strat_fold": 3, "scp_codes": "{'MI': 100.0}", "filename_lr": "x"},
    ]
    write_selection_tables(tmp_path, rows)
    with pytest.raises(app.SampleDataError):
        app.select_locked_sample_ids(tmp_path)


def test_model_info_defaults_to_browse(server: app.AppHTTPServer) -> None:
    status, data = json_response(server, "/api/model")
    assert status == 200
    assert data == {
        "mode": "browse",
        "model": "cnn",
        "run": None,
        "available": False,
    }


def test_inference_mode_model_info_list_and_prediction(
    inference_server: app.AppHTTPServer,
) -> None:
    status, info = json_response(inference_server, "/api/model")
    assert status == 200
    assert info == {
        "mode": "inference",
        "model": "cnn",
        "run": "smoke",
        "available": True,
    }

    status, listing = json_response(inference_server, "/api/samples")
    assert status == 200
    assert listing == {"source": "ptbxl", "ids": [8, 10]}

    status, data = json_post(inference_server, "/api/predict", {"ecg_id": 8})
    assert status == 200
    assert set(data) == {
        "ecg_id",
        "model_id",
        "run",
        "labels",
        "p",
        "thresholds",
    }
    assert data == {
        "ecg_id": 8,
        "model_id": "cnn",
        "run": "smoke",
        "labels": list(CLASSES),
        "p": FAKE_P,
        "thresholds": [0.5, 0.5, 0.5, 0.5, 0.5],
    }
    assert "patient_id" not in data
    assert not any(key.startswith("p_") for key in data)


def test_predict_without_model_returns_503(server: app.AppHTTPServer) -> None:
    status, data = json_post(server, "/api/predict", {"ecg_id": 1})
    assert status == 503
    assert data == {"error": "未启用模型推理"}


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{bad",
        b"{}",
        b"[]",
        b'{"ecg_id": "8"}',
        b'{"ecg_id": 8.0}',
        b'{"ecg_id": true}',
        b'{"ecg_id": 8, "extra": 1}',
        b'{"ecg_id": 8, "thresholds": [0.5, 0.5, 0.5, 0.5, 0.5]}',
    ],
)
def test_predict_invalid_request_returns_400(
    inference_server: app.AppHTTPServer,
    raw: bytes,
) -> None:
    status, data = json_post(inference_server, "/api/predict", raw_body=raw)
    assert status == 400
    assert set(data) == {"error"}


@pytest.mark.parametrize("ecg_id", [1, 2, 99, -1])
def test_predict_outside_current_list_returns_404(
    inference_server: app.AppHTTPServer,
    ecg_id: int,
) -> None:
    status, data = json_post(inference_server, "/api/predict", {"ecg_id": ecg_id})
    assert status == 404
    assert data["error"]
    assert "8" not in data["error"]


def test_predict_unavailable_model_returns_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    fake = FakeInference(
        available=False,
        error=ModelUnavailableError(r"C:\private\smoke.pt"),
    )
    service = fake_service(tmp_path, id_selector=lambda root: [10, 8])
    with running_server(service, web_dist, fake) as server:
        status, info = json_response(server, "/api/model")
        assert status == 200
        assert info["available"] is False
        status, data = json_post(server, "/api/predict", {"ecg_id": 8})
        assert status == 503
        assert data == {"error": "模型不可用"}
        assert "private" not in json.dumps(data)


def test_predict_unavailable_sample_returns_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    fake = FakeInference(error=InferenceInputError(r"C:\private\missing.dat"))
    service = fake_service(tmp_path, id_selector=lambda root: [10, 8])
    with running_server(service, web_dist, fake) as server:
        status, data = json_post(server, "/api/predict", {"ecg_id": 8})
    assert status == 503
    assert data == {"error": "真实样本数据暂不可用"}
    assert "private" not in json.dumps(data)


def test_inference_mode_locks_validation_ids(tmp_path: Path, web_dist: Path) -> None:
    rows = [
        {"ecg_id": 1, "patient_id": "p1", "strat_fold": 3, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 8, "patient_id": "p8", "strat_fold": 9, "scp_codes": "{'MI': 100.0}", "filename_lr": "x"},
        {"ecg_id": 10, "patient_id": "p10", "strat_fold": 9, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
        {"ecg_id": 99, "patient_id": "p99", "strat_fold": 10, "scp_codes": "{'NORM': 100.0}", "filename_lr": "x"},
    ]
    write_selection_tables(tmp_path, rows)
    assert app.select_validation_sample_ids(tmp_path) == [8, 10]

    fake = FakeInference()
    server = app.create_server(
        tmp_path,
        0,
        web_dist=web_dist,
        inference=fake,
    )
    try:
        assert server.inference is fake
        assert server.service.list_ids() == [8, 10]
    finally:
        server.server_close()


def test_metrics_returns_complete_validated_bundle(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    metrics_dir = tmp_path / "day04"
    metrics, thresholds, manifest = write_metrics_files(metrics_dir)
    assert set(manifest["sha256"]) == set(MANIFEST_SHA_KEYS)
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=metrics_dir,
    ) as server:
        status, headers, body = http_get(server, "/api/metrics")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert json.loads(body.decode("utf-8")) == {
            "metrics": metrics,
            "thresholds": thresholds,
            "manifest": manifest,
        }

        status, trailing = json_response(server, "/api/metrics/")
        assert status == 200
        assert trailing == {
            "metrics": metrics,
            "thresholds": thresholds,
            "manifest": manifest,
        }
    assert not any((metrics_dir / name).exists() for name in ("cnn", "cnn_weighted"))


def test_metrics_missing_files_returns_503_without_paths(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    metrics_dir = tmp_path / "day04"
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=metrics_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics")
    assert status == 503
    assert data == {"error": MISSING_MESSAGE}
    rendered = json.dumps(data)
    assert str(tmp_path) not in rendered
    assert METRICS_FILE not in rendered


def test_metrics_hash_mismatch_returns_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    metrics_dir = tmp_path / "day04"
    write_metrics_files(metrics_dir)
    (metrics_dir / METRICS_FILE).write_bytes(
        (metrics_dir / METRICS_FILE).read_bytes() + b" "
    )
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=metrics_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics")
    assert status == 503
    assert data == {"error": INVALID_MESSAGE}
    assert str(tmp_path) not in json.dumps(data)


def test_metrics_test_split_returns_test_bundle(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    day04_dir = tmp_path / "day04"
    test_dir = tmp_path / "day05"
    test_metrics, thresholds, manifest = write_test_metrics_files(
        day04_dir,
        test_dir,
    )
    assert manifest["sample_count"] == TEST_SAMPLE_COUNT
    assert manifest["freeze_sha256"] == FROZEN_DAY04_MANIFEST_SHA256
    micro = test_metrics["test"]["cnn"]["fixed"]["micro"]
    assert sum(micro[field] for field in ("tp", "fp", "tn", "fn")) == TEST_MICRO_COUNT
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        status, headers, body = http_get(server, "/api/metrics?split=test")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert json.loads(body.decode("utf-8")) == {
            "metrics": test_metrics,
            "thresholds": thresholds,
            "manifest": manifest,
        }
        status, trailing = json_response(server, "/api/metrics/?split=test")
        assert status == 200
        assert trailing["metrics"] == test_metrics

        status, data = json_response(server, "/api/metrics?split=val")
        assert status == 200
        assert set(data["metrics"]) == {"val"}
        assert data["manifest"]["sample_count"] == 2146

        status, data = json_response(server, "/api/metrics")
        assert status == 200
        assert set(data["metrics"]) == {"val"}
        assert data["manifest"]["split"] == "val"


def test_metrics_unknown_or_invalid_split_returns_400(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    day04_dir = tmp_path / "day04"
    test_dir = tmp_path / "day05"
    write_test_metrics_files(day04_dir, test_dir)
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        for path in (
            "/api/metrics?split=other",
            "/api/metrics?split=",
            "/api/metrics?split=test&split=val",
            "/api/metrics?other=1",
        ):
            status, data = json_response(server, path)
            assert status == 400
            assert data == {"error": "未知的数据集合"}
            assert str(tmp_path) not in json.dumps(data)


def test_metrics_test_missing_returns_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    day04_dir = tmp_path / "day04"
    test_dir = tmp_path / "day05"
    write_test_metrics_files(day04_dir, test_dir)
    (test_dir / METRICS_FILE).unlink()
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics?split=test")
    assert status == 503
    assert data == {"error": TEST_MISSING_MESSAGE}
    rendered = json.dumps(data)
    assert str(tmp_path) not in rendered
    assert str(test_dir) not in rendered


def test_metrics_test_hash_and_manifest_errors_return_503(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    day04_dir = tmp_path / "day04"
    test_dir = tmp_path / "day05"
    write_test_metrics_files(day04_dir, test_dir)
    (test_dir / METRICS_FILE).write_bytes(
        (test_dir / METRICS_FILE).read_bytes() + b" "
    )
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics?split=test")
    assert status == 503
    assert data == {"error": TEST_INVALID_MESSAGE}
    assert str(tmp_path) not in json.dumps(data)

    write_test_metrics_files(day04_dir, test_dir)
    manifest_path = test_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["freeze_sha256"] = "c" * 64
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics?split=test")
    assert status == 503
    assert data == {"error": TEST_INVALID_MESSAGE}


def test_metrics_test_threshold_source_cannot_be_selected_on_test(
    tmp_path: Path,
    web_dist: Path,
) -> None:
    day04_dir = tmp_path / "day04"
    test_dir = tmp_path / "day05"
    write_test_metrics_files(day04_dir, test_dir)
    thresholds_path = day04_dir / THRESHOLDS_FILE
    thresholds = json.loads(thresholds_path.read_text("utf-8"))
    thresholds["split"] = "test"
    thresholds_bytes = json.dumps(
        thresholds,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    thresholds_path.write_bytes(thresholds_bytes)
    manifest_path = test_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["sha256"][THRESHOLDS_FILE] = hashlib.sha256(
        thresholds_bytes
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    with running_server(
        fake_service(tmp_path),
        web_dist,
        metrics_dir=day04_dir,
        test_metrics_dir=test_dir,
    ) as server:
        status, data = json_response(server, "/api/metrics?split=test")
    assert status == 503
    assert data == {"error": TEST_INVALID_MESSAGE}
    assert str(tmp_path) not in json.dumps(data)
