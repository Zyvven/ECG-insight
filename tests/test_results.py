"""Day04 B：验证集汇总包读取、哈希和结构校验的单元测试。"""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.results import (  # noqa: E402
    INVALID_MESSAGE,
    LABELS,
    MANIFEST_FILE,
    MANIFEST_SHA_KEYS,
    METRICS_FILE,
    MICRO_COUNT,
    MISSING_MESSAGE,
    MODEL_SHA_KEYS,
    MetricsDataError,
    MetricsService,
    SAMPLE_COUNT,
    THRESHOLDS_FILE,
)


def make_leaf() -> dict[str, Any]:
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


def make_group() -> dict[str, Any]:
    group = {label: make_leaf() for label in LABELS}
    group["macro"] = {
        "precision": 0.9,
        "recall": 0.9,
        "f1": 0.9,
        "auroc": 0.93,
        "auprc": 0.82,
        "valid_ranking_labels": len(LABELS),
    }
    group["micro"] = {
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
    return group


def make_metrics() -> dict[str, Any]:
    return {
        "val": {
            model: {
                "fixed": make_group(),
                "tuned": make_group(),
            }
            for model in ("cnn", "cnn_weighted")
        }
    }


def make_thresholds() -> dict[str, Any]:
    return {
        "split": "val",
        "labels": list(LABELS),
        "thresholds": {
            "cnn": [0.5, 0.35, 0.6, 0.7, 0.4],
            "cnn_weighted": [0.5, 0.3, 0.55, 0.65, 0.35],
        },
    }


def encode(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=True,
        separators=(",", ":"),
    ).encode("utf-8")


def make_manifest(metrics_bytes: bytes, thresholds_bytes: bytes) -> dict[str, Any]:
    return {
        "split": "val",
        "sample_count": SAMPLE_COUNT,
        "labels": list(LABELS),
        "sha256": {
            METRICS_FILE: hashlib.sha256(metrics_bytes).hexdigest(),
            THRESHOLDS_FILE: hashlib.sha256(thresholds_bytes).hexdigest(),
            **{key: "a" * 64 for key in MODEL_SHA_KEYS},
        },
    }


def write_bundle(
    root: Path,
    *,
    metrics: Any = None,
    thresholds: Any = None,
    manifest: Any = None,
    manifest_mutator=None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    metrics_bytes = encode(make_metrics() if metrics is None else metrics)
    thresholds_bytes = encode(
        make_thresholds() if thresholds is None else thresholds
    )
    (root / METRICS_FILE).write_bytes(metrics_bytes)
    (root / THRESHOLDS_FILE).write_bytes(thresholds_bytes)
    if manifest is None:
        manifest = make_manifest(metrics_bytes, thresholds_bytes)
    if manifest_mutator is not None:
        manifest = manifest_mutator(deepcopy(manifest))
    (root / MANIFEST_FILE).write_bytes(encode(manifest))


def assert_invalid(root: Path) -> None:
    with pytest.raises(MetricsDataError) as excinfo:
        MetricsService(root).load()
    assert str(excinfo.value) == INVALID_MESSAGE
    assert str(root) not in str(excinfo.value)


def test_valid_bundle_loads_without_model_files(tmp_path: Path) -> None:
    write_bundle(tmp_path)
    payload = MetricsService(tmp_path).load()
    assert set(payload) == {"metrics", "thresholds", "manifest"}
    assert payload["metrics"] == make_metrics()
    assert payload["thresholds"] == make_thresholds()
    assert payload["manifest"]["sample_count"] == SAMPLE_COUNT
    assert set(payload["manifest"]["sha256"]) == set(MANIFEST_SHA_KEYS)
    assert not any((tmp_path / model).exists() for model in ("cnn", "cnn_weighted"))
    assert payload["metrics"]["val"]["cnn"]["fixed"]["macro"][
        "valid_ranking_labels"
    ] == len(LABELS)


@pytest.mark.parametrize("filename", [METRICS_FILE, THRESHOLDS_FILE, MANIFEST_FILE])
def test_missing_file_reports_not_ready(tmp_path: Path, filename: str) -> None:
    write_bundle(tmp_path)
    (tmp_path / filename).unlink()
    with pytest.raises(MetricsDataError) as excinfo:
        MetricsService(tmp_path).load()
    assert str(excinfo.value) == MISSING_MESSAGE
    assert str(tmp_path) not in str(excinfo.value)


@pytest.mark.parametrize("filename", [METRICS_FILE, THRESHOLDS_FILE, MANIFEST_FILE])
def test_invalid_json_is_rejected(tmp_path: Path, filename: str) -> None:
    write_bundle(tmp_path)
    (tmp_path / filename).write_bytes(b"{bad")
    assert_invalid(tmp_path)


def test_json_nan_constant_is_rejected(tmp_path: Path) -> None:
    write_bundle(tmp_path)
    (tmp_path / MANIFEST_FILE).write_bytes(
        b'{"split":"val","sample_count":NaN,"labels":[],"sha256":{}}'
    )
    assert_invalid(tmp_path)


def test_file_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    write_bundle(tmp_path)
    (tmp_path / METRICS_FILE).write_bytes(
        (tmp_path / METRICS_FILE).read_bytes() + b" "
    )
    assert_invalid(tmp_path)


def test_manifest_hash_format_and_keys(tmp_path: Path) -> None:
    write_bundle(
        tmp_path,
        manifest_mutator=lambda manifest: {
            **manifest,
            "sha256": {
                **manifest["sha256"],
                "cnn/best.pt": "A" * 64,
            },
        },
    )
    assert_invalid(tmp_path)

    write_bundle(
        tmp_path,
        manifest_mutator=lambda manifest: {
            **manifest,
            "sha256": {
                key: value
                for key, value in manifest["sha256"].items()
                if key != "cnn_weighted/val.csv"
            },
        },
    )
    assert_invalid(tmp_path)


def test_manifest_labels_and_sample_count_are_checked(tmp_path: Path) -> None:
    write_bundle(
        tmp_path,
        manifest_mutator=lambda manifest: {
            **manifest,
            "labels": list(reversed(manifest["labels"])),
        },
    )
    assert_invalid(tmp_path)

    write_bundle(
        tmp_path,
        manifest_mutator=lambda manifest: {
            **manifest,
            "sample_count": SAMPLE_COUNT + 1,
        },
    )
    assert_invalid(tmp_path)


def test_metrics_model_and_rule_sets_must_match(tmp_path: Path) -> None:
    metrics = make_metrics()
    del metrics["val"]["cnn_weighted"]
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["extra"] = make_group()
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    write_bundle(
        tmp_path,
        manifest_mutator=lambda manifest: {
            **manifest,
            "split": "test",
        },
    )
    assert_invalid(tmp_path)


def test_metrics_labels_are_exactly_ordered(tmp_path: Path) -> None:
    metrics = make_metrics()
    group = metrics["val"]["cnn"]["fixed"]
    del group["NORM"]
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    group = metrics["val"]["cnn"]["fixed"]
    group["OTHER"] = make_leaf()
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)


def test_metric_values_and_counts_are_valid(tmp_path: Path) -> None:
    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["NORM"]["auroc"] = 1.1
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["macro"]["f1"] = "0.9"
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["NORM"]["fp"] = 100.0
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["NORM"]["fn"] -= 1
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)


def test_micro_counts_must_sum_and_match_labels(tmp_path: Path) -> None:
    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["micro"]["tp"] -= 1
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)

    metrics = make_metrics()
    leaf = metrics["val"]["cnn"]["fixed"]["NORM"]
    leaf["tp"] -= 1
    leaf["fp"] += 1
    write_bundle(tmp_path, metrics=metrics)
    assert_invalid(tmp_path)


def test_thresholds_models_labels_and_values_are_valid(tmp_path: Path) -> None:
    thresholds = make_thresholds()
    thresholds["labels"] = list(reversed(LABELS))
    write_bundle(tmp_path, thresholds=thresholds)
    assert_invalid(tmp_path)

    thresholds = make_thresholds()
    thresholds["thresholds"]["cnn"] = [0.5, 0.35, 0.6, 0.7]
    write_bundle(tmp_path, thresholds=thresholds)
    assert_invalid(tmp_path)

    thresholds = make_thresholds()
    thresholds["thresholds"]["cnn"][0] = 1.1
    write_bundle(tmp_path, thresholds=thresholds)
    assert_invalid(tmp_path)

    thresholds = make_thresholds()
    del thresholds["thresholds"]["cnn_weighted"]
    write_bundle(tmp_path, thresholds=thresholds)
    assert_invalid(tmp_path)


def test_extra_leaf_fields_are_preserved_and_reload_is_not_cached(tmp_path: Path) -> None:
    metrics = make_metrics()
    metrics["val"]["cnn"]["fixed"]["NORM"]["note"] = "preserved"
    write_bundle(tmp_path, metrics=metrics)
    first = MetricsService(tmp_path).load()
    assert first["metrics"]["val"]["cnn"]["fixed"]["NORM"]["note"] == "preserved"

    thresholds = make_thresholds()
    thresholds["thresholds"]["cnn"][0] = 0.45
    write_bundle(tmp_path, metrics=metrics, thresholds=thresholds)
    second = MetricsService(tmp_path).load()
    assert second["metrics"] == first["metrics"]
    assert second["thresholds"]["thresholds"]["cnn"][0] == 0.45
    assert (
        second["manifest"]["sha256"][METRICS_FILE]
        == first["manifest"]["sha256"][METRICS_FILE]
    )
    assert (
        second["manifest"]["sha256"][THRESHOLDS_FILE]
        != first["manifest"]["sha256"][THRESHOLDS_FILE]
    )
