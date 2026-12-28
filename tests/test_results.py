"""Day04/05 B：验证集与正式测试集汇总包读取、哈希和结构校验的单元测试。"""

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
    FROZEN_DAY04_MANIFEST_SHA256,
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
    TEST_INVALID_MESSAGE,
    TEST_MICRO_COUNT,
    TEST_MISSING_MESSAGE,
    TEST_SAMPLE_COUNT,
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


def make_test_leaf() -> dict[str, Any]:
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


def make_test_group() -> dict[str, Any]:
    group = {label: make_test_leaf() for label in LABELS}
    group["macro"] = {
        "precision": 0.9,
        "recall": 0.9,
        "f1": 0.9,
        "auroc": 0.93,
        "auprc": 0.82,
        "valid_ranking_labels": len(LABELS),
    }
    group["micro"] = {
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
    return group


def make_test_metrics() -> dict[str, Any]:
    return {
        "test": {
            model: {
                "fixed": make_test_group(),
                "tuned": make_test_group(),
            }
            for model in ("cnn", "cnn_weighted")
        }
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


def make_test_manifest(
    metrics_bytes: bytes,
    thresholds_bytes: bytes,
) -> dict[str, Any]:
    return {
        "split": "test",
        "sample_count": TEST_SAMPLE_COUNT,
        "labels": list(LABELS),
        "freeze_sha256": FROZEN_DAY04_MANIFEST_SHA256,
        "sha256": {
            METRICS_FILE: hashlib.sha256(metrics_bytes).hexdigest(),
            THRESHOLDS_FILE: hashlib.sha256(thresholds_bytes).hexdigest(),
        },
        "inference_sha256": "b" * 64,
    }


def write_test_bundle(
    day04_root: Path,
    test_root: Path,
    *,
    metrics: Any = None,
    thresholds: Any = None,
    manifest_mutator=None,
) -> None:
    day04_root.mkdir(parents=True, exist_ok=True)
    test_root.mkdir(parents=True, exist_ok=True)
    metrics_bytes = encode(make_test_metrics() if metrics is None else metrics)
    thresholds_bytes = encode(
        make_thresholds() if thresholds is None else thresholds
    )
    (day04_root / THRESHOLDS_FILE).write_bytes(thresholds_bytes)
    (test_root / METRICS_FILE).write_bytes(metrics_bytes)
    manifest = make_test_manifest(metrics_bytes, thresholds_bytes)
    if manifest_mutator is not None:
        manifest = manifest_mutator(deepcopy(manifest))
    (test_root / MANIFEST_FILE).write_bytes(encode(manifest))


def assert_invalid(root: Path) -> None:
    with pytest.raises(MetricsDataError) as excinfo:
        MetricsService(root).load()
    assert str(excinfo.value) == INVALID_MESSAGE
    assert str(root) not in str(excinfo.value)


def assert_test_invalid(day04_root: Path, test_root: Path) -> None:
    with pytest.raises(MetricsDataError) as excinfo:
        MetricsService(day04_root, test_dir=test_root).load("test")
    assert str(excinfo.value) == TEST_INVALID_MESSAGE
    assert str(day04_root) not in str(excinfo.value)
    assert str(test_root) not in str(excinfo.value)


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


def test_valid_test_bundle_loads_with_test_counts(tmp_path: Path) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"
    write_test_bundle(day04_root, test_root)
    service = MetricsService(day04_root, test_dir=test_root)
    payload = service.load("test")
    assert set(payload) == {"metrics", "thresholds", "manifest"}
    assert payload["metrics"] == make_test_metrics()
    assert set(payload["metrics"]) == {"test"}
    assert payload["thresholds"] == make_thresholds()
    manifest = payload["manifest"]
    assert manifest["split"] == "test"
    assert manifest["sample_count"] == TEST_SAMPLE_COUNT
    assert manifest["freeze_sha256"] == FROZEN_DAY04_MANIFEST_SHA256
    assert set(manifest["sha256"]) == {METRICS_FILE, THRESHOLDS_FILE}
    assert manifest["inference_sha256"] == "b" * 64
    assert (
        sum(
            payload["metrics"]["test"]["cnn"]["fixed"]["micro"][field]
            for field in ("tp", "fp", "tn", "fn")
        )
        == TEST_MICRO_COUNT
    )
    assert not any((test_root / model).exists() for model in ("cnn", "cnn_weighted"))


def test_validation_and_test_bundles_stay_separate(tmp_path: Path) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"
    write_test_bundle(day04_root, test_root)
    write_bundle(day04_root)
    service = MetricsService(day04_root, test_dir=test_root)
    assert service.load() == {
        "metrics": make_metrics(),
        "thresholds": make_thresholds(),
        "manifest": json.loads((day04_root / MANIFEST_FILE).read_text("utf-8")),
    }
    assert service.load("val")["metrics"] == make_metrics()
    assert service.load("test")["metrics"] == make_test_metrics()
    assert service.load("test")["manifest"]["sample_count"] == TEST_SAMPLE_COUNT
    with pytest.raises(ValueError):
        service.load("other")


@pytest.mark.parametrize(
    "missing",
    [METRICS_FILE, MANIFEST_FILE, THRESHOLDS_FILE],
)
def test_test_missing_file_reports_test_not_ready(
    tmp_path: Path,
    missing: str,
) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"
    write_test_bundle(day04_root, test_root)
    if missing == THRESHOLDS_FILE:
        (day04_root / missing).unlink()
    else:
        (test_root / missing).unlink()
    with pytest.raises(MetricsDataError) as excinfo:
        MetricsService(day04_root, test_dir=test_root).load("test")
    assert str(excinfo.value) == TEST_MISSING_MESSAGE
    assert str(day04_root) not in str(excinfo.value)
    assert str(test_root) not in str(excinfo.value)


@pytest.mark.parametrize(
    "target",
    [METRICS_FILE, MANIFEST_FILE, THRESHOLDS_FILE],
)
def test_test_invalid_json_is_rejected(tmp_path: Path, target: str) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"
    write_test_bundle(day04_root, test_root)
    if target == THRESHOLDS_FILE:
        (day04_root / target).write_bytes(b"{bad")
    else:
        (test_root / target).write_bytes(b"{bad")
    assert_test_invalid(day04_root, test_root)


def test_test_manifest_fixed_freeze_hash_and_fields_are_checked(
    tmp_path: Path,
) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "freeze_sha256": "c" * 64,
        },
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "inference_sha256": "C" * 64,
        },
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "split": "val",
        },
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "sample_count": SAMPLE_COUNT,
        },
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "sha256": {
                **manifest["sha256"],
                "cnn/best.pt": "a" * 64,
            },
        },
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(
        day04_root,
        test_root,
        manifest_mutator=lambda manifest: {
            **manifest,
            "extra": "not allowed",
        },
    )
    assert_test_invalid(day04_root, test_root)


def test_test_manifest_hashes_metrics_and_thresholds(tmp_path: Path) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"
    write_test_bundle(day04_root, test_root)
    (test_root / METRICS_FILE).write_bytes(
        (test_root / METRICS_FILE).read_bytes() + b" "
    )
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(day04_root, test_root)
    (day04_root / THRESHOLDS_FILE).write_bytes(
        (day04_root / THRESHOLDS_FILE).read_bytes() + b" "
    )
    assert_test_invalid(day04_root, test_root)


def test_test_metrics_require_test_split_and_counts(tmp_path: Path) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"

    write_test_bundle(day04_root, test_root, metrics={"val": make_test_metrics()["test"]})
    assert_test_invalid(day04_root, test_root)

    write_test_bundle(day04_root, test_root, metrics=make_metrics())
    assert_test_invalid(day04_root, test_root)

    metrics = make_test_metrics()
    metrics["test"]["cnn"]["fixed"]["NORM"]["fn"] -= 1
    write_test_bundle(day04_root, test_root, metrics=metrics)
    assert_test_invalid(day04_root, test_root)

    metrics = make_test_metrics()
    metrics["test"]["cnn"]["fixed"]["micro"]["tp"] -= 1
    write_test_bundle(day04_root, test_root, metrics=metrics)
    assert_test_invalid(day04_root, test_root)

    metrics = make_test_metrics()
    group = metrics["test"]["cnn"]["fixed"]
    leaf = group["NORM"]
    leaf["tp"] -= 1
    leaf["fp"] += 1
    write_test_bundle(day04_root, test_root, metrics=metrics)
    assert_test_invalid(day04_root, test_root)


def test_test_thresholds_must_stay_validation_sourced(tmp_path: Path) -> None:
    day04_root = tmp_path / "day04"
    test_root = tmp_path / "day05"

    thresholds = make_thresholds()
    thresholds["split"] = "test"
    write_test_bundle(day04_root, test_root, thresholds=thresholds)
    assert_test_invalid(day04_root, test_root)

    thresholds = make_thresholds()
    thresholds["labels"] = list(reversed(LABELS))
    write_test_bundle(day04_root, test_root, thresholds=thresholds)
    assert_test_invalid(day04_root, test_root)

    thresholds = make_thresholds()
    del thresholds["thresholds"]["cnn_weighted"]
    write_test_bundle(day04_root, test_root, thresholds=thresholds)
    assert_test_invalid(day04_root, test_root)

    thresholds = make_thresholds()
    thresholds["thresholds"]["cnn"][0] = 1.1
    write_test_bundle(day04_root, test_root, thresholds=thresholds)
    assert_test_invalid(day04_root, test_root)
