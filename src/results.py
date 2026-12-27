"""Day04 B：读取并严格校验 C 的验证集四组汇总包。

服务只读 artifacts/day04/ 下的 metrics.json、thresholds.json、manifest.json，
不读取逐条预测，不重算门槛，也不需要本机存在模型权重。任一必需文件缺失、
哈希不符、标签/模型/规则错位、计数或数值不合法时，只返回可公开的简短错误。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from src.data import CLASSES

METRICS_FILE = "metrics.json"
THRESHOLDS_FILE = "thresholds.json"
MANIFEST_FILE = "manifest.json"
LABELS = tuple(CLASSES)
MODELS = ("cnn", "cnn_weighted")
RULES = ("fixed", "tuned")
SAMPLE_COUNT = 2146
MICRO_COUNT = SAMPLE_COUNT * len(LABELS)
METRIC_FIELDS = ("auroc", "auprc", "precision", "recall", "f1")
COUNT_FIELDS = ("tp", "fp", "tn", "fn")
MODEL_FILES = (
    "best.pt",
    "config.json",
    "normalization.json",
    "history.csv",
    "val.csv",
)
MODEL_SHA_KEYS = tuple(
    f"{model}/{file}" for model in MODELS for file in MODEL_FILES
)
MANIFEST_SHA_KEYS = (METRICS_FILE, THRESHOLDS_FILE) + MODEL_SHA_KEYS

MISSING_MESSAGE = "验证结果尚未就绪"
INVALID_MESSAGE = "验证结果校验失败"

_HEX64 = re.compile(r"[0-9a-f]{64}")


class MetricsDataError(RuntimeError):
    """验证摘要缺失或不可信；对外只暴露简短固定文案。"""


def _invalid() -> None:
    raise MetricsDataError(INVALID_MESSAGE)


def _reject_json_constant(_value: str) -> None:
    raise ValueError("JSON 不允许 NaN 或 Infinity")


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _require_mapping(value: Any, keys: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        _invalid()
    if keys is not None and set(value) != keys:
        _invalid()
    return value


def _require_labels(value: Any) -> None:
    if not isinstance(value, list) or value != list(LABELS):
        _invalid()


def _require_metric_leaf(
    value: Any,
    *,
    count_total: int | None,
) -> None:
    leaf = _require_mapping(value)
    for field in METRIC_FIELDS:
        if field not in leaf or not _is_number(leaf[field]):
            _invalid()
        if not 0.0 <= float(leaf[field]) <= 1.0:
            _invalid()
    if count_total is not None:
        for field in COUNT_FIELDS:
            count = leaf.get(field)
            if type(count) is not int or count < 0:
                _invalid()
        if sum(leaf[field] for field in COUNT_FIELDS) != count_total:
            _invalid()


class MetricsService:
    """每次请求重新读取三份汇总文件并校验同一份字节快照。"""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir)

    def load(self) -> dict[str, Any]:
        metrics_bytes = self._read(METRICS_FILE)
        thresholds_bytes = self._read(THRESHOLDS_FILE)
        manifest_bytes = self._read(MANIFEST_FILE)
        metrics = self._parse(metrics_bytes)
        thresholds = self._parse(thresholds_bytes)
        manifest = self._parse(manifest_bytes)
        self._validate_manifest(manifest, metrics_bytes, thresholds_bytes)
        self._validate_thresholds(thresholds)
        self._validate_metrics(metrics)
        return {
            "metrics": metrics,
            "thresholds": thresholds,
            "manifest": manifest,
        }

    def _read(self, filename: str) -> bytes:
        try:
            return (self.artifact_dir / filename).read_bytes()
        except OSError as exc:
            raise MetricsDataError(MISSING_MESSAGE) from exc

    def _parse(self, raw: bytes) -> Any:
        try:
            return json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise MetricsDataError(INVALID_MESSAGE) from exc

    def _validate_manifest(
        self,
        manifest_value: Any,
        metrics_bytes: bytes,
        thresholds_bytes: bytes,
    ) -> None:
        manifest = _require_mapping(
            manifest_value,
            {"split", "sample_count", "labels", "sha256"},
        )
        if manifest["split"] != "val":
            _invalid()
        if (
            type(manifest["sample_count"]) is not int
            or manifest["sample_count"] != SAMPLE_COUNT
        ):
            _invalid()
        _require_labels(manifest["labels"])
        digests = _require_mapping(manifest["sha256"], set(MANIFEST_SHA_KEYS))
        for value in digests.values():
            if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
                _invalid()
        if digests[METRICS_FILE] != hashlib.sha256(metrics_bytes).hexdigest():
            _invalid()
        if digests[THRESHOLDS_FILE] != hashlib.sha256(thresholds_bytes).hexdigest():
            _invalid()

    def _validate_thresholds(self, thresholds_value: Any) -> None:
        thresholds = _require_mapping(
            thresholds_value,
            {"split", "labels", "thresholds"},
        )
        if thresholds["split"] != "val":
            _invalid()
        _require_labels(thresholds["labels"])
        models = _require_mapping(thresholds["thresholds"], set(MODELS))
        for model in MODELS:
            values = models[model]
            if not isinstance(values, list) or len(values) != len(LABELS):
                _invalid()
            for value in values:
                if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
                    _invalid()

    def _validate_metrics(self, metrics_value: Any) -> None:
        metrics = _require_mapping(metrics_value, {"val"})
        models = _require_mapping(metrics["val"], set(MODELS))
        for model in MODELS:
            rules = _require_mapping(models[model], set(RULES))
            for rule in RULES:
                group = _require_mapping(
                    rules[rule],
                    set(LABELS) | {"macro", "micro"},
                )
                label_counts: dict[str, int] = {
                    field: 0 for field in COUNT_FIELDS
                }
                for label in LABELS:
                    leaf = _require_mapping(group[label])
                    _require_metric_leaf(leaf, count_total=SAMPLE_COUNT)
                    for field in COUNT_FIELDS:
                        label_counts[field] += leaf[field]
                macro = _require_mapping(group["macro"])
                _require_metric_leaf(macro, count_total=None)
                micro = _require_mapping(group["micro"])
                _require_metric_leaf(micro, count_total=MICRO_COUNT)
                if sum(micro[field] for field in COUNT_FIELDS) != MICRO_COUNT:
                    _invalid()
                if any(micro[field] != label_counts[field] for field in COUNT_FIELDS):
                    _invalid()
