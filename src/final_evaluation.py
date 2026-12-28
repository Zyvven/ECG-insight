"""Day05 C：正式测试集（fold 10）固定门槛评分与冻结输入核对。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from src.evaluation import (
    FIXED_THRESHOLD,
    FULL_VAL_COUNT,
    align_predictions,
    build_full_reference,
    sha256_file,
)
from src.metrics import LABELS, score_labels

TEST_FOLD = 10
TEST_SAMPLE_COUNT = 2158
TEST_JUDGMENTS = TEST_SAMPLE_COUNT * len(LABELS)
MODEL_NAMES: tuple[str, ...] = ("cnn", "cnn_weighted")
MODEL_FILES: tuple[str, ...] = (
    "best.pt",
    "config.json",
    "normalization.json",
    "history.csv",
    "val.csv",
)
EXPECTED_FREEZE_MANIFEST_SHA256 = (
    "d0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7"
)
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("A1", "cnn", "fixed"),
    ("A2", "cnn", "tuned"),
    ("B1", "cnn_weighted", "fixed"),
    ("B2", "cnn_weighted", "tuned"),
)


def _json_text(payload) -> str:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _written_bytes(text: str) -> bytes:
    """匹配 Path.write_text(text, encoding='utf-8') 的换行落盘。"""
    return text.replace("\n", os.linesep).encode("utf-8")


def _written_sha256(text: str) -> str:
    return hashlib.sha256(_written_bytes(text)).hexdigest()


def _read_json(path: Path, label: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}不是有效的 UTF-8：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label}不是有效 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}必须是 JSON 对象：{path}")
    return payload


def _require_sha256(value, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(f"{name} 必须是 64 位十六进制 SHA256")
    return value.lower()


def _require_exact_keys(obj, expected, name: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{name} 必须是 JSON 对象")
    expected_set = set(expected)
    actual_set = set(obj.keys())
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        detail = []
        if missing:
            detail.append("缺少 " + ", ".join(missing))
        if extra:
            detail.append("多出 " + ", ".join(extra))
        raise ValueError(f"{name} 字段不符：" + "；".join(detail))


def validate_day04_freeze(
    artifacts_root="artifacts", *, expected_manifest_sha256=None
) -> dict:
    """核对 Day04 固定冻结清单哈希、12 项文件、阈值与 metrics。"""
    expected = (
        EXPECTED_FREEZE_MANIFEST_SHA256
        if expected_manifest_sha256 is None
        else expected_manifest_sha256
    )
    expected = _require_sha256(expected, "expected_freeze_sha256")
    artifacts_root = Path(artifacts_root)
    day04_dir = artifacts_root / "day04"
    manifest_path = day04_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 Day04 冻结清单：{manifest_path}")
    actual_manifest_sha = sha256_file(manifest_path)
    if actual_manifest_sha != expected:
        raise ValueError(
            "Day04 冻结清单 SHA256 不符："
            f"期望 {expected}，实际 {actual_manifest_sha}"
        )
    manifest = _read_json(manifest_path, "Day04 manifest.json")
    _require_exact_keys(
        manifest,
        ("split", "sample_count", "labels", "sha256"),
        "Day04 manifest.json",
    )
    if manifest["split"] != "val":
        raise ValueError("Day04 manifest.json 的 split 应为 val")
    if (
        isinstance(manifest["sample_count"], bool)
        or not isinstance(manifest["sample_count"], int)
        or manifest["sample_count"] != FULL_VAL_COUNT
    ):
        raise ValueError(
            f"Day04 manifest.json 的 sample_count 应为 {FULL_VAL_COUNT}"
        )
    if manifest["labels"] != list(LABELS):
        raise ValueError("Day04 manifest.json 的 labels 顺序不符")

    expected_keys = ["metrics.json", "thresholds.json"] + [
        f"{model_name}/{file_name}"
        for model_name in MODEL_NAMES
        for file_name in MODEL_FILES
    ]
    sha_map = manifest["sha256"]
    _require_exact_keys(sha_map, expected_keys, "Day04 manifest.json 的 sha256")
    file_hashes: dict[str, str] = {}
    for key in expected_keys:
        expected_digest = _require_sha256(
            sha_map[key], f"Day04 manifest.json 的 sha256[{key}]"
        )
        path = (
            day04_dir / key
            if key in ("metrics.json", "thresholds.json")
            else artifacts_root / key
        )
        if not path.is_file():
            raise FileNotFoundError(f"缺少 Day04 冻结文件：{path}")
        actual_digest = sha256_file(path)
        if actual_digest != expected_digest:
            raise ValueError(
                f"Day04 冻结文件哈希不符：{key}（期望 {expected_digest}，"
                f"实际 {actual_digest}）"
            )
        file_hashes[key] = actual_digest

    thresholds_payload = _read_json(
        day04_dir / "thresholds.json", "Day04 thresholds.json"
    )
    _require_exact_keys(
        thresholds_payload,
        ("split", "labels", "thresholds"),
        "Day04 thresholds.json",
    )
    if thresholds_payload["split"] != "val":
        raise ValueError("Day04 thresholds.json 的 split 应为 val")
    if thresholds_payload["labels"] != list(LABELS):
        raise ValueError("Day04 thresholds.json 的 labels 顺序不符")
    thresholds_map = thresholds_payload["thresholds"]
    _require_exact_keys(
        thresholds_map, MODEL_NAMES, "Day04 thresholds.json 的 thresholds"
    )
    thresholds: dict[str, list[float]] = {}
    for model_name in MODEL_NAMES:
        values = thresholds_map[model_name]
        if not isinstance(values, list) or len(values) != len(LABELS):
            raise ValueError(
                f"Day04 thresholds.json 的 {model_name} 门槛应为五元素数组"
            )
        normalized: list[float] = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Day04 thresholds.json 的 {model_name}[{index}] 必须是数值"
                )
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError(
                    f"Day04 thresholds.json 的 {model_name}[{index}] 应在 [0,1] 内"
                )
            normalized.append(number)
        thresholds[model_name] = normalized

    metrics_payload = _read_json(day04_dir / "metrics.json", "Day04 metrics.json")
    if "val" not in metrics_payload:
        raise ValueError("Day04 metrics.json 缺少 val 结果")
    return {
        "manifest": manifest,
        "manifest_sha256": actual_manifest_sha,
        "manifest_path": manifest_path,
        "thresholds": thresholds,
        "thresholds_payload": thresholds_payload,
        "thresholds_sha256": file_hashes["thresholds.json"],
        "metrics_sha256": file_hashes["metrics.json"],
        "file_hashes": file_hashes,
    }


def validate_inference_inputs(artifacts_root, freeze: dict) -> dict:
    """核对 A 的 inference.json 与两张测试预测表的哈希和模型对应。"""
    artifacts_root = Path(artifacts_root)
    inference_dir = artifacts_root / "day05" / "inference"
    info_path = inference_dir / "inference.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"缺少测试推理清单：{info_path}")
    info = _read_json(info_path, "Day05 inference.json")
    required = (
        "split",
        "sample_count",
        "labels",
        "freeze_sha256",
        "sha256",
        "model_sha256",
    )
    missing = [key for key in required if key not in info]
    if missing:
        raise ValueError("inference.json 缺少字段：" + ", ".join(missing))
    if info["split"] != "test":
        raise ValueError(f"inference.json 的 split 应为 test，实际为 {info['split']!r}")
    if (
        isinstance(info["sample_count"], bool)
        or not isinstance(info["sample_count"], int)
        or info["sample_count"] != TEST_SAMPLE_COUNT
    ):
        raise ValueError(
            f"inference.json 的 sample_count 应为 {TEST_SAMPLE_COUNT}"
        )
    if info["labels"] != list(LABELS):
        raise ValueError("inference.json 的 labels 顺序不符")
    freeze_value = _require_sha256(
        info["freeze_sha256"], "inference.json 的 freeze_sha256"
    )
    if freeze_value != freeze["manifest_sha256"]:
        raise ValueError(
            "inference.json 的 freeze_sha256 与当前 Day04 冻结清单不一致"
        )

    sha_map = info["sha256"]
    csv_names = {"cnn": "cnn.csv", "cnn_weighted": "cnn_weighted.csv"}
    _require_exact_keys(sha_map, set(csv_names.values()), "inference.json 的 sha256")
    csv_paths: dict[str, Path] = {}
    csv_hashes: dict[str, str] = {}
    for model_name in MODEL_NAMES:
        csv_name = csv_names[model_name]
        path = inference_dir / csv_name
        if not path.is_file():
            raise FileNotFoundError(f"缺少测试预测表：{path}")
        expected = _require_sha256(
            sha_map[csv_name], f"inference.json 的 sha256[{csv_name}]"
        )
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"测试预测表哈希不符：{csv_name}（期望 {expected}，实际 {actual}）"
            )
        csv_paths[model_name] = path
        csv_hashes[csv_name] = actual

    model_hashes = info["model_sha256"]
    _require_exact_keys(
        model_hashes, set(MODEL_NAMES), "inference.json 的 model_sha256"
    )
    for model_name in MODEL_NAMES:
        expected = _require_sha256(
            model_hashes[model_name],
            f"inference.json 的 model_sha256[{model_name}]",
        )
        frozen_hash = freeze["file_hashes"][f"{model_name}/best.pt"]
        if expected != frozen_hash:
            raise ValueError(
                f"inference.json 的 {model_name} 权重哈希与 Day04 冻结清单不一致"
            )
    return {
        "info": info,
        "info_path": info_path,
        "inference_json_sha256": sha256_file(info_path),
        "csv_paths": csv_paths,
        "csv_hashes": csv_hashes,
    }


def _data_file_hashes(data_root) -> dict[str, str]:
    root = Path(data_root)
    hashes = {}
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少数据文件：{path}")
        hashes[name] = sha256_file(path)
    return hashes


def build_test_reference(data_root="data") -> tuple[list[int], np.ndarray]:
    """从官方两张表独立取得 fold 10 的全部 2,158 条有效测试参考。"""
    ids, y = build_full_reference(
        data_root, fold=TEST_FOLD, expected_count=TEST_SAMPLE_COUNT
    )
    if len(ids) != TEST_SAMPLE_COUNT:
        raise ValueError(
            f"测试集有效记录应为 {TEST_SAMPLE_COUNT} 条，实际 {len(ids)} 条"
        )
    return ids, y


def _validate_rule_result(result: dict, samples: int, model_name: str, rule: str) -> None:
    for label in LABELS:
        entry = result[label]
        total = entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"]
        if total != samples:
            raise ValueError(
                f"{model_name}/{rule} 的 {label} 四格计数之和不等于 {samples}"
            )
    micro = result["micro"]
    total = micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"]
    if total != samples * len(LABELS):
        raise ValueError(
            f"{model_name}/{rule} 的 micro 四格计数之和不等于 "
            f"{samples * len(LABELS)}"
        )
    for key in ("tp", "fp", "tn", "fn"):
        class_sum = sum(result[label][key] for label in LABELS)
        if class_sum != micro[key]:
            raise ValueError(
                f"{model_name}/{rule} 的 micro {key} 与五类对应计数之和不一致"
            )


def _validate_metric_invariants(
    fixed: dict, tuned: dict, samples: int, model_name: str
) -> None:
    _validate_rule_result(fixed, samples, model_name, "fixed")
    _validate_rule_result(tuned, samples, model_name, "tuned")
    for key in (*LABELS, "macro", "micro"):
        for metric in ("auroc", "auprc"):
            if fixed[key][metric] != tuned[key][metric]:
                raise ValueError(
                    f"{model_name} 切换门槛后 {key}.{metric} 不应改变"
                )


def evaluate_test_predictions(
    data_root="data", artifacts_root="artifacts", *, expected_manifest_sha256=None
) -> dict:
    """核对冻结包与 A 的测试预测表，按冻结门槛计算四组成绩。"""
    expected = (
        EXPECTED_FREEZE_MANIFEST_SHA256
        if expected_manifest_sha256 is None
        else expected_manifest_sha256
    )
    artifacts_root = Path(artifacts_root)
    data_root = Path(data_root)
    freeze = validate_day04_freeze(
        artifacts_root, expected_manifest_sha256=expected
    )
    inference = validate_inference_inputs(artifacts_root, freeze)
    data_hashes_start = _data_file_hashes(data_root)
    reference_ids, reference_y = build_test_reference(data_root)
    if len(reference_ids) != TEST_SAMPLE_COUNT:
        raise ValueError(
            f"测试集有效记录应为 {TEST_SAMPLE_COUNT} 条，实际 {len(reference_ids)} 条"
        )

    results: dict[str, dict] = {}
    fixed_thresholds = np.full(len(LABELS), FIXED_THRESHOLD, dtype=float)
    for model_name in MODEL_NAMES:
        _, aligned_y, scores = align_predictions(
            inference["csv_paths"][model_name], reference_ids, reference_y
        )
        tuned_thresholds = np.asarray(
            freeze["thresholds"][model_name], dtype=float
        )
        fixed = score_labels(aligned_y, scores, fixed_thresholds)
        tuned = score_labels(aligned_y, scores, tuned_thresholds)
        _validate_metric_invariants(
            fixed, tuned, len(reference_ids), model_name
        )
        results[model_name] = {"fixed": fixed, "tuned": tuned}

    freeze_after = validate_day04_freeze(
        artifacts_root, expected_manifest_sha256=expected
    )
    inference_after = validate_inference_inputs(artifacts_root, freeze_after)
    data_hashes_end = _data_file_hashes(data_root)
    changed = []
    if freeze_after["manifest_sha256"] != freeze["manifest_sha256"]:
        changed.append("day04/manifest.json")
    for key, digest in freeze["file_hashes"].items():
        if freeze_after["file_hashes"][key] != digest:
            changed.append(key)
    if inference_after["inference_json_sha256"] != inference["inference_json_sha256"]:
        changed.append("day05/inference/inference.json")
    if inference_after["csv_hashes"] != inference["csv_hashes"]:
        changed.extend(
            sorted(
                key
                for key in set(inference_after["csv_hashes"])
                | set(inference["csv_hashes"])
                if inference_after["csv_hashes"].get(key)
                != inference["csv_hashes"].get(key)
            )
        )
    if data_hashes_end != data_hashes_start:
        changed.extend(
            sorted(
                key
                for key in set(data_hashes_end) | set(data_hashes_start)
                if data_hashes_end.get(key) != data_hashes_start.get(key)
            )
        )
    if changed:
        raise ValueError("输入文件在核对期间发生变化：" + ", ".join(changed))

    return {
        "metrics": {"test": results},
        "thresholds": freeze["thresholds"],
        "thresholds_payload": freeze["thresholds_payload"],
        "freeze_sha256": freeze["manifest_sha256"],
        "thresholds_sha256": freeze["thresholds_sha256"],
        "metrics_validation_sha256": freeze["metrics_sha256"],
        "inference_sha256": inference_after["inference_json_sha256"],
        "sample_count": len(reference_ids),
        "file_hashes": {
            **freeze["file_hashes"],
            "day05/inference/inference.json": inference_after[
                "inference_json_sha256"
            ],
            **{
                f"day05/inference/{name}": digest
                for name, digest in inference_after["csv_hashes"].items()
            },
            **{
                f"data/{name}": digest
                for name, digest in data_hashes_end.items()
            },
        },
    }


def _fmt_metric(value) -> str:
    if value is None:
        return "null"
    return f"{float(value):.6f}"


def render_test_comparison(metrics: dict, thresholds: dict, meta: dict) -> str:
    """生成正式测试四组汇总、四行摘要与每组七行完整表。"""
    samples = int(meta["sample_count"])
    lines = [
        "# 正式测试四组成绩 · fold 10 · 固定 0.50 与冻结验证集门槛",
        "",
        f"仅使用测试集 fold 10 的 {samples:,} 条有效记录，四组各 "
        f"{samples * len(LABELS):,} 个标签判断。门槛取自 Day04 验证集冻结清单，"
        "未在测试集上重新选择；测试成绩如实报告，不据此修改规则或重报。",
        "",
        "## 四组摘要（一行一组）",
        "",
        "| 组别 | 模型 | 规则 | FN（全部标签） | FP（全部标签） | Macro-F1 | Macro-Recall | Micro-F1 | Micro-Recall |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for code, model_name, rule in GROUPS:
        result = metrics["test"][model_name][rule]
        lines.append(
            f"| {code} | {model_name} | {rule} | {result['micro']['fn']} | "
            f"{result['micro']['fp']} | {_fmt_metric(result['macro']['f1'])} | "
            f"{_fmt_metric(result['macro']['recall'])} | "
            f"{_fmt_metric(result['micro']['f1'])} | "
            f"{_fmt_metric(result['micro']['recall'])} |"
        )
    lines.extend(
        [
            "",
            "## 冻结门槛",
            "",
            "fixed 一律为 0.50；tuned 来自 Day04 冻结的 `thresholds.json`：",
            "",
            "| 模型 | NORM | MI | STTC | CD | HYP |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model_name in MODEL_NAMES:
        lines.append(
            f"| {model_name} | "
            + " | ".join(f"{value:.2f}" for value in thresholds[model_name])
            + " |"
        )
    lines.extend(["", "## 各组七行完整表", ""])
    for code, model_name, rule in GROUPS:
        result = metrics["test"][model_name][rule]
        lines.extend(
            [
                f"### {code} · {model_name} · {rule}",
                "",
                "| 类别 / 汇总 | AUROC | AUPRC | Precision | Recall | F1 | TP | FP | TN | FN |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key in (*LABELS, "macro", "micro"):
            entry = result[key]
            counts = [
                str(entry[column]) if column in entry else "—"
                for column in ("tp", "fp", "tn", "fn")
            ]
            lines.append(
                f"| {key} | {_fmt_metric(entry['auroc'])} | "
                f"{_fmt_metric(entry['auprc'])} | "
                f"{_fmt_metric(entry['precision'])} | "
                f"{_fmt_metric(entry['recall'])} | "
                f"{_fmt_metric(entry['f1'])} | "
                + " | ".join(counts)
                + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## 核对与说明",
            "",
            f"- 每类四格之和均为 {samples:,}，micro 四格之和为 "
            f"{samples * len(LABELS):,}，且等于五类对应计数之和。",
            "- 同一模型 fixed 与 tuned 的 AUROC、AUPRC 已核对一致。",
            "- 本页只含汇总，不含逐条编号或预测；不代表临床有效性。",
            f"- 冻结清单 SHA256：{meta['freeze_sha256']}",
            f"- 测试推理清单 SHA256：{meta['inference_sha256']}",
            f"- 本结果清单 SHA256：{meta['manifest_sha256']}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_final_outputs(
    data_root="data", artifacts_root="artifacts", *, expected_manifest_sha256=None
) -> dict:
    """生成正式测试的 metrics.json、comparison.md 与 manifest.json 文本。"""
    result = evaluate_test_predictions(
        data_root,
        artifacts_root,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    metrics_text = _json_text(result["metrics"])
    manifest = {
        "split": "test",
        "sample_count": result["sample_count"],
        "labels": list(LABELS),
        "freeze_sha256": result["freeze_sha256"],
        "sha256": {
            "metrics.json": _written_sha256(metrics_text),
            "thresholds.json": result["thresholds_sha256"],
        },
        "inference_sha256": result["inference_sha256"],
    }
    manifest_text = _json_text(manifest)
    manifest_sha = _written_sha256(manifest_text)
    meta = {
        "sample_count": result["sample_count"],
        "freeze_sha256": result["freeze_sha256"],
        "inference_sha256": result["inference_sha256"],
        "manifest_sha256": manifest_sha,
    }
    comparison_text = render_test_comparison(
        result["metrics"], result["thresholds"], meta
    )
    files = [
        ("metrics.json", metrics_text),
        ("comparison.md", comparison_text),
        ("manifest.json", manifest_text),
    ]
    return {
        "files": files,
        "metrics": result["metrics"],
        "thresholds": result["thresholds"],
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "sample_count": result["sample_count"],
        "file_hashes": result["file_hashes"],
    }


def select_error_cases(
    ids,
    y_true,
    scores,
    thresholds,
    *,
    max_cases: int = 5,
) -> list[dict]:
    """按五类顺序轮取不同编号的 A2 错误案例，兼顾 FN 与 FP。"""
    id_list = [int(value) for value in ids]
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(scores, dtype=float)
    th_arr = np.asarray(thresholds, dtype=float)
    if (
        y_arr.ndim != 2
        or p_arr.shape != y_arr.shape
        or y_arr.shape[1] != len(LABELS)
        or len(id_list) != y_arr.shape[0]
    ):
        raise ValueError("ids/y/scores 形状不一致")
    if th_arr.shape != (len(LABELS),):
        raise ValueError("thresholds 必须是五元素数组")
    if max_cases < 1:
        raise ValueError("max_cases 至少为 1")
    queues: dict[tuple[int, str], list[tuple[int, int, float]]] = {}
    for column, label in enumerate(LABELS):
        truth = y_arr[:, column] == 1
        pred = p_arr[:, column] >= th_arr[column]
        for error_type, mask in (
            ("FN", (~pred) & truth),
            ("FP", pred & (~truth)),
        ):
            indices = np.flatnonzero(mask)
            order = sorted(
                indices.tolist(), key=lambda index: id_list[index]
            )
            queues[(column, error_type)] = [
                (
                    id_list[index],
                    int(truth[index]),
                    float(p_arr[index, column]),
                )
                for index in order
            ]
    pointers = {
        key: 0
        for key in queues
    }
    selected: list[dict] = []
    used_ids: set[int] = set()
    visit_count = {column: 0 for column in range(len(LABELS))}

    while len(selected) < max_cases:
        progressed = False
        for column, label in enumerate(LABELS):
            if len(selected) >= max_cases:
                break
            preferred = (
                ("FN", "FP")
                if (visit_count[column] + column) % 2 == 0
                else ("FP", "FN")
            )
            chosen = None
            for error_type in preferred:
                key = (column, error_type)
                queue = queues[key]
                pointer = pointers[key]
                while pointer < len(queue) and queue[pointer][0] in used_ids:
                    pointer += 1
                pointers[key] = pointer
                if pointer < len(queue):
                    chosen = (error_type, queue[pointer])
                    pointers[key] = pointer + 1
                    break
            if chosen is None:
                continue
            error_type, (ecg_id, truth, score) = chosen
            threshold = float(th_arr[column])
            decision = 1 if score >= threshold else 0
            if error_type == "FN":
                explanation = (
                    f"真值为阳性（1），模型分数 {score:.6f} 低于门槛 "
                    f"{threshold:.2f}，实际判定为阴性（0），漏报。"
                )
            else:
                explanation = (
                    f"真值为阴性（0），模型分数 {score:.6f} 达到门槛 "
                    f"{threshold:.2f}，实际判定为阳性（1），误报。"
                )
            selected.append(
                {
                    "ecg_id": ecg_id,
                    "label": label,
                    "error_type": error_type,
                    "truth": truth,
                    "score": score,
                    "threshold": threshold,
                    "decision": decision,
                    "explanation": explanation,
                }
            )
            used_ids.add(ecg_id)
            visit_count[column] += 1
            progressed = True
        if not progressed:
            break
    return selected
