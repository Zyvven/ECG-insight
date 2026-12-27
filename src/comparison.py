"""Day04 C：普通/加权 CNN 的验证集四组对照与阈值搜索。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

from src.data import label_matrix, load_database, load_statements, validate_database
from src.evaluation import (
    FIXED_THRESHOLD,
    FULL_TRAIN_COUNT,
    FULL_VAL_COUNT,
    align_predictions,
    build_full_reference,
    check_best_auroc_consistency,
    check_history_budget,
    load_history,
    sha256_file,
    validate_full_config,
)
from src.metrics import LABELS, score_labels

MODEL_NAMES: tuple[str, ...] = ("cnn", "cnn_weighted")
MODEL_FILES: tuple[str, ...] = (
    "best.pt",
    "config.json",
    "normalization.json",
    "history.csv",
    "val.csv",
)
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("A1", "cnn", "fixed"),
    ("A2", "cnn", "tuned"),
    ("B1", "cnn_weighted", "fixed"),
    ("B2", "cnn_weighted", "tuned"),
)


def compute_train_positive_counts(data_root="data") -> list[int]:
    """从官方两张 CSV 独立统计 fold 1–8 有效训练记录的各类阳性数。"""
    root = Path(data_root)
    database = load_database(root)
    statements = load_statements(root)
    table = validate_database(database)
    y_all = label_matrix(table, statements)
    keep = y_all.sum(axis=1) > 0
    table = table.loc[keep].copy()
    y_valid = y_all[keep]
    mask = table["strat_fold"].to_numpy() <= 8
    y_train = y_valid[mask]
    if len(y_train) != FULL_TRAIN_COUNT:
        raise ValueError(
            f"训练集有效记录应为 {FULL_TRAIN_COUNT} 条，实际 {len(y_train)} 条"
        )
    counts = [int(value) for value in y_train.sum(axis=0)]
    for label, count in zip(LABELS, counts):
        if count <= 0 or count >= FULL_TRAIN_COUNT:
            raise ValueError(
                f"训练集 {label} 阳性数与负例数必须同时存在，实际阳性 {count}"
            )
    return counts


def search_thresholds(y_true, p_scores) -> list[float]:
    """逐类在 0.01…0.99 网格上最大化 F1，返回五类 tuned 门槛。"""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(p_scores, dtype=float)
    if (
        y_arr.ndim != 2
        or p_arr.shape != y_arr.shape
        or y_arr.shape[1] != len(LABELS)
    ):
        raise ValueError(
            f"y 与 p 应为相同形状的 [N,{len(LABELS)}] 数组，实际为 "
            f"{y_arr.shape} 与 {p_arr.shape}"
        )
    if y_arr.shape[0] == 0:
        raise ValueError("至少需要一条记录")
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("y 只能包含 0/1 二值真值")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("p 中不能包含 NaN 或 inf")
    if not np.all((p_arr >= 0) & (p_arr <= 1)):
        raise ValueError("p 必须落在 [0, 1] 内")

    thresholds: list[float] = []
    for column in range(len(LABELS)):
        truth = y_arr[:, column].astype(bool)
        scores = p_arr[:, column]
        best_f1: Fraction | None = None
        best_k: int | None = None
        for k in range(1, 100):
            pred = scores >= (k / 100.0)
            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            denom = 2 * tp + fp + fn
            f1 = Fraction(2 * tp, denom) if denom else Fraction(0, 1)
            if (
                best_f1 is None
                or f1 > best_f1
                or (
                    f1 == best_f1
                    and (
                        abs(k - 50) < abs(best_k - 50)
                        or (
                            abs(k - 50) == abs(best_k - 50)
                            and k > best_k
                        )
                    )
                )
            ):
                best_f1 = f1
                best_k = k
        thresholds.append(best_k / 100.0)
    return thresholds


def _load_raw_config(model_dir: Path, model_name: str) -> tuple[dict, dict]:
    path = model_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少配置：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"config.json 不是有效的 UTF-8：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"config.json 不是有效 JSON：{path}") from exc
    normalized = validate_full_config(payload, expected_model=model_name)
    return payload, normalized


def _load_normalization(path: Path, *, leads: list[str], model_name: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少标准化参数：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{model_name}/normalization.json 不是有效 UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{model_name}/normalization.json 不是有效 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{model_name}/normalization.json 必须是 JSON 对象")
    for key in ("leads", "mean", "std", "std_floor"):
        if key not in payload:
            raise ValueError(
                f"{model_name}/normalization.json 缺少字段：{key}"
            )
    if payload["leads"] != list(leads):
        raise ValueError(
            f"{model_name}/normalization.json 的 leads 与 config.json 不一致"
        )
    mean_raw = payload["mean"]
    std_raw = payload["std"]
    n = len(leads)
    if (
        not isinstance(mean_raw, list)
        or not isinstance(std_raw, list)
        or len(mean_raw) != n
        or len(std_raw) != n
    ):
        raise ValueError(
            f"{model_name}/normalization.json 的 mean/std 长度应为 {n}"
        )
    mean: list[float] = []
    std: list[float] = []
    for name, values, target in (
        ("mean", mean_raw, mean),
        ("std", std_raw, std),
    ):
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{model_name}/normalization.json 的 {name} 必须是数值"
                )
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(
                    f"{model_name}/normalization.json 的 {name} 必须是有限值"
                )
            target.append(number)
    raw_floor = payload["std_floor"]
    if isinstance(raw_floor, bool) or not isinstance(raw_floor, (int, float)):
        raise ValueError(
            f"{model_name}/normalization.json 的 std_floor 必须是数值"
        )
    std_floor = float(raw_floor)
    if not math.isfinite(std_floor) or std_floor <= 0:
        raise ValueError(
            f"{model_name}/normalization.json 的 std_floor 必须为正的有限值"
        )
    if any(value < std_floor for value in std):
        raise ValueError(
            f"{model_name}/normalization.json 的标准差低于 std_floor"
        )
    return {
        "leads": list(leads),
        "mean": mean,
        "std": std,
        "std_floor": std_floor,
    }


def _config_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"config.json 的 {name} 必须是整数")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(f"config.json 的 {name} 必须是整数")


def _validate_weighted_fields(
    raw_config: dict, train_counts: list[int], model_name: str
) -> None:
    if model_name != "cnn_weighted":
        return
    for key in ("train_positive_counts", "pos_weight"):
        if key not in raw_config:
            raise ValueError(f"config.json 缺少字段：{key}")
    raw_counts = raw_config["train_positive_counts"]
    if not isinstance(raw_counts, list) or len(raw_counts) != len(LABELS):
        raise ValueError("config.json 的 train_positive_counts 必须是五个整数的数组")
    counts = [
        _config_int(value, f"train_positive_counts[{index}]")
        for index, value in enumerate(raw_counts)
    ]
    if counts != train_counts:
        raise ValueError(
            "config.json 的 train_positive_counts 与官方训练标签统计不一致："
            f"期望 {train_counts}，实际 {counts}"
        )
    raw_weights = raw_config["pos_weight"]
    if not isinstance(raw_weights, list) or len(raw_weights) != len(LABELS):
        raise ValueError("config.json 的 pos_weight 必须是五个数值的数组")
    for index, (raw_weight, count) in enumerate(zip(raw_weights, train_counts)):
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(
                f"config.json 的 pos_weight[{index}] 必须是数值"
            )
        weight = float(raw_weight)
        expected = (FULL_TRAIN_COUNT - count) / count
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"config.json 的 pos_weight[{index}] 必须是正的有限值"
            )
        if abs(weight - expected) > 1e-6 * abs(expected):
            raise ValueError(
                f"config.json 的 pos_weight[{index}] 与训练标签统计不一致："
                f"期望 {expected:.12g}，实际 {weight!r}"
            )


def _validate_shared_config_fields(configs: dict[str, dict]) -> None:
    """先确认各自包含实验依据，再判断两次训练是否可比。"""
    for model in MODEL_NAMES:
        config = configs[model]
        arch = config.get("architecture")
        if not (
            isinstance(arch, dict)
            and isinstance(arch.get("name"), str) and arch["name"].strip()
            and isinstance(arch.get("conv_blocks"), list) and arch["conv_blocks"]
            and all(isinstance(block, dict) and block for block in arch["conv_blocks"])
        ):
            raise ValueError(f"{model}/config.json 缺少有效的 architecture 网络结构")
        lr = config.get("lr")
        if (isinstance(lr, bool) or not isinstance(lr, (int, float))
                or not math.isfinite(lr) or lr <= 0):
            raise ValueError(f"{model}/config.json 的 lr 必须是有限正数")
        selection = config.get("selection")
        if not isinstance(selection, dict) or any(
            not isinstance(selection.get(key), str) or not selection[key].strip()
            for key in ("train", "val")
        ) or selection["train"].strip() == selection["val"].strip():
            raise ValueError(f"{model}/config.json 的 selection 需分别说明训练与验证划分")

    first, second = configs["cnn"], configs["cnn_weighted"]
    for key in ("architecture", "selection", "labels", "leads"):
        if first[key] != second[key]:
            raise ValueError(f"两模型 config.json 的 {key} 不一致")
    if not math.isclose(first["lr"], second["lr"], rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("两模型 config.json 的 lr 不一致")
    # Day03 的划分记录在 selection 中，另有 split 字段时也须一致。
    if "split" in first or "split" in second:
        if "split" not in first or "split" not in second or first["split"] != second["split"]:
            raise ValueError("两模型 config.json 的 split 不一致")


def _validate_same_normalization(
    normalizations: dict[str, dict]
) -> None:
    first = normalizations["cnn"]
    second = normalizations["cnn_weighted"]
    if (
        first["leads"] != second["leads"]
        or first["mean"] != second["mean"]
        or first["std"] != second["std"]
        or first["std_floor"] != second["std_floor"]
    ):
        raise ValueError("两模型的标准化参数不一致")


def _evaluate_model_bundle(
    model_dir: Path,
    model_name: str,
    reference_ids,
    reference_y,
    train_counts: list[int],
) -> dict:
    missing = [
        name
        for name in MODEL_FILES
        if not (model_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{model_name} 产物缺少文件：{', '.join(missing)}"
        )
    raw_config, config = _load_raw_config(model_dir, model_name)
    _validate_weighted_fields(raw_config, train_counts, model_name)
    normalization = _load_normalization(
        model_dir / "normalization.json",
        leads=config["leads"],
        model_name=model_name,
    )
    history = load_history(model_dir / "history.csv")
    best_epoch, history_best = check_history_budget(config, history)
    _, aligned_y, aligned_scores = align_predictions(
        model_dir / "val.csv", reference_ids, reference_y
    )
    fixed_thresholds = np.full(len(LABELS), FIXED_THRESHOLD, dtype=float)
    fixed = score_labels(aligned_y, aligned_scores, fixed_thresholds)
    if fixed["macro"]["valid_ranking_labels"] != len(LABELS):
        raise ValueError(
            f"{model_name} 的有效排序类别数应为 {len(LABELS)}，实际 "
            f"{fixed['macro']['valid_ranking_labels']}"
        )
    max_diff = check_best_auroc_consistency(
        history_best, config["best_macro_auroc"], fixed["macro"]["auroc"]
    )
    tuned_thresholds = search_thresholds(aligned_y, aligned_scores)
    tuned = score_labels(
        aligned_y,
        aligned_scores,
        np.asarray(tuned_thresholds, dtype=float),
    )
    n = len(reference_ids)
    for rule_result in (fixed, tuned):
        for label in LABELS:
            entry = rule_result[label]
            if (
                entry["tp"] + entry["fp"] + entry["tn"] + entry["fn"] != n
            ):
                raise ValueError(f"{model_name} 的 {label} 四格计数之和不等于 {n}")
        micro = rule_result["micro"]
        if (
            micro["tp"] + micro["fp"] + micro["tn"] + micro["fn"]
            != n * len(LABELS)
        ):
            raise ValueError(
                f"{model_name} 的 micro 四格计数之和不等于 {n * len(LABELS)}"
            )
    return {
        "raw_config": raw_config,
        "config": config,
        "normalization": normalization,
        "best_epoch": best_epoch,
        "max_abs_diff": max_diff,
        "fixed": fixed,
        "tuned": tuned,
        "thresholds": tuned_thresholds,
    }


def _collect_input_hashes(artifacts_root: Path) -> dict[str, str]:
    missing = []
    for model_name in MODEL_NAMES:
        for file_name in MODEL_FILES:
            path = artifacts_root / model_name / file_name
            if not path.is_file():
                missing.append(f"{model_name}/{file_name}")
    if missing:
        raise FileNotFoundError("模型产物缺少文件：" + ", ".join(missing))
    return {
        f"{model_name}/{file_name}": sha256_file(
            artifacts_root / model_name / file_name
        )
        for model_name in MODEL_NAMES
        for file_name in MODEL_FILES
    }


def _json_text(payload) -> str:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _written_bytes(text: str) -> bytes:
    """匹配 Path.write_text(text, encoding='utf-8') 在 Windows/Unix 的换行落盘。"""
    return text.replace("\n", os.linesep).encode("utf-8")


def _written_sha256(text: str) -> str:
    return hashlib.sha256(_written_bytes(text)).hexdigest()


def _fmt_metric(value) -> str:
    if value is None:
        return "null"
    return f"{float(value):.6f}"


def _fmt_delta_int(value: int) -> str:
    return f"{value:+d}" if value else "0"


def _fmt_delta_float(value: float) -> str:
    return f"{value:+.6f}" if value else "0.000000"


def render_comparison_markdown(
    metrics: dict, thresholds: dict, meta: dict
) -> str:
    """生成 Day04 验证集四组对照汇总（只含汇总，不含个体记录）。"""
    samples = int(meta["sample_count"])
    lines = [
        "# 验证集四组对照 · 普通 CNN 与加权 CNN · 固定 0.50 与 tuned",
        "",
        f"仅使用验证集 fold 9 的 {samples:,} 条有效记录，四组各 "
        f"{samples * len(LABELS):,} 次判断。门槛在同一个验证集上搜索，"
        "不能当作最终测试成绩，也不代表临床有效。",
        "",
        "## 门槛",
        "",
        "fixed 一律为 0.50；两个模型的 tuned 门槛分别按各自分数独立搜索：",
        "",
        "| 实验 | 模型 | 规则 | NORM | MI | STTC | CD | HYP |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    threshold_map = thresholds["thresholds"]
    for code, model_name, rule in GROUPS:
        values = (
            [FIXED_THRESHOLD] * len(LABELS)
            if rule == "fixed"
            else threshold_map[model_name]
        )
        lines.append(
            f"| {code} | {model_name} | {rule} | "
            + " | ".join(f"{value:.2f}" for value in values)
            + " |"
        )

    for average in ("macro", "micro"):
        lines.extend(
            [
                "",
                f"## 四组总体指标（{average}）",
                "",
                "| 实验 | 模型 | 规则 | AUROC | AUPRC | Precision | Recall | F1 |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for code, model_name, rule in GROUPS:
            entry = metrics["val"][model_name][rule][average]
            lines.append(
                f"| {code} | {model_name} | {rule} | "
                f"{_fmt_metric(entry['auroc'])} | {_fmt_metric(entry['auprc'])} | "
                f"{_fmt_metric(entry['precision'])} | {_fmt_metric(entry['recall'])} | "
                f"{_fmt_metric(entry['f1'])} |"
            )

    lines.extend(
        [
            "",
            "## 五类漏报（FN）与误报（FP）",
            "",
            "| 类别 | 阳性数 | A1 FN | A2 FN | B1 FN | B2 FN | A1 FP | A2 FP | B1 FP | B2 FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in LABELS:
        first = metrics["val"]["cnn"]["fixed"][label]
        positives = first["tp"] + first["fn"]
        fn_values = [
            metrics["val"][model_name][rule][label]["fn"]
            for _, model_name, rule in GROUPS
        ]
        fp_values = [
            metrics["val"][model_name][rule][label]["fp"]
            for _, model_name, rule in GROUPS
        ]
        lines.append(
            f"| {label} | {positives} | "
            + " | ".join(str(v) for v in fn_values)
            + " | "
            + " | ".join(str(v) for v in fp_values)
            + " |"
        )

    lines.extend(
        [
            "",
            "## 重点类别：HYP 与 MI（区分数量与比例）",
            "",
            "| 类别 | 指标 | A1 | A2 | B1 | B2 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label in ("HYP", "MI"):
        base = metrics["val"]["cnn"]["fixed"][label]
        positives = base["tp"] + base["fn"]
        fn_values = [
            metrics["val"][model_name][rule][label]["fn"]
            for _, model_name, rule in GROUPS
        ]
        ratio_values = [
            value / positives if positives else 0.0 for value in fn_values
        ]
        fp_values = [
            metrics["val"][model_name][rule][label]["fp"]
            for _, model_name, rule in GROUPS
        ]
        lines.append(
            f"| {label} | 阳性数 | {positives} | {positives} | {positives} | {positives} |"
        )
        lines.append(
            f"| {label} | FN 数量 | " + " | ".join(str(v) for v in fn_values) + " |"
        )
        lines.append(
            f"| {label} | 漏报比例 FN/(TP+FN) | "
            + " | ".join(f"{ratio:.2%}" for ratio in ratio_values)
            + " |"
        )
        lines.append(
            f"| {label} | FP 数量 | " + " | ".join(str(v) for v in fp_values) + " |"
        )

    def _entry(model_name: str, rule: str) -> dict:
        return metrics["val"][model_name][rule]

    def _delta_row(label: str) -> str:
        a1 = _entry("cnn", "fixed")[label]
        a2 = _entry("cnn", "tuned")[label]
        b1 = _entry("cnn_weighted", "fixed")[label]
        b2 = _entry("cnn_weighted", "tuned")[label]
        deltas = [
            a2["fn"] - a1["fn"],
            a2["fp"] - a1["fp"],
            b2["fn"] - b1["fn"],
            b2["fp"] - b1["fp"],
            b1["fn"] - a1["fn"],
            b1["fp"] - a1["fp"],
        ]
        return f"| {label} | " + " | ".join(_fmt_delta_int(v) for v in deltas) + " |"

    lines.extend(
        [
            "",
            "## 净变化（比较后 − 比较前）",
            "",
            "| 类别 | A2−A1 FN | A2−A1 FP | B2−B1 FN | B2−B1 FP | B1−A1 FN | B1−A1 FP |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    lines.extend(_delta_row(label) for label in LABELS)
    lines.extend(
        [
            "",
            "- 净差是组间计数差（比较后减比较前），表示净变化，不能断言逐条纠正或新增的对应关系。",
            "",
            "## 三种对比",
            "",
        ]
    )
    a1, a2 = _entry("cnn", "fixed"), _entry("cnn", "tuned")
    b1, b2 = _entry("cnn_weighted", "fixed"), _entry("cnn_weighted", "tuned")
    for title, before, after in (
        ("普通版换门槛（A1 → A2）", a1, a2),
        ("加权版换门槛（B1 → B2）", b1, b2),
        ("固定门槛换训练方法（A1 → B1）", a1, b1),
    ):
        lines.append(
            f"- {title}：macro F1 {_fmt_metric(before['macro']['f1'])} → "
            f"{_fmt_metric(after['macro']['f1'])}"
            f"（{_fmt_delta_float(after['macro']['f1'] - before['macro']['f1'])}）；"
            f"micro FN {before['micro']['fn']} → {after['micro']['fn']}"
            f"（{_fmt_delta_int(after['micro']['fn'] - before['micro']['fn'])}），"
            f"FP {before['micro']['fp']} → {after['micro']['fp']}"
            f"（{_fmt_delta_int(after['micro']['fp'] - before['micro']['fp'])}）；"
            f"HYP FN {before['HYP']['fn']} → {after['HYP']['fn']}"
            f"（{_fmt_delta_int(after['HYP']['fn'] - before['HYP']['fn'])}），"
            f"MI FN {before['MI']['fn']} → {after['MI']['fn']}"
            f"（{_fmt_delta_int(after['MI']['fn'] - before['MI']['fn'])}）。"
        )
    lines.extend(
        [
            "",
            "## 核对信息",
            "",
            f"- 四组每类四格之和均为 {samples:,}，micro 四格之和均为 "
            f"{samples * len(LABELS):,}。",
            "- 同一模型 fixed 与 tuned 的 AUROC、AUPRC 相同；门槛搜索候选包含 0.50，"
            "同一验证集上 tuned 的每类 F1 不低于 fixed。",
            "- tuned 门槛是在本验证集上搜出的；在同一批题上提高 F1 仍需独立测试集"
            "才能说明泛化效果，且不保证漏报数一定减少。",
        ]
    )
    for model_name in MODEL_NAMES:
        model_meta = meta["models"][model_name]
        lines.append(
            f"- {model_name} 最佳轮次第 {model_meta['best_epoch']} 轮；"
            f"history/config/复算 macro AUROC 最大绝对差 "
            f"{model_meta['max_abs_diff']:.3e}。"
        )
    lines.extend(
        [
            f"- 清单 SHA256：{meta['manifest_sha256']}",
            "- 复现命令：`python evaluate.py --split val --compare "
            "--data-root data --artifacts-root artifacts`",
            "- 本页只含汇总，不含逐条编号或分数；不代表临床有效性。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_comparison_outputs(data_root="data", artifacts_root="artifacts") -> dict:
    """核对两套模型产物并生成三份 JSON 与本地 comparison.md 的文本。"""
    data_root = Path(data_root)
    artifacts_root = Path(artifacts_root)
    reference_ids, reference_y = build_full_reference(data_root)
    if len(reference_ids) != FULL_VAL_COUNT:
        raise ValueError(
            f"验证集有效记录应为 {FULL_VAL_COUNT} 条，实际 {len(reference_ids)} 条"
        )
    train_counts = compute_train_positive_counts(data_root)
    start_hashes = _collect_input_hashes(artifacts_root)

    bundles = {
        model_name: _evaluate_model_bundle(
            artifacts_root / model_name,
            model_name,
            reference_ids,
            reference_y,
            train_counts,
        )
        for model_name in MODEL_NAMES
    }
    _validate_shared_config_fields(
        {name: bundles[name]["raw_config"] for name in MODEL_NAMES}
    )
    _validate_same_normalization(
        {name: bundles[name]["normalization"] for name in MODEL_NAMES}
    )

    end_hashes = _collect_input_hashes(artifacts_root)
    changed = [
        key for key in start_hashes if start_hashes[key] != end_hashes[key]
    ]
    if changed:
        raise ValueError(
            "输入文件在核对期间发生变化：" + ", ".join(changed)
        )

    metrics = {
        "val": {
            model_name: {
                "fixed": bundles[model_name]["fixed"],
                "tuned": bundles[model_name]["tuned"],
            }
            for model_name in MODEL_NAMES
        }
    }
    thresholds = {
        "split": "val",
        "labels": list(LABELS),
        "thresholds": {
            model_name: [float(value) for value in bundles[model_name]["thresholds"]]
            for model_name in MODEL_NAMES
        },
    }
    metrics_text = _json_text(metrics)
    thresholds_text = _json_text(thresholds)
    sha256_map = {
        "metrics.json": _written_sha256(metrics_text),
        "thresholds.json": _written_sha256(thresholds_text),
    }
    for model_name in MODEL_NAMES:
        for file_name in MODEL_FILES:
            key = f"{model_name}/{file_name}"
            sha256_map[key] = end_hashes[key]
    manifest = {
        "split": "val",
        "sample_count": len(reference_ids),
        "labels": list(LABELS),
        "sha256": sha256_map,
    }
    manifest_text = _json_text(manifest)
    manifest_sha = _written_sha256(manifest_text)
    meta = {
        "sample_count": len(reference_ids),
        "models": {
            model_name: {
                "best_epoch": bundles[model_name]["best_epoch"],
                "max_abs_diff": bundles[model_name]["max_abs_diff"],
            }
            for model_name in MODEL_NAMES
        },
        "manifest_sha256": manifest_sha,
    }
    comparison_text = render_comparison_markdown(metrics, thresholds, meta)
    files = [
        ("metrics.json", metrics_text),
        ("thresholds.json", thresholds_text),
        ("comparison.md", comparison_text),
        ("manifest.json", manifest_text),
    ]
    return {
        "files": files,
        "metrics": metrics,
        "thresholds": thresholds,
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "sample_count": len(reference_ids),
        "models": meta["models"],
        "train_positive_counts": train_counts,
        "final_hashes": end_hashes,
    }
