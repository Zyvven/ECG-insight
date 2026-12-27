"""Day02/Day03 C：预测表读取、独立参考构造与评分。

保留 Day02 的 8 条试跑流程；Day03 增加完整 fold 9 验证集（2,146 条）评分，
并核对 A 的 config.json、history.csv 与复算 macro AUROC。
预测表的逐条编号、真值和分数不写入公开汇总结果。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from src.data import label_matrix, load_database, load_statements, validate_database
from src.metrics import LABELS, align_records, score_labels

PREDICTION_COLUMNS: tuple[str, ...] = (
    "ecg_id",
    "y_NORM",
    "y_MI",
    "y_STTC",
    "y_CD",
    "y_HYP",
    "p_NORM",
    "p_MI",
    "p_STTC",
    "p_CD",
    "p_HYP",
)
_INTEGER_PATTERN = re.compile(r"[+-]?\d+")
FIXED_THRESHOLD: float = 0.5
FULL_TRAIN_COUNT = 17084
FULL_VAL_COUNT = 2146
FULL_EPOCHS = 12
FULL_BATCH_SIZE = 64
FULL_SEED = 42
HISTORY_COLUMNS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_macro_auroc",
)
REQUIRED_FULL_CONFIG_KEYS: tuple[str, ...] = (
    "run",
    "model",
    "labels",
    "leads",
    "seed",
    "epochs",
    "batch_size",
    "best_epoch",
    "best_macro_auroc",
    "train_count",
    "val_count",
)
MAX_BEST_AUROC_DIFF = 1e-6


def sha256_file(path) -> str:
    """返回文件的 SHA256 十六进制摘要。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_predictions(path) -> tuple[list[int], np.ndarray, np.ndarray]:
    """读取并校验 11 列预测表，返回 ``(ids, y, p)``。

    先核对表头、列数、必填值、原始编号和重复编号，再转换真值与分数；
    真值只接受 0/1（不把 0.8 截断成 0），分数必须是有限且落在 [0,1] 的数值。
    任何错误都抛出 ``ValueError`` / ``FileNotFoundError``，不静默修补。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少预测表：{path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except UnicodeDecodeError as exc:
        raise ValueError(f"预测表不是有效的 UTF-8：{path}") from exc

    if not rows:
        raise ValueError(f"预测表为空：{path}")
    header = rows[0]
    if len(set(header)) != len(header):
        raise ValueError("预测表表头存在重复列")
    if len(header) != len(PREDICTION_COLUMNS):
        missing = [name for name in PREDICTION_COLUMNS if name not in header]
        extra = [name for name in header if name not in PREDICTION_COLUMNS]
        detail = []
        if missing:
            detail.append("缺少 " + ", ".join(missing))
        if extra:
            detail.append("多出 " + ", ".join(extra))
        suffix = "；" + "；".join(detail) if detail else ""
        raise ValueError(
            f"预测表列数不符：应为 {len(PREDICTION_COLUMNS)} 列，"
            f"实际 {len(header)} 列{suffix}"
        )
    if tuple(header) != PREDICTION_COLUMNS:
        raise ValueError("预测表表头与约定不符（列名或顺序错误）")
    if len(rows) == 1:
        raise ValueError("预测表没有数据行")

    # 第一遍只检查原始行、空值和原始编号，不做真值/分数类型转换。
    raw_rows: list[tuple[int, list[str]]] = []
    ids: list[int] = []
    seen_ids: set[int] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(PREDICTION_COLUMNS):
            raise ValueError(
                f"预测表第 {line_number} 行列数不符：应为 11 列，实际 {len(row)} 列"
            )
        for column, value in zip(PREDICTION_COLUMNS, row):
            if value is None or not value.strip():
                raise ValueError(f"预测表第 {line_number} 行 {column} 为空")
        raw_id = row[0]
        if not _INTEGER_PATTERN.fullmatch(raw_id):
            raise ValueError(
                f"预测表第 {line_number} 行 ecg_id 不是整数：{raw_id!r}"
            )
        ecg_id = int(raw_id)
        if ecg_id in seen_ids:
            raise ValueError(f"预测表存在重复编号：{ecg_id}")
        seen_ids.add(ecg_id)
        ids.append(ecg_id)
        raw_rows.append((line_number, row))

    truths: list[list[int]] = []
    scores: list[list[float]] = []
    for line_number, row in raw_rows:
        row_y: list[int] = []
        for name, value in zip(PREDICTION_COLUMNS[1:6], row[1:6]):
            try:
                y_value = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"预测表第 {line_number} 行 {name} 无法解析为数字"
                ) from exc
            if not math.isfinite(y_value):
                raise ValueError(f"预测表第 {line_number} 行 {name} 包含 NaN 或 Inf")
            if y_value not in (0.0, 1.0):
                raise ValueError(
                    f"预测表第 {line_number} 行 {name} 必须为 0/1，不做截断"
                )
            row_y.append(int(y_value))

        row_p: list[float] = []
        for name, value in zip(PREDICTION_COLUMNS[6:], row[6:]):
            try:
                p_value = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"预测表第 {line_number} 行 {name} 无法解析为数字"
                ) from exc
            if not math.isfinite(p_value):
                raise ValueError(f"预测表第 {line_number} 行 {name} 包含 NaN 或 Inf")
            if p_value < 0.0 or p_value > 1.0:
                raise ValueError(
                    f"预测表第 {line_number} 行 {name} 超出 [0, 1]：{p_value!r}"
                )
            row_p.append(p_value)

        truths.append(row_y)
        scores.append(row_p)

    return (
        ids,
        np.asarray(truths, dtype=np.int64),
        np.asarray(scores, dtype=float),
    )


def _sorted_valid_fold_records(data_root, fold: int):
    """读取官方表，排除五列全零，取指定 fold 并按数值编号升序排序。"""
    root = Path(data_root)
    database = load_database(root)
    statements = load_statements(root)
    table = validate_database(database)
    y_all = label_matrix(table, statements)

    keep = y_all.sum(axis=1) > 0
    table = table.loc[keep].copy()
    y_valid = y_all[keep]
    mask = table["strat_fold"].to_numpy() == fold
    table = table.loc[mask].copy()
    y_valid = y_valid[mask]

    order = np.argsort(table["ecg_id"].to_numpy(), kind="stable")
    table = table.iloc[order]
    y_valid = y_valid[order]
    return table, y_valid


def _finalize_reference(table, y_valid, fold: int) -> list[int]:
    ids = [int(value) for value in table["ecg_id"]]
    if len(set(ids)) != len(ids):
        raise ValueError("参考编号不唯一")
    if len(table) and not (table["strat_fold"] == fold).all():
        raise ValueError("参考中混入了验证集以外的记录")
    if len(y_valid) and not np.all(y_valid.sum(axis=1) > 0):
        raise ValueError("参考中包含无有效标签的记录")
    return ids


def build_reference(
    data_root="data", *, fold: int = 9, limit: int = 8
) -> tuple[list[int], np.ndarray]:
    """从官方两张 CSV 独立构造试跑参考表（默认 fold 9 前 8 条）。

    复用 ``validate_database`` 与标签映射：先校验划分、排除五列全零记录，
    再取指定 fold 中按数值型 ecg_id 升序的前 ``limit`` 条有效记录。
    完整验证集请使用 ``build_full_reference``。
    """
    table, y_valid = _sorted_valid_fold_records(data_root, fold)
    if len(table) < limit:
        raise ValueError(
            f"fold {fold} 的有效记录只有 {len(table)} 条，不足 {limit} 条"
        )
    table = table.iloc[:limit]
    y_valid = y_valid[:limit]
    ids = _finalize_reference(table, y_valid, fold)
    return ids, y_valid.astype(np.int64, copy=False)


def build_full_reference(
    data_root="data", *, fold: int = 9, expected_count: int = FULL_VAL_COUNT
) -> tuple[list[int], np.ndarray]:
    """取指定 fold 的全部有效记录，并检查条数必须正好为 2,146。

    不截取前 N 条掩盖数量异常；正式模式固定使用该函数，不复用试跑的 limit=8。
    """
    table, y_valid = _sorted_valid_fold_records(data_root, fold)
    if len(table) != expected_count:
        raise ValueError(
            f"fold {fold} 的有效记录应为 {expected_count} 条，实际 {len(table)} 条"
        )
    ids = _finalize_reference(table, y_valid, fold)
    return ids, y_valid.astype(np.int64, copy=False)


def align_predictions(
    predictions_path,
    reference_ids,
    reference_y,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """按编号对齐预测表与独立参考，核对真值并返回 (ids, y, p)。"""
    pred_ids, pred_y, pred_p = read_predictions(predictions_path)
    ref_ids = list(reference_ids)
    ref_y = np.asarray(reference_y)
    if ref_y.ndim != 2:
        raise ValueError("参考标签必须是 [N,5] 的二维数组")
    if len(ref_ids) != len(ref_y):
        raise ValueError("参考编号与参考标签数量不一致")

    ref_records = [
        {"ecg_id": record_id, "y": row}
        for record_id, row in zip(ref_ids, ref_y)
    ]
    pred_y_records = [
        {"ecg_id": record_id, "y": row}
        for record_id, row in zip(pred_ids, pred_y)
    ]
    pred_p_records = [
        {"ecg_id": record_id, "p": row}
        for record_id, row in zip(pred_ids, pred_p)
    ]

    aligned_ids, ref_truth, pred_truth = align_records(
        ref_records, pred_y_records, p_key="y"
    )
    if not np.array_equal(ref_truth, pred_truth):
        raise ValueError("预测表中的真值与独立参考不一致，拒绝评分")

    aligned_ids_p, ref_truth_p, aligned_scores = align_records(
        ref_records, pred_p_records
    )
    if aligned_ids != aligned_ids_p or not np.array_equal(ref_truth, ref_truth_p):
        raise ValueError("参考对齐结果不一致，拒绝评分")
    return aligned_ids_p, ref_truth_p, aligned_scores


def evaluate_predictions(
    predictions_path,
    reference_ids,
    reference_y,
    *,
    thresholds=None,
) -> dict:
    """核对预测表与独立参考后评分。

    预测表按编号对齐参考表，不按行号配对；五个真值必须逐位一致。
    默认使用五类固定门槛 0.50；返回 ``score_labels`` 的完整结果。
    """
    _, aligned_y, aligned_scores = align_predictions(
        predictions_path, reference_ids, reference_y
    )

    if thresholds is None:
        thresholds = np.full(len(LABELS), FIXED_THRESHOLD, dtype=float)
    return score_labels(aligned_y, aligned_scores, thresholds)


def _require_config_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"config.json 的 {name} 必须是整数")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(f"config.json 的 {name} 必须是整数")


def _require_config_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config.json 的 {name} 必须是数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"config.json 的 {name} 必须是有限数值")
    return number


def validate_full_config(payload, *, expected_model: str = "cnn") -> dict:
    """核对 A 的完整模型配置，返回归一化后的必需字段。"""
    if not isinstance(payload, dict):
        raise ValueError("config.json 必须是 JSON 对象")
    missing = [key for key in REQUIRED_FULL_CONFIG_KEYS if key not in payload]
    if missing:
        raise ValueError("config.json 缺少字段：" + ", ".join(missing))
    if payload["run"] != "full":
        raise ValueError(
            f"config.json 的 run 应为 full，实际为 {payload['run']!r}"
        )
    if payload["model"] != expected_model:
        raise ValueError(
            f"config.json 的 model 应为 {expected_model}，实际为 {payload['model']!r}"
        )
    if payload["labels"] != list(LABELS):
        raise ValueError(
            f"config.json 的 labels 缺失或顺序不符，应为 {list(LABELS)}"
        )
    leads = payload["leads"]
    if (
        not isinstance(leads, list)
        or len(leads) != 12
        or any(not isinstance(item, str) or not item.strip() for item in leads)
        or len(set(leads)) != len(leads)
    ):
        raise ValueError("config.json 的 leads 应为 12 个不重复的非空导联名")

    seed = _require_config_int(payload["seed"], "seed")
    if seed != FULL_SEED:
        raise ValueError(f"config.json 的 seed 应为 {FULL_SEED}，实际为 {seed}")
    epochs = _require_config_int(payload["epochs"], "epochs")
    if epochs != FULL_EPOCHS:
        raise ValueError(
            f"config.json 的 epochs 应为 {FULL_EPOCHS}，实际为 {epochs}"
        )
    batch_size = _require_config_int(payload["batch_size"], "batch_size")
    if batch_size != FULL_BATCH_SIZE:
        raise ValueError(
            f"config.json 的 batch_size 应为 {FULL_BATCH_SIZE}，实际为 {batch_size}"
        )
    best_epoch = _require_config_int(payload["best_epoch"], "best_epoch")
    if not 1 <= best_epoch <= epochs:
        raise ValueError(
            f"config.json 的 best_epoch 应在 1–{epochs} 内，实际为 {best_epoch}"
        )
    best_macro_auroc = _require_config_number(
        payload["best_macro_auroc"], "best_macro_auroc"
    )
    if not 0.0 <= best_macro_auroc <= 1.0:
        raise ValueError("config.json 的 best_macro_auroc 应在 [0,1] 内")
    train_count = _require_config_int(payload["train_count"], "train_count")
    if train_count != FULL_TRAIN_COUNT:
        raise ValueError(
            f"config.json 的 train_count 应为 {FULL_TRAIN_COUNT}，实际为 {train_count}"
        )
    val_count = _require_config_int(payload["val_count"], "val_count")
    if val_count != FULL_VAL_COUNT:
        raise ValueError(
            f"config.json 的 val_count 应为 {FULL_VAL_COUNT}，实际为 {val_count}"
        )
    return {
        "run": "full",
        "model": expected_model,
        "labels": list(LABELS),
        "leads": list(leads),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_macro_auroc": best_macro_auroc,
        "train_count": train_count,
        "val_count": val_count,
    }


def load_full_config(config_path, *, expected_model: str = "cnn") -> dict:
    """读取并校验完整模型的 config.json。"""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少配置：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"config.json 不是有效的 UTF-8：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"config.json 不是有效 JSON：{path}") from exc
    return validate_full_config(payload, expected_model=expected_model)


def load_history(history_path) -> list[dict]:
    """读取并校验 history.csv：连续轮次、有限数值、规定列顺序。"""
    path = Path(history_path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少训练历史：{path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except UnicodeDecodeError as exc:
        raise ValueError(f"训练历史不是有效的 UTF-8：{path}") from exc
    if not rows:
        raise ValueError(f"训练历史为空：{path}")
    if tuple(rows[0]) != HISTORY_COLUMNS:
        raise ValueError(
            f"训练历史表头应为 {list(HISTORY_COLUMNS)}，实际为 {rows[0]}"
        )
    if len(rows) == 1:
        raise ValueError("训练历史没有数据行")

    history: list[dict] = []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(HISTORY_COLUMNS):
            raise ValueError(
                f"训练历史第 {line_number} 行列数不符：应为 "
                f"{len(HISTORY_COLUMNS)} 列，实际 {len(row)} 列"
            )
        for column, value in zip(HISTORY_COLUMNS, row):
            if value is None or not value.strip():
                raise ValueError(f"训练历史第 {line_number} 行 {column} 为空")
        raw_epoch = row[0]
        if not _INTEGER_PATTERN.fullmatch(raw_epoch):
            raise ValueError(f"训练历史第 {line_number} 行 epoch 不是整数")
        epoch = int(raw_epoch)
        values: dict[str, float] = {}
        for name, value in zip(HISTORY_COLUMNS[1:], row[1:]):
            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(
                    f"训练历史第 {line_number} 行 {name} 无法解析为数字"
                ) from exc
            if not math.isfinite(number):
                raise ValueError(
                    f"训练历史第 {line_number} 行 {name} 包含 NaN 或 Inf"
                )
            values[name] = number
        auroc = values["val_macro_auroc"]
        if not 0.0 <= auroc <= 1.0:
            raise ValueError(
                f"训练历史第 {line_number} 行 val_macro_auroc 应在 [0,1] 内"
            )
        history.append({"epoch": epoch, **values})

    epochs = [item["epoch"] for item in history]
    expected = list(range(1, len(history) + 1))
    if epochs != expected:
        raise ValueError(
            f"训练历史轮次必须从 1 开始连续递增，实际为 {epochs}"
        )
    return history


def check_history_budget(config, history) -> tuple[int, float]:
    """核对历史轮数与预算，并返回未舍入 macro AUROC 最高且最早的轮次。"""
    expected_epochs = config["epochs"]
    if len(history) != expected_epochs:
        raise ValueError(
            f"训练历史应有 {expected_epochs} 轮，实际 {len(history)} 轮"
        )
    best = history[0]
    for row in history[1:]:
        if row["val_macro_auroc"] > best["val_macro_auroc"]:
            best = row
    if best["epoch"] != config["best_epoch"]:
        raise ValueError(
            f"最佳轮次不一致：训练历史最高为第 {best['epoch']} 轮"
            f"（val_macro_auroc={best['val_macro_auroc']!r}），"
            f"config.json 的 best_epoch={config['best_epoch']}"
        )
    return best["epoch"], best["val_macro_auroc"]


def check_best_auroc_consistency(
    history_best, config_best, recomputed
) -> float:
    """比较历史最佳值、config 声明值与预测表复算值，返回最大绝对差。"""
    values = {
        "历史最佳值": history_best,
        "config best_macro_auroc": config_best,
        "预测表复算值": recomputed,
    }
    numeric: dict[str, float] = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} 不是可用数值")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} 不是有限数值")
        numeric[name] = number
    history_value = numeric["历史最佳值"]
    config_value = numeric["config best_macro_auroc"]
    recomputed_value = numeric["预测表复算值"]
    max_diff = max(
        abs(history_value - config_value),
        abs(history_value - recomputed_value),
        abs(config_value - recomputed_value),
    )
    if max_diff > MAX_BEST_AUROC_DIFF:
        raise ValueError(
            f"最佳轮次 macro AUROC 不一致：最大绝对差 {max_diff:.12g} "
            f"超过 {MAX_BEST_AUROC_DIFF:g}"
            f"（history={history_value!r}，config={config_value!r}，"
            f"复算={recomputed_value!r}）"
        )
    return max_diff


def evaluate_full_validation(data_root, predictions_path) -> tuple[dict, dict]:
    """完整验证集入口：校验配置/历史、独立参考、预测表与最佳轮次一致性。"""
    predictions_path = Path(predictions_path)
    if not predictions_path.is_file():
        raise FileNotFoundError(f"缺少预测表：{predictions_path}")
    config = load_full_config(predictions_path.parent / "config.json")
    history = load_history(predictions_path.parent / "history.csv")
    best_epoch, history_best = check_history_budget(config, history)
    reference_ids, reference_y = build_full_reference(data_root)
    result = evaluate_predictions(predictions_path, reference_ids, reference_y)

    valid_labels = result["macro"]["valid_ranking_labels"]
    if valid_labels != len(LABELS):
        raise ValueError(
            f"有效排序类别数应为 {len(LABELS)}，实际 {valid_labels}；"
            "请先检查数据，不能填零冒充有效值"
        )
    recomputed = result["macro"]["auroc"]
    max_diff = check_best_auroc_consistency(
        history_best, config["best_macro_auroc"], recomputed
    )
    meta = {
        "sample_count": len(reference_ids),
        "best_epoch": best_epoch,
        "history_best_macro_auroc": history_best,
        "config_best_macro_auroc": config["best_macro_auroc"],
        "recomputed_macro_auroc": recomputed,
        "max_abs_diff": max_diff,
    }
    return result, meta


def _summary_metric(value) -> str:
    if value is None:
        return "null"
    return f"{float(value):.6f}"


def render_validation_summary(result: dict, meta: dict) -> str:
    """从同一份评分结果生成本地验证集汇总（不含逐条记录）。"""
    samples = int(meta["sample_count"])
    lines = [
        "# 验证集 · 普通 CNN · 固定 0.50",
        "",
        f"- 样本数：{samples:,} 条验证记录，共 {samples * len(LABELS):,} 次判断",
        f"- 最佳轮次：第 {meta['best_epoch']} 轮；history / config / "
        f"从预测表复算的 macro AUROC 最大绝对差 = {meta['max_abs_diff']:.3e}",
        f"- 有效排序类别数：{result['macro']['valid_ranking_labels']}",
        "- 判定规则：按原值 `p >= 0.50` 判阳性；本页只含汇总，不含逐条编号或分数。",
        "",
        "## 七行指标",
        "",
        "| 类别 / 汇总 | AUROC | AUPRC | Precision | Recall | F1 | TP | FP | TN | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in (*LABELS, "macro", "micro"):
        entry = result[key]
        counts = [
            str(entry[column]) if column in entry else "—"
            for column in ("tp", "fp", "tn", "fn")
        ]
        lines.append(
            f"| {key} | {_summary_metric(entry['auroc'])} | "
            f"{_summary_metric(entry['auprc'])} | "
            f"{_summary_metric(entry['precision'])} | "
            f"{_summary_metric(entry['recall'])} | "
            f"{_summary_metric(entry['f1'])} | "
            + " | ".join(counts)
            + " |"
        )

    lowest_recall = min(result[label]["recall"] for label in LABELS)
    lowest_labels = [
        label for label in LABELS if result[label]["recall"] == lowest_recall
    ]
    details = []
    for label in lowest_labels:
        entry = result[label]
        positives = entry["tp"] + entry["fn"]
        fn = entry["fn"]
        ratio = fn / positives if positives else 0.0
        details.append(
            f"{label}（Recall={entry['recall']:.6f}，漏报 {fn} 条，"
            f"该类别阳性 {positives} 条，漏报比例 {fn}/{positives} = {ratio:.2%}）"
        )
    lines.extend(
        [
            "",
            "## 漏报与误报",
            "",
            "- 各类漏报数（FN）和误报数（FP）见上表；"
            "漏报是应选却没选，误报是不应选却选了。",
            "- 召回率最低：" + "；".join(details) + "。",
            "- 区分概念：漏报数指该类别漏掉的阳性条数；漏报比例指漏报数"
            "除以该类别阳性总数（TP+FN）。两者不要混用，召回率 = 1 - 漏报比例。",
            "- 说明：本页只是课程验证集汇总，不代表临床有效性。",
        ]
    )
    return "\n".join(lines) + "\n"
