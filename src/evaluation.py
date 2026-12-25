"""Day02 C：预测表读取、独立参考构造与评分。

只处理当日小规模验证流程：从官方两张 CSV 独立选出 fold 9 前 8 条有效记录，
读取 A 的 8 行验证预测表，按编号核对真值后用固定门槛 0.50 评分。
预测表的逐条编号、真值和分数不写入公开汇总结果。
"""

from __future__ import annotations

import csv
import hashlib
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


def build_reference(
    data_root="data", *, fold: int = 9, limit: int = 8
) -> tuple[list[int], np.ndarray]:
    """从官方两张 CSV 独立构造参考表，不读取 A 的预测文件或真实波形。

    复用 ``validate_database`` 与标签映射：先校验划分、排除五列全零记录，
    再取指定 fold 中按数值型 ecg_id 升序的前 ``limit`` 条有效记录。
    """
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
    if len(table) < limit:
        raise ValueError(
            f"fold {fold} 的有效记录只有 {len(table)} 条，不足 {limit} 条"
        )
    table = table.iloc[:limit]
    y_valid = y_valid[:limit]

    ids = [int(value) for value in table["ecg_id"]]
    if len(set(ids)) != len(ids):
        raise ValueError("参考编号不唯一")
    if not (table["strat_fold"] == fold).all():
        raise ValueError("参考中混入了验证集以外的记录")
    if not np.all(y_valid.sum(axis=1) > 0):
        raise ValueError("参考中包含无有效标签的记录")
    return ids, y_valid.astype(np.int64, copy=False)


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

    if thresholds is None:
        thresholds = np.full(len(LABELS), FIXED_THRESHOLD, dtype=float)
    return score_labels(ref_truth_p, aligned_scores, thresholds)
