"""C 角色评估函数（Day01 第二轮）。

五个标签顺序固定为 NORM, MI, STTC, CD, HYP。对每类按原始分数做
``p >= threshold`` 判定，统计混淆矩阵计数与 Precision / Recall / F1，
并用连续分数计算 AUROC 与梯形 AUPRC。另提供按记录 ID 对齐的辅助函数。
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")


def _validate_arrays(y, p):
    """对齐和评分共用原始输入检查，禁止先转整数再检查标签。"""
    y_arr = np.asarray(y)
    p_arr = np.asarray(p)

    if y_arr.ndim != 2 or y_arr.shape[1] != len(LABELS):
        raise ValueError(
            f"y 必须是 [N,{len(LABELS)}] 的二值数组，实际形状为 {y_arr.shape}"
        )
    if y_arr.shape[0] == 0:
        raise ValueError("至少需要一条记录，N 不能为 0")
    if p_arr.shape != y_arr.shape:
        raise ValueError(
            f"p 的形状必须与 y 相同，y 为 {y_arr.shape}，p 为 {p_arr.shape}"
        )
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("y 只能包含 0/1 二值真值")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("p 中不能包含 NaN 或 inf")
    if not np.all((p_arr >= 0) & (p_arr <= 1)):
        raise ValueError("p 必须落在 [0, 1] 内")
    return y_arr, p_arr.astype(float, copy=False)


def _validate_inputs(y, p, thresholds):
    y_arr, p_arr = _validate_arrays(y, p)
    th_arr = np.asarray(thresholds, dtype=float)
    if th_arr.shape != (len(LABELS),):
        raise ValueError(
            f"thresholds 必须包含 {len(LABELS)} 个门槛，实际形状为 {th_arr.shape}"
        )
    if not np.all(np.isfinite(th_arr)):
        raise ValueError("thresholds 中不能包含 NaN 或 inf")
    if not np.all((th_arr >= 0) & (th_arr <= 1)):
        raise ValueError("thresholds 必须落在 [0, 1] 内")

    return y_arr.astype(bool), p_arr, th_arr


def _check_records(records, side, id_key, value_key):
    if isinstance(records, Mapping):
        raise ValueError(f"{side} 必须是记录序列，不能是单个映射")
    ids = []
    values = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{side} 第 {index + 1} 条记录必须是映射")
        if id_key not in record:
            raise ValueError(f"{side} 第 {index + 1} 条记录缺少 {id_key}")
        if value_key not in record:
            raise ValueError(f"{side} 第 {index + 1} 条记录缺少 {value_key}")
        record_id = record[id_key]
        if record_id is None or (isinstance(record_id, str) and not record_id.strip()):
            raise ValueError(f"{side} 第 {index + 1} 条记录的 ID 为空")
        if isinstance(record_id, (float, np.floating)) and not np.isfinite(record_id):
            raise ValueError(f"{side} 第 {index + 1} 条记录的 ID 必须是有限值")
        ids.append(record_id)
        values.append(record[value_key])
    return ids, values


def align_records(y_records, p_records, *, id_key="ecg_id", y_key="y", p_key="p"):
    """按记录 ID 对齐分别存放真值与预测分数的记录。

    每条记录是一个映射：真值记录含 ``y_key``（长度 5），预测记录含
    ``p_key``（长度 5），两侧都用 ``id_key`` 标识记录。先校验空 ID、
    非有限数值 ID、单侧重复 ID、两侧 ID 集合不一致，再建立字典；不会用覆盖记录、
    取交集或截断来悄悄修补。

    返回 ``(ids, y, p)``：``ids`` 按真值记录的次序排列，``y`` 与 ``p``
    是与之一一对应的 ``[N,5]`` 数组；预测记录的排列次序不参与对齐。
    """
    y_ids, y_values = _check_records(y_records, "真值", id_key, y_key)
    p_ids, p_values = _check_records(p_records, "预测", id_key, p_key)

    for side, ids in (("真值", y_ids), ("预测", p_ids)):
        seen = set()
        for record_id in ids:
            try:
                repeated = record_id in seen
            except TypeError as exc:
                raise ValueError(f"{side} 记录的 ID 必须是可哈希值") from exc
            if repeated:
                raise ValueError(f"{side} 记录中出现重复 ID：{record_id!r}")
            seen.add(record_id)

    y_id_set = set(y_ids)
    p_id_set = set(p_ids)
    if y_id_set != p_id_set:
        missing_in_pred = sorted(y_id_set - p_id_set, key=str)
        missing_in_truth = sorted(p_id_set - y_id_set, key=str)
        detail = []
        if missing_in_pred:
            detail.append(f"预测缺少 {missing_in_pred}")
        if missing_in_truth:
            detail.append(f"真值缺少 {missing_in_truth}")
        raise ValueError(f"真值与预测的 ID 集合不一致：{'；'.join(detail)}")

    p_by_id = dict(zip(p_ids, p_values))
    ids = list(y_ids)
    if not ids:
        return ids, np.empty((0, len(LABELS)), dtype=int), np.empty((0, len(LABELS)))
    y, p = _validate_arrays(y_values, [p_by_id[record_id] for record_id in ids])
    return ids, y.astype(int, copy=False), p


def _ranking_metrics(y_true, y_score):
    """用连续分数算 AUROC 与梯形 AUPRC；只有一个真值类别时不可定义。"""
    if np.unique(y_true).size < 2:
        return None, None
    auroc = float(roc_auc_score(y_true, y_score))
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    auprc = float(auc(recall, precision))
    return auroc, auprc


def score_labels(y, p, thresholds):
    """按固定标签顺序统计二值预测的混淆矩阵计数与指标。

    参数
    ----
    y : array_like, shape (N, 5)，N >= 1
        五个标签的二值真值，只能取 0/1。
    p : array_like, shape (N, 5)
        五个标签的模型分数，必须有限且落在 [0, 1] 内。
    thresholds : array_like, shape (5,)
        五个标签各自的门槛，必须有限且落在 [0, 1] 内。

    判定约定
    --------
    对每列按原始数值做 ``p >= threshold``，先判断再格式化：
    0.50 恰好等于门槛时算阳性，0.4999 显示成 0.50 仍然算阴性。
    Precision / Recall / F1 的分母为零时记 0。

    返回
    ----
    dict[str, dict[str, int | float | None]]
        - 五个标签：``tp, fp, tn, fn, precision, recall, f1, auroc, auprc``。
        - ``macro``：五个标签的逐项平均，字段
          ``precision, recall, f1, auroc, auprc, valid_ranking_labels``；
          排序指标只对有定义的类别求平均，全部无定义时为 ``None``。
        - ``micro``：把全部判断展平后重算，字段
          ``tp, fp, tn, fn, precision, recall, f1, auroc, auprc``。
        计数为 Python 整数；指标为 Python 浮点数，保留原精度不做舍入。
        某类只有一个真值类别时，该类的 AUROC 与 AUPRC 均记为 ``None``
        （导出为 JSON null），因为排序指标需要同时存在正例与负例。
    """
    truth, scores, th = _validate_inputs(y, p, thresholds)

    pred = scores >= th[None, :]
    tp = (pred & truth).sum(axis=0)
    fp = (pred & ~truth).sum(axis=0)
    tn = (~pred & ~truth).sum(axis=0)
    fn = (~pred & truth).sum(axis=0)

    per_label = {}
    for i, label in enumerate(LABELS):
        tp_i, fp_i, tn_i, fn_i = int(tp[i]), int(fp[i]), int(tn[i]), int(fn[i])
        precision = tp_i / (tp_i + fp_i) if (tp_i + fp_i) else 0.0
        recall = tp_i / (tp_i + fn_i) if (tp_i + fn_i) else 0.0
        denom = 2 * tp_i + fp_i + fn_i
        f1 = 2 * tp_i / denom if denom else 0.0
        auroc, auprc = _ranking_metrics(truth[:, i], scores[:, i])
        per_label[label] = {
            "tp": tp_i,
            "fp": fp_i,
            "tn": tn_i,
            "fn": fn_i,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auroc": auroc,
            "auprc": auprc,
        }

    valid_labels = [
        label for label in LABELS if per_label[label]["auroc"] is not None
    ]
    if valid_labels:
        macro_auroc = float(
            sum(per_label[label]["auroc"] for label in valid_labels)
            / len(valid_labels)
        )
        macro_auprc = float(
            sum(per_label[label]["auprc"] for label in valid_labels)
            / len(valid_labels)
        )
    else:
        macro_auroc = None
        macro_auprc = None
    macro = {
        "precision": float(
            sum(per_label[label]["precision"] for label in LABELS) / len(LABELS)
        ),
        "recall": float(
            sum(per_label[label]["recall"] for label in LABELS) / len(LABELS)
        ),
        "f1": float(sum(per_label[label]["f1"] for label in LABELS) / len(LABELS)),
        "auroc": macro_auroc,
        "auprc": macro_auprc,
        "valid_ranking_labels": len(valid_labels),
    }

    micro_tp = int(tp.sum())
    micro_fp = int(fp.sum())
    micro_tn = int(tn.sum())
    micro_fn = int(fn.sum())
    micro_precision = (
        micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) else 0.0
    )
    micro_recall = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) else 0.0
    micro_denom = 2 * micro_tp + micro_fp + micro_fn
    micro_f1 = 2 * micro_tp / micro_denom if micro_denom else 0.0
    micro_auroc, micro_auprc = _ranking_metrics(
        truth.reshape(-1), scores.reshape(-1)
    )
    micro = {
        "tp": micro_tp,
        "fp": micro_fp,
        "tn": micro_tn,
        "fn": micro_fn,
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
        "auroc": micro_auroc,
        "auprc": micro_auprc,
    }

    result = dict(per_label)
    result["macro"] = macro
    result["micro"] = micro
    return result
