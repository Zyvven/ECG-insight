"""C 角色评估函数（Day01 第一轮）。

五个标签顺序固定为 NORM, MI, STTC, CD, HYP。对每类按原始分数做
``p >= threshold`` 判定，再统计混淆矩阵计数与 Precision / Recall / F1。
"""

from __future__ import annotations

import numpy as np

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")


def _validate_inputs(y, p, thresholds):
    y_arr = np.asarray(y)
    p_arr = np.asarray(p)
    th_arr = np.asarray(thresholds, dtype=float)

    if y_arr.ndim != 2 or y_arr.shape[1] != len(LABELS):
        raise ValueError(
            f"y 必须是 [N,{len(LABELS)}] 的二值数组，实际形状为 {y_arr.shape}"
        )
    if p_arr.shape != y_arr.shape:
        raise ValueError(
            f"p 的形状必须与 y 相同，y 为 {y_arr.shape}，p 为 {p_arr.shape}"
        )
    if th_arr.shape != (len(LABELS),):
        raise ValueError(
            f"thresholds 必须包含 {len(LABELS)} 个门槛，实际形状为 {th_arr.shape}"
        )
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("y 只能包含 0/1 二值真值")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("p 中不能包含 NaN 或 inf")
    if not np.all((p_arr >= 0) & (p_arr <= 1)):
        raise ValueError("p 必须落在 [0, 1] 内")
    if not np.all(np.isfinite(th_arr)):
        raise ValueError("thresholds 中不能包含 NaN 或 inf")
    if not np.all((th_arr >= 0) & (th_arr <= 1)):
        raise ValueError("thresholds 必须落在 [0, 1] 内")

    return y_arr.astype(bool), p_arr.astype(float), th_arr


def score_labels(y, p, thresholds):
    """按固定标签顺序统计二值预测的混淆矩阵计数与指标。

    参数
    ----
    y : array_like, shape (N, 5)
        五个标签的二值真值，只能取 0/1。
    p : array_like, shape (N, 5)
        五个标签的模型分数，必须有限且落在 [0, 1] 内。
    thresholds : array_like, shape (5,)
        五个标签各自的门槛，必须有限且落在 [0, 1] 内。

    判定约定
    --------
    对每列按原始数值做 ``p >= threshold``，先判断再格式化：
    0.50 恰好等于门槛时算阳性，0.4999 显示成 0.50 仍然算阴性。

    返回
    ----
    dict[str, dict[str, int | float]]
        以标签名为键，每项含 ``tp, fp, tn, fn, precision, recall, f1``。
        计数为整数；指标保留原精度，不做舍入。
        分母为零时按 0 处理：tp+fp=0 时 precision 记 0，
        tp+fn=0 时 recall 记 0，2*tp+fp+fn=0 时 f1 记 0。
    """
    truth, scores, th = _validate_inputs(y, p, thresholds)

    pred = scores >= th[None, :]
    tp = (pred & truth).sum(axis=0)
    fp = (pred & ~truth).sum(axis=0)
    tn = (~pred & ~truth).sum(axis=0)
    fn = (~pred & truth).sum(axis=0)

    result = {}
    for i, label in enumerate(LABELS):
        tp_i, fp_i, tn_i, fn_i = int(tp[i]), int(fp[i]), int(tn[i]), int(fn[i])
        precision = tp_i / (tp_i + fp_i) if (tp_i + fp_i) else 0.0
        recall = tp_i / (tp_i + fn_i) if (tp_i + fn_i) else 0.0
        denom = 2 * tp_i + fp_i + fn_i
        f1 = 2 * tp_i / denom if denom else 0.0
        result[label] = {
            "tp": tp_i,
            "fp": fp_i,
            "tn": tn_i,
            "fn": fn_i,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return result
