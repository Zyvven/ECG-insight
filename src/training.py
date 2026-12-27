"""Day03 A：完整训练的纯函数（训练循环、验证、macro AUROC、选模与历史表）。

约定：种子 42、12 个 epoch、batch 64、Adam 学习率 0.001、BCEWithLogitsLoss；
训练集按种子打乱（第 k 轮用 seed+k-1），验证集按编号升序；
每轮在完整验证集上计算连续分数的 macro AUROC，取未舍入值最高的一轮，
完全并列时取较早轮次；训练用 logits，导出分数时才做一次 sigmoid。
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np
import torch

from src.metrics import LABELS, score_labels

SEED = 42
EPOCHS = 12
BATCH_SIZE = 64
LEARNING_RATE = 0.001
STD_FLOOR = 1e-6
THRESHOLD = 0.5
FIXED_THRESHOLDS = np.full(len(LABELS), THRESHOLD, dtype=float)

HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "val_macro_auroc")


def macro_auroc(y, scores) -> float:
    """用 C 的 score_labels 取 macro.auroc；有效排序类别不足 5 或无定义时报错。"""
    result = score_labels(np.asarray(y), np.asarray(scores), FIXED_THRESHOLDS)
    macro = result["macro"]
    if macro["valid_ranking_labels"] != len(LABELS) or macro["auroc"] is None:
        raise ValueError(
            f"macro AUROC 无定义：有效排序类别 {macro['valid_ranking_labels']}/{len(LABELS)}"
        )
    value = float(macro["auroc"])
    if not math.isfinite(value):
        raise ValueError("macro AUROC 不是有限值")
    return value


def train_one_epoch(
    model,
    optimizer,
    criterion,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> dict:
    """跑 1 个 epoch：按种子打乱，保留最后不足一批；返回更新次数与按样本数加权的平均损失。"""
    if batch_size < 1:
        raise ValueError("batch_size 至少为 1")
    n = int(len(x_train))
    if n == 0:
        raise ValueError("训练集为空")
    if len(y_train) != n:
        raise ValueError("训练输入与标签数量不一致")

    model.train()
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    order = torch.randperm(n, generator=generator)

    total_loss = 0.0
    updates = 0
    batches: list[dict] = []
    for start in range(0, n, batch_size):
        index = order[start : start + batch_size]
        xb = x_train[index]
        yb = y_train[index]
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            raise ValueError(f"训练损失不是有限值：{float(loss.item())}")
        loss.backward()
        optimizer.step()
        batch_loss = float(loss.item())
        total_loss += batch_loss * len(index)
        updates += 1
        batches.append({"size": int(len(index)), "loss": batch_loss})

    return {
        "epoch_samples": n,
        "updates": updates,
        "mean_loss": total_loss / n,
        "batches": batches,
    }


def evaluate_split(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion,
    *,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """eval() + 禁用梯度，按顺序覆盖全部分批；返回 sigmoid 分数与按样本数加权的平均损失。"""
    n = int(len(x))
    if n == 0:
        raise ValueError("评估集为空")
    if len(y) != n:
        raise ValueError("评估输入与标签数量不一致")
    model.eval()
    scores_list: list[np.ndarray] = []
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise ValueError(f"验证损失不是有限值：{float(loss.item())}")
            total_loss += float(loss.item()) * len(xb)
            scores_list.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))

    scores = np.concatenate(scores_list, axis=0)
    if scores.shape != (n, len(LABELS)):
        raise ValueError(f"验证分数形状应为 [{n}, {len(LABELS)}]，实际 {scores.shape}")
    return {"scores": scores, "mean_loss": total_loss / n, "samples": n}


def select_best(history: list[dict]) -> tuple[int, float]:
    """返回 (最佳轮次, 最佳 macro AUROC)：未舍入值最高，完全并列取较早轮次。"""
    if not history:
        raise ValueError("history 为空，无法选择最佳轮次")
    epochs = [int(item["epoch"]) for item in history]
    if len(set(epochs)) != len(epochs) or epochs != sorted(epochs):
        raise ValueError("history 的 epoch 必须唯一且升序")
    best_epoch = 0
    best_value = -math.inf
    for item in history:
        value = float(item["val_macro_auroc"])
        if not math.isfinite(value):
            raise ValueError("val_macro_auroc 含非有限值")
        if value > best_value:
            best_epoch = int(item["epoch"])
            best_value = value
    return best_epoch, best_value


def write_history_csv(path: Path, history: list[dict]) -> None:
    """每轮一行写入 UTF-8 历史表：epoch, train_loss, val_loss, val_macro_auroc（原始精度）。"""
    if not history:
        raise ValueError("history 为空，无法写入历史表")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    previous_epoch = 0
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HISTORY_COLUMNS)
        for item in history:
            epoch = int(item["epoch"])
            if epoch != previous_epoch + 1:
                raise ValueError(f"history 轮次应从 1 开始连续递增，实际出现 {epoch}")
            previous_epoch = epoch
            train_loss = float(item["train_loss"])
            val_loss = float(item["val_loss"])
            auroc = float(item["val_macro_auroc"])
            if not (
                math.isfinite(train_loss)
                and math.isfinite(val_loss)
                and math.isfinite(auroc)
            ):
                raise ValueError("history 含非有限值")
            writer.writerow(
                [epoch, repr(train_loss), repr(val_loss), repr(auroc)]
            )
    os.replace(tmp, path)


def decision_diff_count(before_scores, after_scores, *, threshold: float = THRESHOLD) -> int:
    """固定门槛下两次分数判定不一致的标签个数（逐记录、逐标签比较 p >= threshold）。"""
    before = np.asarray(before_scores, dtype=np.float64)
    after = np.asarray(after_scores, dtype=np.float64)
    if before.shape != after.shape:
        raise ValueError(f"两次分数形状不一致：{before.shape} vs {after.shape}")
    for name, arr in (("重载前", before), ("重载后", after)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} 分数含非有限值")
        if (arr < 0).any() or (arr > 1).any():
            raise ValueError(f"{name} 分数应落在 [0, 1] 内")
    return int(np.sum((before >= threshold) != (after >= threshold)))


def compute_pos_weight(
    labels, *, expected_counts=None
) -> tuple[list[int], list[float]]:
    """按训练标签逐列计算阳性数 P 与 pos_weight=(N-P)/P。

    要求标签只能是 0/1、每一类都有正例与负例、权重为正的有限值；
    expected_counts 只用于核对数据版本（如任务书给出的复查值），不参与计算。
    """
    y = np.asarray(labels)
    if y.ndim != 2 or y.shape[0] == 0 or y.shape[1] != len(LABELS):
        raise ValueError(f"训练标签应为 [N, {len(LABELS)}]，实际为 {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("训练标签只能为 0/1 二值")
    n = int(y.shape[0])
    counts: list[int] = []
    weights: list[float] = []
    for index, label in enumerate(LABELS):
        positives = int(y[:, index].astype(np.int64).sum())
        if positives <= 0 or positives >= n:
            raise ValueError(
                f"{label} 在训练集中缺少正例或负例（阳性 {positives}/{n} 条），无法计算 pos_weight"
            )
        counts.append(positives)
        weight = (n - positives) / positives
        if not (math.isfinite(weight) and weight > 0):
            raise ValueError(f"{label} 的 pos_weight 不是正的有限值")
        weights.append(float(weight))
    if expected_counts is not None and [int(v) for v in expected_counts] != counts:
        raise ValueError(
            f"训练集阳性数与预期不一致：计算 {counts}，预期 {list(expected_counts)}（请核对数据版本）"
        )
    return counts, weights


def validate_weighted_config(
    config: dict,
    *,
    leads: list[str],
    train_count: int,
    val_count: int,
    positive_counts: list[int],
    pos_weight: list[float],
) -> None:
    """加权模型配置校验：在完整配置基础上核对 train_positive_counts 与 pos_weight。"""
    validate_full_config(
        config,
        leads=leads,
        train_count=train_count,
        val_count=val_count,
        expected_model="cnn_weighted",
    )
    for key in ("train_positive_counts", "pos_weight"):
        if key not in config:
            raise ValueError(f"config.json 缺少字段：{key}")
    counts_cfg = config["train_positive_counts"]
    weights_cfg = config["pos_weight"]
    if not isinstance(counts_cfg, list) or not isinstance(weights_cfg, list):
        raise ValueError("config.json 的 train_positive_counts/pos_weight 应为数组")
    if len(counts_cfg) != len(LABELS) or len(weights_cfg) != len(LABELS):
        raise ValueError(
            f"train_positive_counts/pos_weight 长度应为 {len(LABELS)}，"
            f"实际 {len(counts_cfg)}/{len(weights_cfg)}"
        )
    try:
        counts = [int(value) for value in counts_cfg]
        weights = [float(value) for value in weights_cfg]
    except (TypeError, ValueError) as exc:
        raise ValueError("train_positive_counts/pos_weight 含非数值") from exc
    if counts != [int(value) for value in positive_counts]:
        raise ValueError(
            f"config.json 的 train_positive_counts 与当前训练数据不一致：{counts} vs {list(positive_counts)}"
        )
    for got, want, label in zip(weights, pos_weight, LABELS):
        if not (math.isfinite(got) and got > 0):
            raise ValueError(f"{label} 的 pos_weight 不是正的有限值")
        if not math.isclose(got, float(want), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"config.json 的 {label} pos_weight 与当前训练数据不一致：{got} vs {want}"
            )


def validate_full_config(
    config: dict,
    *,
    leads: list[str],
    train_count: int,
    val_count: int,
    expected_model: str = "cnn",
) -> None:
    """重载/推理前校验 config.json：运行模式、模型、五类顺序、导联与关键字段。"""
    if not isinstance(config, dict):
        raise ValueError("config.json 应为对象")
    required = (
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
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("config.json 缺少字段：" + ", ".join(missing))
    if config["run"] != "full":
        raise ValueError(f"config.json 的 run 应为 full，实际为 {config['run']!r}")
    if config["model"] != expected_model:
        raise ValueError(
            f"config.json 的 model 应为 {expected_model}，实际为 {config['model']!r}"
        )
    if config["labels"] != list(LABELS):
        raise ValueError(f"config.json 的 labels 缺失或顺序不符，应为 {list(LABELS)}")
    if config["leads"] != list(leads):
        raise ValueError(f"config.json 的 leads 与数据不一致：应为 {list(leads)}，实际 {config['leads']}")
    if int(config["train_count"]) != int(train_count) or int(config["val_count"]) != int(val_count):
        raise ValueError(
            f"config.json 的样本数（{config['train_count']}/{config['val_count']}）"
            f"与当前数据（{train_count}/{val_count}）不一致"
        )
    epochs = int(config["epochs"])
    best_epoch = int(config["best_epoch"])
    if epochs < 1 or not 1 <= best_epoch <= epochs:
        raise ValueError(f"config.json 的 epochs/best_epoch 不合法：{epochs}/{best_epoch}")
    if int(config["batch_size"]) < 1:
        raise ValueError("config.json 的 batch_size 不合法")
    best_value = float(config["best_macro_auroc"])
    if not math.isfinite(best_value):
        raise ValueError("config.json 的 best_macro_auroc 不是有限值")
