"""Day02 A 小规模试跑 + Day03/Day04 A 完整训练入口。

- `--smoke`（仅 cnn）：32 条训练 + 8 条验证，1 个 epoch、batch 8（4 次更新），产物在 artifacts/day02/cnn/。
- 不带 `--smoke` 的 `--model cnn`：完整训练 17,084 条训练 + 2,146 条验证，12 个 epoch、batch 64，
  产物在 artifacts/cnn/（best.pt、config.json、normalization.json、val.csv、history.csv）。
- `--model cnn_weighted`：同样的数据、网络与训练预算，只把训练损失换成带 pos_weight 的
  BCEWithLogitsLoss（验证损失仍为未加权 BCE），产物在 artifacts/cnn_weighted/。
`--reload-only` 不重新训练，只重载已有产物并重算验证分数。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

import src.training as training
from src.data import (
    CLASSES,
    build_labeled_table,
    load_database,
    load_many_samples,
    load_statements,
    select_ids,
    split_ids,
)
from src.model import build_model

SEED = 42
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 0.001
STD_FLOOR = 1e-6
TRAIN_COUNT = 32
VAL_COUNT = 8
MAX_RELOAD_DIFF = 1e-5

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_ARTIFACT_DIR = Path("artifacts") / "day02" / "cnn"

FULL_TRAIN_COUNT = 17084
FULL_VAL_COUNT = 2146
FULL_DEFAULT_ARTIFACT_DIR = Path("artifacts") / "cnn"
FULL_WEIGHTED_DEFAULT_ARTIFACT_DIR = Path("artifacts") / "cnn_weighted"
FULL_WEIGHTED_MODEL = "cnn_weighted"
FULL_THREADS = 8
DATA_VERSION = "PTB-XL v1.0.3（records100 / 100 Hz / mV）"
BASELINE_MANIFEST = "baseline.sha256.json"
FULL_OUTPUTS = (
    "best.pt", "config.json", "normalization.json", "history.csv",
    "val_before_reload.csv", "val.csv", BASELINE_MANIFEST,
)

# Day04：任务书给出的训练集阳性数复查值（只做数据版本核对，不用于计算权重）
EXPECTED_TRAIN_POSITIVE_COUNTS = (7596, 4379, 4186, 3907, 2119)
# Day03 普通模型的五个交接文件 SHA256（Day04 训练前后核对未被改动）
DAY03_ARTIFACT_DIR = FULL_DEFAULT_ARTIFACT_DIR
DAY03_SHA256 = {
    "best.pt": "159A67F739359D6657B5E7CE2D1D12DC096205FBDA9BA352E3C00FCA9625A5C6",
    "config.json": "E77F98C4F4D90E772585C9E37C0FA2EBCE9A87DCEA4A06A54883AF8C3FE35A70",
    "normalization.json": "8C0435C55D394B8DAAD3144BD4E5AD85A6B1573EB60923D60CC1E118FF632229",
    "history.csv": "4697F79B55C2F6E2AF034BF3D4521FD8CC19CDAE69ECE45527B1AAF63AEB2316",
    "val.csv": "D14142CE93866491F311733200F8AD3F7B18E6016A818992519FCAF4E6ED43B8",
}

# 总览约定的表头，逐字一致
VAL_COLUMNS = (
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

ARCHITECTURE = {
    "name": "ECGCNN",
    "conv_blocks": [
        {"in_channels": 12, "out_channels": 16, "kernel_size": 7, "padding": 3, "pool": 2},
        {"in_channels": 16, "out_channels": 32, "kernel_size": 5, "padding": 2, "pool": 2},
        {"in_channels": 32, "out_channels": 64, "kernel_size": 3, "padding": 1, "pool": 2},
    ],
    "activation": "ReLU",
    "global_pool": "AdaptiveAvgPool1d(1)",
    "head": "Linear(64, 5)",
    "output": "logits",
}


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def compute_normalization(
    train_signals: np.ndarray, leads: list[str], *, std_floor: float = STD_FLOOR
) -> dict:
    """只用训练集计算每个导联的均值与总体标准差（ddof=0），标准差下限 clamp 并记录。"""
    x = np.asarray(train_signals, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != len(leads):
        raise ValueError(f"训练信号形状应为 [n, {len(leads)}, 1000]，实际为 {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("训练信号包含 NaN 或 Inf")
    if not (math.isfinite(std_floor) and std_floor > 0):
        raise ValueError("标准差下限必须是正的有限值")
    mean = x.mean(axis=(0, 2))
    std = x.std(axis=(0, 2), ddof=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("均值或标准差出现非有限值")
    std = np.maximum(std, std_floor)
    return {
        "leads": list(leads),
        "mean": [float(value) for value in mean.tolist()],
        "std": [float(value) for value in std.tolist()],
        "std_floor": float(std_floor),
    }


def validate_normalization(normalization: dict, leads: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """校验保存的标准化参数：字段齐全、导联顺序一致、长度 12、有限且不低于下限。"""
    if not isinstance(normalization, dict):
        raise ValueError("normalization 应为对象")
    for key in ("leads", "mean", "std", "std_floor"):
        if key not in normalization:
            raise ValueError(f"normalization 缺少字段：{key}")
    if list(normalization["leads"]) != list(leads):
        raise ValueError(
            f"导联顺序不一致：期望 {list(leads)}，实际 {normalization['leads']}"
        )
    n = len(leads)
    mean = np.asarray(normalization["mean"], dtype=np.float64)
    std = np.asarray(normalization["std"], dtype=np.float64)
    if mean.shape != (n,) or std.shape != (n,):
        raise ValueError(f"均值/标准差长度应为 {n}，实际为 {mean.shape} / {std.shape}")
    try:
        std_floor = float(normalization["std_floor"])
    except (TypeError, ValueError) as exc:
        raise ValueError("std_floor 应为数值") from exc
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and math.isfinite(std_floor)):
        raise ValueError("标准化参数存在非有限值")
    if std_floor <= 0:
        raise ValueError("std_floor 必须为正")
    if (std < std_floor).any():
        raise ValueError("标准差低于记录的下限")
    return mean, std


def normalize_signals(signals: np.ndarray, normalization: dict, *, leads: list[str]) -> np.ndarray:
    """用已保存的训练集参数只变换一次；不修改输入的原始波形。"""
    mean, std = validate_normalization(normalization, leads)
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != len(leads):
        raise ValueError(f"信号形状应为 [n, {len(leads)}, 1000]，实际为 {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("信号包含 NaN 或 Inf")
    normalized = (x - mean[None, :, None]) / std[None, :, None]
    return normalized.astype(np.float32)


def fit_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    batch_size: int = BATCH_SIZE,
) -> list[float]:
    """跑 1 个 epoch，返回每次参数更新的 loss；按编号顺序固定分批，不 shuffle。"""
    model.train()
    losses: list[float] = []
    for start in range(0, len(x_train), batch_size):
        xb = x_train[start : start + batch_size]
        yb = y_train[start : start + batch_size]
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            raise ValueError(f"损失不是有限值：{float(loss.item())}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def predict_scores(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """eval() + 禁用梯度，logits 只做一次 sigmoid，返回 [n, 5] float32 分数。"""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        scores = torch.sigmoid(logits)
    return scores.cpu().numpy().astype(np.float32)


def write_val_csv(path: Path, ecg_ids, y: np.ndarray, scores: np.ndarray) -> None:
    """按总览表头写出验证表：UTF-8、逗号分隔、无索引列、原始精度分数、不写阈值化结果。"""
    ecg_ids = [int(value) for value in ecg_ids]
    y = np.asarray(y)
    scores = np.asarray(scores)
    if len(ecg_ids) != len(y) or len(ecg_ids) != len(scores):
        raise ValueError("编号、标签、分数长度不一致")
    if y.shape[1:] != (len(CLASSES),) or scores.shape[1:] != (len(CLASSES),):
        raise ValueError("标签和分数应为 [n, 5]")
    if not np.isfinite(y).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("标签只能为 0 或 1")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("分数应为有限的 0–1 数值")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(VAL_COLUMNS)
        for ecg_id, y_row, p_row in zip(ecg_ids, y, scores):
            writer.writerow(
                [ecg_id, *[int(v) for v in y_row], *[repr(float(v)) for v in p_row]]
            )


def read_val_csv(path: Path) -> tuple[list[int], np.ndarray]:
    """读取验证表并校验表头；返回 (按 ecg_id 顺序的编号列表, [n, 5] 分数)。"""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if tuple(header or ()) != VAL_COLUMNS:
            raise ValueError(f"表头不符：期望 {list(VAL_COLUMNS)}，实际 {header}")
        rows = list(reader)
    for row in rows:
        if len(row) != len(VAL_COLUMNS):
            raise ValueError(f"行宽应为 {len(VAL_COLUMNS)}，实际为 {len(row)}")
    ids = [int(row[0]) for row in rows]
    probs = np.asarray(
        [[float(value) for value in row[6:11]] for row in rows], dtype=np.float64
    ).reshape(len(rows), len(CLASSES))
    return ids, probs


def max_abs_diff_by_id(
    before_ids: list[int],
    before_probs: np.ndarray,
    after_ids: list[int],
    after_probs: np.ndarray,
) -> float:
    """按 ecg_id 顺序比较两次分数，返回最大绝对差。"""
    if [int(v) for v in before_ids] != [int(v) for v in after_ids]:
        raise ValueError("两次结果的编号顺序不一致，不能按 id 比较")
    diff = np.abs(
        np.asarray(before_probs, dtype=np.float64) - np.asarray(after_probs, dtype=np.float64)
    )
    if not np.isfinite(diff).all():
        raise ValueError("分数差包含非有限值")
    return float(diff.max()) if diff.size else 0.0


def prepare_data(data_root: Path) -> dict:
    """集中读两张 CSV，选 32 条训练 + 8 条验证并读波形；先报就绪/缺失数，缺文件直接失败。"""
    database = load_database(data_root)
    statements = load_statements(data_root)
    table, labels = build_labeled_table(database, statements)
    train_ids = select_ids(table, labels, fold_min=1, fold_max=8, count=TRAIN_COUNT)
    val_ids = select_ids(table, labels, fold_min=9, fold_max=9, count=VAL_COUNT)

    by_id = {
        int(row["ecg_id"]): row
        for _, row in table.loc[table["ecg_id"].isin(train_ids + val_ids)].iterrows()
    }

    def ready_and_missing(ids: list[int]) -> tuple[int, int]:
        ready = 0
        missing = 0
        for ecg_id in ids:
            base = data_root / str(by_id[ecg_id]["filename_lr"])
            if all(Path(str(base) + suffix).is_file() for suffix in (".hea", ".dat")):
                ready += 1
            else:
                missing += 1
        return ready, missing

    train_ready, train_missing = ready_and_missing(train_ids)
    val_ready, val_missing = ready_and_missing(val_ids)
    print(f"训练 {train_ready}/{TRAIN_COUNT} 条文件齐全，缺失 {train_missing} 条")
    print(f"验证 {val_ready}/{VAL_COUNT} 条文件齐全，缺失 {val_missing} 条")
    if train_missing or val_missing:
        raise FileNotFoundError(
            f"缺少波形文件：训练缺 {train_missing} 条、验证缺 {val_missing} 条（不跳到其他记录）"
        )

    x_train, leads, y_train = load_many_samples(
        train_ids, data_root=data_root, database=database, statements=statements
    )
    x_val, val_leads, y_val = load_many_samples(
        val_ids, data_root=data_root, database=database, statements=statements
    )
    if val_leads != leads:
        raise ValueError(f"训练与验证的导联顺序不一致：{leads} vs {val_leads}")

    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "leads": leads,
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_smoke(data_root: Path, artifact_dir: Path) -> int:
    """从头试跑：1 个 epoch、共 4 次更新；保存 smoke.pt 和重载前的验证对照分数。"""
    started = time.perf_counter()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_data(data_root)
    train_ids = data["train_ids"]
    val_ids = data["val_ids"]
    leads = data["leads"]

    normalization = compute_normalization(data["x_train"], leads)
    _write_json(artifact_dir / "normalization.json", normalization)
    print(f"标准化：只用训练集 {TRAIN_COUNT} 条拟合（std_floor={STD_FLOOR:g}）")

    x_train = torch.from_numpy(
        normalize_signals(data["x_train"], normalization, leads=leads)
    )
    x_val = torch.from_numpy(
        normalize_signals(data["x_val"], normalization, leads=leads)
    )
    y_train = torch.from_numpy(data["y_train"].astype(np.float32))
    y_val = torch.from_numpy(data["y_val"].astype(np.float32))

    set_seed(SEED)
    model = build_model(n_leads=len(leads), n_classes=len(CLASSES))
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}

    losses = fit_epoch(model, optimizer, criterion, x_train, y_train, BATCH_SIZE)
    updates = len(losses)
    if updates != 4:
        raise ValueError(f"应为 4 次更新（32 条 / batch 8），实际为 {updates} 次")
    max_param_change = max(
        float((param.detach() - initial[name]).abs().max().item())
        for name, param in model.named_parameters()
    )
    elapsed = time.perf_counter() - started

    before_scores = predict_scores(model, x_val)
    write_val_csv(artifact_dir / "val_before_reload.csv", val_ids, data["y_val"], before_scores)

    torch.save(model.state_dict(), artifact_dir / "smoke.pt")
    config = {
        "run": "smoke",
        "model": "cnn",
        "architecture": ARCHITECTURE,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "device": "cpu",
        "torch_version": torch.__version__,
        "leads": leads,
        "labels": list(CLASSES),
        "selection": {
            "train": "官方 fold 1–8 且至少一个阳性标签，按数值型 ecg_id 升序取前 32 条",
            "val": "官方 fold 9 且至少一个阳性标签，按数值型 ecg_id 升序取前 8 条",
        },
        "train_ids": train_ids,
        "val_ids": val_ids,
        "updates": updates,
        "losses": losses,
        "max_parameter_change": max_param_change,
        "train_seconds": round(elapsed, 3),
    }
    _write_json(artifact_dir / "config.json", config)

    print(f"设备：cpu（torch {torch.__version__}）")
    print(f"更新次数：{updates}（epoch {EPOCHS}，batch {BATCH_SIZE}，32 条）")
    print("每次更新 loss：" + ", ".join(f"{value:.6f}" for value in losses))
    print(f"训练前后参数最大变化：{max_param_change:.6e}（>0 说明已更新）")
    print(f"重载前验证分数已写入 {artifact_dir / 'val_before_reload.csv'}")
    print(f"模型权重已保存 {artifact_dir / 'smoke.pt'}，训练耗时 {elapsed:.2f} 秒")
    print("下一步：python train.py --model cnn --smoke --reload-only --data-root data")
    return 0


def run_reload_only(data_root: Path, artifact_dir: Path) -> int:
    """新进程只重载产物：不重新训练，重算 8 条验证分数并与重载前结果按编号比较。"""
    needed = ("smoke.pt", "config.json", "normalization.json", "val_before_reload.csv")
    missing = [str(artifact_dir / name) for name in needed if not (artifact_dir / name).is_file()]
    if missing:
        print("缺少试跑产物：" + "、".join(missing))
        print("请先运行 python train.py --model cnn --smoke --data-root data")
        return 1

    started = time.perf_counter()
    config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    normalization = json.loads((artifact_dir / "normalization.json").read_text(encoding="utf-8"))
    if config.get("run") != "smoke" or config.get("model") != "cnn":
        raise ValueError("config.json 不是 cnn 的小规模试跑产物")
    if config.get("labels") != list(CLASSES):
        raise ValueError(f"config.json 的 labels 缺失或顺序不符，应为 {list(CLASSES)}")
    train_ids = [int(value) for value in config["train_ids"]]
    val_ids = [int(value) for value in config["val_ids"]]
    leads = list(config["leads"])

    print("重载模式：不重新训练，只读取 smoke.pt / config.json / normalization.json")
    data = prepare_data(data_root)
    if data["train_ids"] != train_ids or data["val_ids"] != val_ids:
        raise ValueError("本次选出的训练/验证编号与 config.json 不一致")
    if data["leads"] != leads:
        raise ValueError("导联顺序与 config.json 不一致")

    x_val = torch.from_numpy(normalize_signals(data["x_val"], normalization, leads=leads))
    model = build_model(n_leads=len(leads), n_classes=len(CLASSES))
    state = torch.load(artifact_dir / "smoke.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    after_scores = predict_scores(model, x_val)

    before_ids, before_probs = read_val_csv(artifact_dir / "val_before_reload.csv")
    if before_ids != val_ids:
        raise ValueError("重载前对照文件的编号顺序与本次验证编号不一致")
    max_diff = max_abs_diff_by_id(before_ids, before_probs, val_ids, after_scores)
    elapsed = time.perf_counter() - started
    print(f"重载前后最大绝对差：{max_diff:.3e}（上限 {MAX_RELOAD_DIFF:.0e}）")
    if not math.isfinite(max_diff) or max_diff > MAX_RELOAD_DIFF:
        print("重载结果与重载前不一致，未写入 val.csv。")
        return 1

    write_val_csv(artifact_dir / "val.csv", val_ids, data["y_val"], after_scores)
    print(f"已写出 {artifact_dir / 'val.csv'}（{len(val_ids)} 行数据，{len(VAL_COLUMNS)} 列）")
    print(f"重载耗时 {elapsed:.2f} 秒")
    return 0


# ---------------------------------------------------------------------------
# Day03 A：完整训练与重载
# ---------------------------------------------------------------------------


def _atomic_save_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_state_dict(state: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def prepare_full_data(data_root: Path) -> dict:
    """集中读两张 CSV：校验划分与患者隔离，确认 17,084/2,146 条文件齐全后读波形。"""
    database = load_database(data_root)
    statements = load_statements(data_root)
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    train_ids = ids["train"]
    val_ids = ids["val"]
    if len(train_ids) != FULL_TRAIN_COUNT or len(val_ids) != FULL_VAL_COUNT:
        raise ValueError(
            f"训练/验证有效记录数应为 {FULL_TRAIN_COUNT}/{FULL_VAL_COUNT}，"
            f"实际 {len(train_ids)}/{len(val_ids)}（请核对数据版本）"
        )
    lookup = table.set_index("ecg_id")
    train_patients = set(lookup.loc[train_ids, "patient_id"].tolist())
    val_patients = set(lookup.loc[val_ids, "patient_id"].tolist())
    if train_patients & val_patients:
        raise ValueError("训练集与验证集存在同一患者，不能训练")

    def ready_and_missing(id_list: list[int]) -> tuple[int, int]:
        ready = 0
        missing = 0
        for ecg_id in id_list:
            base = data_root / str(lookup.loc[ecg_id, "filename_lr"])
            if all(Path(str(base) + suffix).is_file() for suffix in (".hea", ".dat")):
                ready += 1
            else:
                missing += 1
        return ready, missing

    train_ready, train_missing = ready_and_missing(train_ids)
    val_ready, val_missing = ready_and_missing(val_ids)
    print(f"训练 {train_ready}/{len(train_ids)} 条文件齐全，缺失 {train_missing} 条")
    print(f"验证 {val_ready}/{len(val_ids)} 条文件齐全，缺失 {val_missing} 条")
    if train_missing or val_missing:
        raise FileNotFoundError(
            f"缺少波形文件：训练缺 {train_missing} 条、验证缺 {val_missing} 条；"
            "请先运行 python fetch_data.py --download 补齐缺项"
        )

    x_train, leads, y_train = load_many_samples(
        train_ids,
        data_root=data_root,
        database=database,
        statements=statements,
        progress_every=2000,
    )
    print(f"训练波形：shape={x_train.shape}，dtype={x_train.dtype}")
    x_val, val_leads, y_val = load_many_samples(
        val_ids,
        data_root=data_root,
        database=database,
        statements=statements,
        progress_every=600,
    )
    print(f"验证波形：shape={x_val.shape}，dtype={x_val.dtype}")
    if val_leads != leads:
        raise ValueError("训练与验证的导联顺序不一致")
    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "leads": leads,
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def _artifact_dir_conflict(artifact_dir: Path, model_name: str) -> str | None:
    """拒绝把某个模型写进另一个模型的正式目录（普通版与加权版互不混用）。"""
    resolved = Path(artifact_dir).resolve()
    if model_name == FULL_WEIGHTED_MODEL and resolved == FULL_DEFAULT_ARTIFACT_DIR.resolve():
        return "cnn_weighted 不能写入普通模型目录 artifacts/cnn"
    if model_name == "cnn" and resolved == FULL_WEIGHTED_DEFAULT_ARTIFACT_DIR.resolve():
        return "cnn 不能写入加权模型目录 artifacts/cnn_weighted"
    return None


def _baseline_hashes(directory: Path) -> dict[str, str]:
    digests = {}
    for name in DAY03_SHA256:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少普通模型文件：{path}，请先完成训练和重载")
        digests[name] = _sha256_file(path)
    return digests


def check_day03_artifacts(before: dict[str, str] | None = None) -> dict[str, str]:
    """原交接包使用发布值，本地重训使用普通模型重载成功时的清单。"""
    manifest = DAY03_ARTIFACT_DIR / BASELINE_MANIFEST
    expected = DAY03_SHA256
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(expected, dict) or expected.keys() != DAY03_SHA256.keys():
            raise ValueError(f"{manifest} 必须包含且仅包含普通模型五个文件的 SHA256")
    current = _baseline_hashes(DAY03_ARTIFACT_DIR)
    for name, digest in current.items():
        if digest != expected[name] or (before is not None and digest != before[name]):
            raise ValueError(f"普通模型文件 {name} 的 SHA256 与基线不一致")
    return current


def _verify_same_normalization(normalization: dict, leads: list[str]) -> None:
    """加权版标准化参数应与 Day03 普通版一致（同一批训练记录、同一代码路径）。"""
    ordinary_path = DAY03_ARTIFACT_DIR / "normalization.json"
    if not ordinary_path.is_file():
        raise FileNotFoundError(f"缺少 Day03 普通模型的标准化参数：{ordinary_path}")
    ordinary = json.loads(ordinary_path.read_text(encoding="utf-8"))
    validate_normalization(ordinary, leads)
    if (
        list(ordinary["leads"]) != list(leads)
        or list(ordinary["mean"]) != list(normalization["mean"])
        or list(ordinary["std"]) != list(normalization["std"])
        or float(ordinary["std_floor"]) != float(normalization["std_floor"])
    ):
        raise ValueError("加权模型标准化参数与 Day03 普通版不一致，先核对数据版本")


def _labels_for_ids(table, labels: np.ndarray, ids: list[int]) -> np.ndarray:
    """按给定编号顺序取出对应标签行（用于重载时独立复算 pos_weight）。"""
    lookup = {int(ecg_id): index for index, ecg_id in enumerate(table["ecg_id"])}
    rows = [labels[lookup[int(ecg_id)]] for ecg_id in ids]
    return np.vstack(rows).astype(np.int64)


def _run_full(data_root: Path, artifact_dir: Path, *, model_name: str, overwrite: bool) -> int:
    """12 个 epoch 完整训练；按验证集 macro AUROC 选最佳轮并保存独立 state_dict。"""
    started = time.perf_counter()
    artifact_dir = Path(artifact_dir)
    conflict = _artifact_dir_conflict(artifact_dir, model_name)
    if conflict:
        raise ValueError(conflict)
    # 重载成功前只有 val_before_reload.csv，中断时也可能只留下部分文件。
    existing = [name for name in FULL_OUTPUTS if (artifact_dir / name).exists()]
    if existing and not overwrite:
        print(f"已有训练产物：{artifact_dir}（{'、'.join(existing)}）")
        print("如需验证已有模型请用 --reload-only。确认覆盖重训才可使用 --overwrite。")
        return 1

    weighted = model_name == FULL_WEIGHTED_MODEL
    baseline = check_day03_artifacts() if weighted else None

    data = prepare_full_data(data_root)
    train_ids = data["train_ids"]
    val_ids = data["val_ids"]
    leads = data["leads"]

    normalization = compute_normalization(data["x_train"], leads)
    if weighted:
        _verify_same_normalization(normalization, leads)
    _atomic_save_json(artifact_dir / "normalization.json", normalization)
    print(
        f"标准化：只用训练集 {len(train_ids)} 条拟合（ddof=0，std_floor={STD_FLOOR:g}）"
        + ("；与 Day03 普通版一致" if weighted else "")
    )

    torch.set_num_threads(FULL_THREADS)
    x_train = torch.from_numpy(normalize_signals(data["x_train"], normalization, leads=leads))
    x_val = torch.from_numpy(normalize_signals(data["x_val"], normalization, leads=leads))
    y_train = torch.from_numpy(data["y_train"].astype(np.float32))
    y_val = torch.from_numpy(data["y_val"].astype(np.float32))

    positive_counts: list[int] | None = None
    pos_weight: list[float] | None = None
    if weighted:
        positive_counts, pos_weight = training.compute_pos_weight(
            data["y_train"], expected_counts=EXPECTED_TRAIN_POSITIVE_COUNTS
        )
        print(
            "训练集阳性数："
            + ", ".join(f"{label}={count}" for label, count in zip(CLASSES, positive_counts))
        )
        print(
            "pos_weight："
            + ", ".join(f"{label}={value:.6f}" for label, value in zip(CLASSES, pos_weight))
        )
        criterion_train = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device="cpu")
        )
        print("训练损失：BCEWithLogitsLoss(pos_weight=...)，只加权阳性项；验证损失：未加权 BCE")
    else:
        criterion_train = nn.BCEWithLogitsLoss()
    criterion_val = nn.BCEWithLogitsLoss()

    set_seed(training.SEED)
    model = build_model(n_leads=len(leads), n_classes=len(CLASSES))
    optimizer = Adam(model.parameters(), lr=training.LEARNING_RATE)

    history: list[dict] = []
    best_epoch = 0
    best_value = -math.inf
    best_scores: np.ndarray | None = None

    for epoch in range(1, training.EPOCHS + 1):
        epoch_started = time.perf_counter()
        train_result = training.train_one_epoch(
            model,
            optimizer,
            criterion_train,
            x_train,
            y_train,
            batch_size=training.BATCH_SIZE,
            seed=training.SEED + epoch - 1,
        )
        eval_result = training.evaluate_split(
            model, x_val, y_val, criterion_val, batch_size=training.BATCH_SIZE
        )
        value = training.macro_auroc(data["y_val"], eval_result["scores"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_result["mean_loss"],
                "val_loss": eval_result["mean_loss"],
                "val_macro_auroc": value,
            }
        )
        training.write_history_csv(artifact_dir / "history.csv", history)
        improved = value > best_value
        if improved:
            best_epoch = epoch
            best_value = value
            best_scores = eval_result["scores"].copy()
            _atomic_save_state_dict(
                {name: param.detach().cpu().clone() for name, param in model.state_dict().items()},
                artifact_dir / "best.pt",
            )
        print(
            f"第 {epoch}/{training.EPOCHS} 轮：train_loss={train_result['mean_loss']:.6f}，"
            f"val_loss={eval_result['mean_loss']:.6f}，val_macro_auroc={value:.6f}，"
            f"更新 {train_result['updates']} 次，耗时 {time.perf_counter() - epoch_started:.1f} 秒"
            + ("  ← 当前最佳，已保存 best.pt" if improved else ""),
            flush=True,
        )

    if best_scores is None:
        raise ValueError("没有任何一轮产生可保存的最佳分数")
    write_val_csv(artifact_dir / "val_before_reload.csv", val_ids, data["y_val"], best_scores)

    elapsed = time.perf_counter() - started
    config = {
        "run": "full",
        "model": model_name,
        "architecture": ARCHITECTURE,
        "labels": list(CLASSES),
        "leads": leads,
        "seed": training.SEED,
        "epochs": training.EPOCHS,
        "batch_size": training.BATCH_SIZE,
        "lr": training.LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "std_floor": STD_FLOOR,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "data_version": DATA_VERSION,
        "selection": {
            "train": "官方 fold 1–8 且至少一个阳性标签，按数值型 ecg_id 升序，全部记录",
            "val": "官方 fold 9 且至少一个阳性标签，按数值型 ecg_id 升序，全部记录",
        },
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "best_epoch": best_epoch,
        "best_macro_auroc": best_value,
        "train_seconds": round(elapsed, 1),
    }
    if weighted:
        config["train_positive_counts"] = [int(value) for value in positive_counts]
        config["pos_weight"] = [float(value) for value in pos_weight]
        config["train_loss"] = "BCEWithLogitsLoss(pos_weight=pos_weight，只加权阳性项，均值口径)"
        config["val_loss"] = "BCEWithLogitsLoss（未加权，便于横向比较，均值口径）"
        check_day03_artifacts(baseline)
        print("普通模型五个文件 SHA256 训练前后核对一致")
    _atomic_save_json(artifact_dir / "config.json", config)
    print(f"最佳轮：第 {best_epoch} 轮，val_macro_auroc={best_value:.6f}")
    print(f"完整训练耗时 {elapsed:.1f} 秒；产物目录 {artifact_dir}")
    print(f"下一步：python train.py --model {model_name} --reload-only --data-root data")
    return 0


def run_full_training(data_root: Path, artifact_dir: Path, *, overwrite: bool = False) -> int:
    """普通 CNN 完整训练（Day03 行为保持不变）。"""
    return _run_full(data_root, artifact_dir, model_name="cnn", overwrite=overwrite)


def run_weighted_training(data_root: Path, artifact_dir: Path, *, overwrite: bool = False) -> int:
    """加权 CNN 完整训练：只把训练损失换成 BCEWithLogitsLoss(pos_weight=...)。"""
    return _run_full(
        data_root, artifact_dir, model_name=FULL_WEIGHTED_MODEL, overwrite=overwrite
    )


def _run_full_reload(data_root: Path, artifact_dir: Path, *, model_name: str) -> int:
    """新进程只读最佳权重、配置和训练集标准化参数，重算完整验证集并核对后原子写出 val.csv。"""
    artifact_dir = Path(artifact_dir)
    conflict = _artifact_dir_conflict(artifact_dir, model_name)
    if conflict:
        raise ValueError(conflict)
    needed = ("best.pt", "config.json", "normalization.json", "val_before_reload.csv")
    missing = [name for name in needed if not (artifact_dir / name).is_file()]
    if missing:
        print(f"缺少完整训练产物：{artifact_dir}（缺 {'、'.join(missing)}）")
        print(f"请先运行 python train.py --model {model_name} --data-root data")
        return 1

    if model_name == "cnn" and not (artifact_dir / "history.csv").is_file():
        raise FileNotFoundError("缺少普通模型 history.csv，无法生成重载校验清单")
    started = time.perf_counter()
    config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    normalization = json.loads((artifact_dir / "normalization.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json 应为对象")
    config_leads = config.get("leads")
    if not isinstance(config_leads, list):
        raise ValueError("config.json 的 leads 缺失或不是列表")
    leads = [str(value) for value in config_leads]
    validate_normalization(normalization, leads)
    # 先做与数据无关的配置检查（模型类型/五类顺序/导联/样本数），错配立即拒绝、不读数据
    training.validate_full_config(
        config,
        leads=leads,
        train_count=FULL_TRAIN_COUNT,
        val_count=FULL_VAL_COUNT,
        expected_model=model_name,
    )

    database = load_database(data_root)
    statements = load_statements(data_root)
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    train_ids = ids["train"]
    val_ids = ids["val"]
    if len(train_ids) != FULL_TRAIN_COUNT or len(val_ids) != FULL_VAL_COUNT:
        raise ValueError(
            f"训练/验证有效记录数应为 {FULL_TRAIN_COUNT}/{FULL_VAL_COUNT}，"
            f"实际 {len(train_ids)}/{len(val_ids)}（请核对数据版本）"
        )
    if model_name == FULL_WEIGHTED_MODEL:
        train_labels = _labels_for_ids(table, labels, train_ids)
        positive_counts, pos_weight = training.compute_pos_weight(
            train_labels, expected_counts=EXPECTED_TRAIN_POSITIVE_COUNTS
        )
        training.validate_weighted_config(
            config,
            leads=leads,
            train_count=len(train_ids),
            val_count=len(val_ids),
            positive_counts=positive_counts,
            pos_weight=pos_weight,
        )

    print("重载模式：不重新训练，只读取 best.pt / config.json / normalization.json")
    x_val, val_leads, y_val = load_many_samples(
        val_ids,
        data_root=data_root,
        database=database,
        statements=statements,
        progress_every=600,
    )
    if val_leads != leads:
        raise ValueError("数据导联顺序与 config.json 不一致")

    x_val_t = torch.from_numpy(normalize_signals(x_val, normalization, leads=leads))
    model = build_model(n_leads=len(leads), n_classes=len(CLASSES))
    state = torch.load(artifact_dir / "best.pt", map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"best.pt 与模型结构不匹配：{exc}") from exc
    model.eval()
    after_scores = predict_scores(model, x_val_t)

    before_ids, before_probs = read_val_csv(artifact_dir / "val_before_reload.csv")
    if before_ids != val_ids:
        raise ValueError("重载前对照文件的编号顺序与本次验证编号不一致")
    max_diff = max_abs_diff_by_id(before_ids, before_probs, val_ids, after_scores)
    decisions = training.decision_diff_count(before_probs, after_scores)
    elapsed = time.perf_counter() - started
    print(f"重载前后最大绝对差：{max_diff:.3e}（上限 {MAX_RELOAD_DIFF:.0e}）")
    print(f"固定 0.50 判定差异：{decisions} 个")
    if not math.isfinite(max_diff) or max_diff > MAX_RELOAD_DIFF or decisions != 0:
        print("重载结果与最佳轮原分数不一致，未写出 val.csv。")
        return 1

    tmp_val = artifact_dir / "val.csv.tmp"
    write_val_csv(tmp_val, val_ids, y_val, after_scores)
    os.replace(tmp_val, artifact_dir / "val.csv")
    if model_name == "cnn":
        _atomic_save_json(artifact_dir / BASELINE_MANIFEST, _baseline_hashes(artifact_dir))
    print(
        f"已写出 {artifact_dir / 'val.csv'}（{len(val_ids)} 行数据，{len(VAL_COLUMNS)} 列），"
        f"重载耗时 {elapsed:.1f} 秒"
    )
    return 0


def run_full_reload_only(data_root: Path, artifact_dir: Path) -> int:
    return _run_full_reload(data_root, artifact_dir, model_name="cnn")


def run_weighted_reload_only(data_root: Path, artifact_dir: Path) -> int:
    return _run_full_reload(data_root, artifact_dir, model_name=FULL_WEIGHTED_MODEL)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="ECG-insight A：Day02 小规模试跑 + Day03/Day04 完整 CNN 训练与重载"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["cnn", "cnn_weighted"],
        help="模型名：cnn（普通）或 cnn_weighted（加权训练，只改训练损失）",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Day02 小规模试跑：32 条训练 / 8 条验证，1 epoch、batch 8（4 次更新）",
    )
    parser.add_argument(
        "--reload-only", action="store_true", help="不训练，只重载已有产物并重算验证分数"
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="数据目录（默认 data）")
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="产物目录（默认：--smoke 为 artifacts/day02/cnn；cnn 为 artifacts/cnn；cnn_weighted 为 artifacts/cnn_weighted）",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="完整训练时允许覆盖已有产物，包括未完成的训练"
    )
    args = parser.parse_args(argv)

    if args.model == FULL_WEIGHTED_MODEL and args.smoke:
        parser.error("cnn_weighted 不支持 --smoke（--smoke 仅用于 cnn 的 Day02 小规模试跑）")

    try:
        if args.smoke:
            artifact_dir = (
                Path(args.artifact_dir) if args.artifact_dir else DEFAULT_ARTIFACT_DIR
            )
            if args.reload_only:
                return run_reload_only(Path(args.data_root), artifact_dir)
            return run_smoke(Path(args.data_root), artifact_dir)
        if args.model == FULL_WEIGHTED_MODEL:
            artifact_dir = (
                Path(args.artifact_dir)
                if args.artifact_dir
                else FULL_WEIGHTED_DEFAULT_ARTIFACT_DIR
            )
            if args.reload_only:
                return run_weighted_reload_only(Path(args.data_root), artifact_dir)
            return run_weighted_training(
                Path(args.data_root), artifact_dir, overwrite=args.overwrite
            )
        artifact_dir = (
            Path(args.artifact_dir) if args.artifact_dir else FULL_DEFAULT_ARTIFACT_DIR
        )
        if args.reload_only:
            return run_full_reload_only(Path(args.data_root), artifact_dir)
        return run_full_training(Path(args.data_root), artifact_dir, overwrite=args.overwrite)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
