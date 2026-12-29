"""Day05/Day06 A：从本地产物生成报告素材（共现图、训练曲线、方法与统计文字）。

- 读取本地 summary.json、两套模型的 config.json / history.csv，以及（可选 --data-root）
  两张官方 CSV 计算按集合的统计；不训练、不推理、不联网、不改冻结文件。
- 输出到 --out 指定目录（默认 artifacts/day05/materials/A；Day06 用 --out artifacts/day06/materials/A）：
  cooccurrence.png、training_curves.png、train_loss_cnn.png、train_loss_cnn_weighted.png、
  label_distribution.png、split_label_rates.png、materials.md、README.txt。
- 未改图的旧用法保持：不传 --out 时仍写到 artifacts/day05/materials/A 同名文件。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import (  # noqa: E402
    build_labeled_table,
    load_database,
    load_statements,
    split_ids,
)

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "val_macro_auroc")
EXPECTED_SPLIT_COUNTS = {"train": 17084, "val": 2146, "test": 2158}
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
DEFAULT_SUMMARY = Path("artifacts") / "data" / "summary.json"
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUT_DIR = Path("artifacts") / "day05" / "materials" / "A"


def checked_best_epoch(name: str, rows: list[dict], config: dict) -> int:
    """日志按轮次升序，max 在并列时保留第一轮。"""
    if config.get("model") != name or config.get("epochs", len(rows)) != len(rows):
        raise ValueError(f"{name} 的模型名或训练轮数与日志不符")
    best = max(rows, key=lambda row: row["val_macro_auroc"])
    if (
        type(config.get("best_epoch")) is not int
        or config["best_epoch"] != best["epoch"]
        or config.get("best_macro_auroc") != best["val_macro_auroc"]
    ):
        raise ValueError(f"{name} 最佳轮或验证 Macro-AUROC 与日志不符")
    return best["epoch"]


def read_history(path: Path) -> list[dict]:
    """读取 history.csv；列缺失、轮次不从 1 连续、非有限值都直接报错。"""
    rows: list[dict] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"训练历史为空文件：{path}")
        missing_cols = [col for col in HISTORY_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"训练历史缺少列 {missing_cols}：{path}")
        for row in reader:
            try:
                parsed = {
                    "epoch": int(row["epoch"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "val_macro_auroc": float(row["val_macro_auroc"]),
                }
            except (TypeError, ValueError) as exc:
                raise ValueError(f"训练历史含无法解析的数值：{path}") from exc
            for key in ("train_loss", "val_loss", "val_macro_auroc"):
                if not math.isfinite(parsed[key]):
                    raise ValueError(f"训练历史 {key} 含非有限值：{path}")
            rows.append(parsed)
    if not rows:
        raise ValueError(f"训练历史为空：{path}")
    epochs = [item["epoch"] for item in rows]
    if epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"训练历史轮次应从 1 开始连续递增，实际为 {epochs}：{path}")
    return rows


def compute_split_stats(data_root) -> dict:
    """用两张官方 CSV 计算按集合的记录/患者/五类阳性率、标签数分布与患者交集。"""
    root = Path(data_root)
    database = load_database(root)
    statements = load_statements(root)
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    for name, expected in EXPECTED_SPLIT_COUNTS.items():
        if len(ids[name]) != expected:
            raise ValueError(
                f"{name} 有效记录数应为 {expected}，实际 {len(ids[name])}（请核对数据版本）"
            )
    lookup = {int(ecg_id): index for index, ecg_id in enumerate(table["ecg_id"])}
    stats: dict[str, dict] = {}
    patients: dict[str, set] = {}
    for name in ("train", "val", "test"):
        id_list = ids[name]
        y = labels[[lookup[ecg_id] for ecg_id in id_list]]
        counts = [int(v) for v in y.sum(axis=0).tolist()]
        records = len(id_list)
        patient_set = {
            lookup_patient
            for lookup_patient in table.loc[
                table["ecg_id"].isin(id_list), "patient_id"
            ].tolist()
        }
        patients[name] = patient_set
        stats[name] = {
            "records": records,
            "patients": len(patient_set),
            "positive_counts": counts,
            "positive_rates": [count / records for count in counts],
        }
    overlap = {
        f"{left}_{right}": len(patients[left] & patients[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    if any(overlap.values()):
        raise ValueError(f"训练/验证/测试患者集合存在交集：{overlap}")
    keep = labels.sum(axis=1) > 0
    kept_y = labels[keep]
    label_counts = kept_y.sum(axis=1)
    distribution = {
        int(n): int((label_counts == n).sum()) for n in range(1, len(LABELS) + 1)
    }
    return {
        "splits": stats,
        "label_count_distribution": distribution,
        "patient_overlap": overlap,
        "valid_records": int(keep.sum()),
    }


def _save(fig, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_cooccurrence(summary: dict, out_png: Path) -> None:
    matrix = np.asarray(summary["cooccurrence"], dtype=np.int64)
    labels = list(summary["labels"])
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Label")
    ax.set_ylabel("Label")
    ax.set_title(f"Label co-occurrence, valid records n={summary['after']['records']}")
    vmax = matrix.max()
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = int(matrix[row, col])
            color = "white" if value > vmax * 0.55 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    _save(fig, out_png)


def plot_curves(
    histories: dict[str, list[dict]],
    best_epochs: dict[str, int],
    out_png: Path,
) -> None:
    fig, (ax_loss, ax_auroc) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    colors = {"cnn": "#1f77b4", "cnn_weighted": "#d62728"}
    markers = {"cnn": "o", "cnn_weighted": "s"}
    for name, rows in histories.items():
        epochs = [row["epoch"] for row in rows]
        val_loss = [row["val_loss"] for row in rows]
        val_auroc = [row["val_macro_auroc"] for row in rows]
        color = colors.get(name, None)
        marker = markers.get(name, "o")
        ax_loss.plot(epochs, val_loss, marker=marker, color=color, label=name)
        ax_auroc.plot(epochs, val_auroc, marker=marker, color=color, label=name)
        best = best_epochs[name]
        best_row = next(row for row in rows if row["epoch"] == best)
        ax_loss.scatter([best], [best_row["val_loss"]], s=90, facecolors="none",
                        edgecolors=color, linewidths=1.6, zorder=5)
        ax_auroc.scatter([best], [best_row["val_macro_auroc"]], s=90, facecolors="none",
                         edgecolors=color, linewidths=1.6, zorder=5)
    ax_loss.set_title("Validation loss (unweighted BCE)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()
    ax_auroc.set_title("Validation macro-AUROC")
    ax_auroc.set_xlabel("Epoch")
    ax_auroc.set_ylabel("Macro-AUROC")
    ax_auroc.grid(alpha=0.3)
    ax_auroc.legend(loc="lower right")
    all_auroc = [row["val_macro_auroc"] for rows in histories.values() for row in rows]
    ax_auroc.set_ylim(min(all_auroc) - 0.005, max(all_auroc) + 0.02)
    best_lines = []
    for name in histories:
        best = best_epochs[name]
        best_row = next(row for row in histories[name] if row["epoch"] == best)
        best_lines.append(f"best {name}: e{best} ({best_row['val_macro_auroc']:.6f})")
    ax_auroc.text(
        0.02,
        0.97,
        "\n".join(best_lines),
        transform=ax_auroc.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "lightgray", "alpha": 0.9},
    )
    fig.suptitle(
        "Validation set (fold 9, n=2,146); train loss differs in scale and is not comparable",
        fontsize=9,
    )
    fig.tight_layout()
    _save(fig, out_png)


def plot_train_loss(rows: list[dict], best_epoch: int, model_name: str, out_png: Path) -> None:
    """每个模型单独一张训练损失图（不把两种口径的训练损失放在同一纵轴比较）。"""
    epochs = [row["epoch"] for row in rows]
    losses = [row["train_loss"] for row in rows]
    color = "#1f77b4" if model_name == "cnn" else "#d62728"
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    ax.plot(epochs, losses, marker="o", color=color, label=f"{model_name} training loss")
    ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.0)
    if model_name == "cnn":
        title = "Training loss per epoch — cnn (unweighted BCE)"
        note = f"best epoch by val macro-AUROC: {best_epoch}"
    else:
        title = "Training loss per epoch — cnn_weighted (pos_weight BCE)"
        note = f"best epoch by val macro-AUROC: {best_epoch}\nscale not comparable with unweighted loss"
    ax.set_title(title, fontsize=9)
    ax.text(
        0.98,
        0.95,
        note,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="dimgray",
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "lightgray", "alpha": 0.9},
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (epoch mean)")
    ax.set_xticks(epochs)
    ax.set_ylim(min(losses) - 0.02, max(losses) + 0.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, out_png)


def plot_label_distribution(summary: dict, label_counts: dict, out_png: Path) -> None:
    labels = list(summary["labels"])
    counts = [int(v) for v in summary["positive_counts"]]
    numbers = sorted(label_counts.keys())
    values = [int(label_counts[n]) for n in numbers]
    fig, (ax_bar, ax_cnt) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    bars = ax_bar.bar(labels, counts, color="#4c78a8")
    ax_bar.bar_label(bars, padding=2, fontsize=8)
    ax_bar.set_title(f"Positive counts per label (valid records n={summary['after']['records']})")
    ax_bar.set_xlabel("Label")
    ax_bar.set_ylabel("Records (positive)")
    ax_bar.grid(axis="y", alpha=0.3)
    bars2 = ax_cnt.bar([str(n) for n in numbers], values, color="#f58518")
    ax_cnt.bar_label(bars2, padding=2, fontsize=8)
    ax_cnt.set_title("Records by number of positive labels")
    ax_cnt.set_xlabel("Label count per record")
    ax_cnt.set_ylabel("Records")
    ax_cnt.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_png)


def plot_split_rates(split_stats: dict, out_png: Path) -> None:
    splits = ("train", "val", "test")
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    x = np.arange(len(LABELS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
    for offset, name in zip((-width, 0.0, width), splits):
        rates = [100.0 * rate for rate in split_stats["splits"][name]["positive_rates"]]
        bars = ax.bar(x + offset, rates, width, label=f"{name} (n={split_stats['splits'][name]['records']})",
                      color=colors[name])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    ax.set_xticks(x, LABELS)
    ax.set_xlabel("Label")
    ax.set_ylabel("Positive rate (%), denominator = records of split")
    ax.set_title("Positive rate per label and split (fold 1-8 / 9 / 10)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, out_png)


def build_materials_md(
    summary: dict,
    split_stats: dict,
    histories: dict[str, list[dict]],
    configs: dict[str, dict],
    best_epochs: dict[str, int],
) -> str:
    for name in ("cnn", "cnn_weighted"):
        if best_epochs[name] != checked_best_epoch(name, histories[name], configs[name]):
            raise ValueError(f"{name} 图示轮次与日志不符")
    best_text = (
        f"普通模型第 {best_epochs['cnn']} 轮，加权模型第 {best_epochs['cnn_weighted']} 轮"
    )
    splits = split_stats["splits"]
    train_pos = configs["cnn_weighted"].get("train_positive_counts", [])
    weights = configs["cnn_weighted"].get("pos_weight", [])
    lines = [
        "# Day06 A 方法与图注材料（与 Day05 同源，可引用）",
        "",
        "只由本地 `artifacts/` 与官方两张 CSV 的汇总生成，供组内写报告/PPT；不含逐条记录编号、分数或患者信息。",
        "",
        "## 0. 一句话结论",
        "",
        "普通与加权模型的训练损失口径不同（未加权 BCE vs 带 pos_weight 的 BCE），不能比较绝对高低；"
        f"验证损失均按未加权 BCE 计算。根据验证 Macro-AUROC 选出的最佳轮为{best_text}。"
        "曲线里的验证损失会波动，但选模依据是验证 macro-AUROC 这一条固定规则，不是“损失最低的那一轮”。",
        "",
        "## 1. 数据来源与划分（实测）",
        "",
        f"- 数据集：PTB-XL v1.0.3（100 Hz，`records100/`），官方 `ptbxl_database.csv` 与 `scp_statements.csv`。",
        f"- 元数据 {summary['before']['records']} 条记录 / {summary['before']['patients']} 名患者；"
        f"按 `scp_codes` 仅取 diagnostic=1 映射五类诊断超类取并集，排除 {summary['excluded_no_label']} 条无有效诊断类记录，"
        f"保留 {summary['after']['records']} 条 / {summary['after']['patients']} 人。",
        "",
        "| 集合 | fold | 记录数 | 患者数 | NORM 阳性率 | MI | STTC | CD | HYP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fold_text = {"train": "1–8", "val": "9", "test": "10"}
    for name in ("train", "val", "test"):
        info = splits[name]
        rates = " | ".join(f"{100.0 * rate:.2f}%" for rate in info["positive_rates"])
        lines.append(
            f"| {name} | {fold_text[name]} | {info['records']} | {info['patients']} | {rates} |"
        )
    overlap = split_stats["patient_overlap"]
    lines += [
        "",
        f"患者两两交集（人数）：train_val={overlap['train_val']}，train_test={overlap['train_test']}，val_test={overlap['val_test']}（均为 0，同一患者不跨集合）。",
        f"阳性数 per split：train={splits['train']['positive_counts']}，val={splits['val']['positive_counts']}，test={splits['test']['positive_counts']}；分母分别为各集合记录数。",
        "",
        "## 2. 有效记录的标签统计（分母 = 全部有效记录 "
        f"{summary['after']['records']}）",
        "",
        "| 类别 | 阳性数 | 占比 |",
        "|---|---:|---:|",
    ]
    for label, count, rate in zip(summary["labels"], summary["positive_counts"], summary["positive_rates"]):
        lines.append(f"| {label} | {count} | {rate * 100:.2f}% |")
    lines += [
        "",
        "五类占比之和可超过 100%，因为一条记录可同时有多个阳性标签（共现只说明同时有标注，不代表因果）。",
        "",
        "标签数分布（有效记录 " + str(split_stats["valid_records"]) + " 条）："
        + "；".join(
            f"{n} 个标签 {split_stats['label_count_distribution'].get(n, 0)} 条"
            for n in (1, 2, 3, 4)
        )
        + f"（合计 {sum(split_stats['label_count_distribution'].values())}）。",
        "",
        "多标签记录（≥2 个阳性）：" + str(summary["multi_label_records"]) + " 条。",
        "",
        "图：`cooccurrence.png`（共现热图，对角线=各类阳性数）、`label_distribution.png`（五类阳性数与标签数分布）、"
        "`split_label_rates.png`（按集合五类阳性率）。",
        "",
        "## 3. 方法段落（可直接引用）",
        "",
        "输入为 PTB-XL v1.0.3 的 100 Hz、12 导联、10 秒原始心电图（物理单位 mV，形状 [12, 1000]）。",
        "按官方 fold 划分，fold 1–8 训练、fold 9 验证、fold 10 测试，同一患者不跨集合。",
        "标准化参数只由训练集逐导联统计（总体均值与总体标准差，ddof=0，标准差下限 1e-6），推理/重载时复用同一组参数、只变换一次。",
        "模型为轻量一维 CNN：三个卷积块（通道 16/32/64，卷积核 7/5/3，ReLU，最大池化 2）→ 全局平均池化 → 线性层输出五个 logits（NORM, MI, STTC, CD, HYP），逐类 sigmoid。",
        "每轮使用完整验证集的连续分数计算 Macro-AUROC，按未舍入值选最佳轮，并列取较早轮次。",
        f"训练集阳性数：{', '.join(f'{l}={c}' for l, c in zip(LABELS, train_pos))}；"
        f"加权模型只在训练损失中给阳性项乘 pos_weight=(N−P)/P（N={splits['train']['records']:,}）："
        + ", ".join(f"{l}={w:.4f}" for l, w in zip(LABELS, weights))
        + "；普通模型与加权模型的验证损失都按未加权 BCE 计算。",
        "",
        "## 4. 训练环境、耗时与数据完整性",
        "",
        "下表取自各自的配置和训练日志。绘图过程未核验原始波形是否完整，也未核验冻结文件哈希。",
        "",
        "| 模型 | 轮数 | 最佳轮 | 设备 | 线程 | 批大小 | 耗时（秒） | Python / torch / NumPy |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for name in ("cnn", "cnn_weighted"):
        cfg = configs[name]
        lines.append(
            f"| {name} | {len(histories[name])} | {best_epochs[name]} | {cfg['device']} | "
            f"{cfg['threads']} | {cfg['batch_size']} | {cfg['train_seconds']} | "
            f"{cfg['python_version']} / {cfg['torch_version']} / {cfg['numpy_version']} |"
        )
    lines += [
        "",
        "## 5. 曲线与解读（图注）",
        "",
        f"- `training_curves.png`：左图为验证损失（未加权 BCE，fold 9，n={splits['val']['records']:,}），右图为验证 macro-AUROC；"
        f"圆圈标出最佳轮，{best_text}（cnn {configs['cnn']['best_macro_auroc']:.6f}，cnn_weighted {configs['cnn_weighted']['best_macro_auroc']:.6f}）。",
        f"- `train_loss_cnn.png` 与 `train_loss_cnn_weighted.png`：两张分开的训练损失图（横轴轮次，训练集 fold 1–8，n={splits['train']['records']:,}）。"
        "左/右图不能直接比较绝对高低：普通模型用未加权 BCE，加权模型给阳性项乘了 pos_weight。",
        "验证损失和 Macro-AUROC 衡量不同方面，最佳轮由后者确定。",
        "",
        "图均为 PNG、使用英文标注（避免字体缺字）；日志原件 `artifacts/cnn/history.csv`、`artifacts/cnn_weighted/history.csv` 留在本地。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Day05/Day06 A：生成报告素材（图、方法文字、统计）")
    parser.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="官方两张 CSV 所在目录（默认 data）")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)

    artifacts_root = Path(args.artifacts_root)
    out_dir = Path(args.out)
    summary_path = Path(args.summary)
    if not summary_path.is_file():
        raise FileNotFoundError(f"缺少汇总：{summary_path}（先运行 python prepare.py --summary）")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    split_stats = compute_split_stats(Path(args.data_root))
    configs: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {}
    best_epochs: dict[str, int] = {}
    for name in ("cnn", "cnn_weighted"):
        config = json.loads((artifacts_root / name / "config.json").read_text(encoding="utf-8"))
        configs[name] = config
        histories[name] = read_history(artifacts_root / name / "history.csv")
        best_epochs[name] = int(config["best_epoch"])

    # 图文同源。写出第一张图之前就拒绝不匹配的配置与训练记录。
    materials = build_materials_md(summary, split_stats, histories, configs, best_epochs)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cooccurrence(summary, out_dir / "cooccurrence.png")
    plot_curves(histories, best_epochs, out_dir / "training_curves.png")
    for name in ("cnn", "cnn_weighted"):
        plot_train_loss(
            histories[name], best_epochs[name], name, out_dir / f"train_loss_{name}.png"
        )
    plot_label_distribution(summary, split_stats["label_count_distribution"], out_dir / "label_distribution.png")
    plot_split_rates(split_stats, out_dir / "split_label_rates.png")
    (out_dir / "materials.md").write_text(
        materials,
        encoding="utf-8",
    )
    (out_dir / "README.txt").write_text(
        "Day06 A 报告素材（本地，仅组内使用；与 Day05 同源日志复绘）\n"
        "- materials.md：来源与集合统计（记录数/患者数/五类阳性率/患者交集）、标签数分布、方法段落、环境与耗时、图注与解读\n"
        "- cooccurrence.png：五类共现热图（对角线=各类阳性数）\n"
        "- training_curves.png：验证损失与验证 macro-AUROC（两模型同口径，圆圈标记最佳轮）\n"
        "- train_loss_cnn.png / train_loss_cnn_weighted.png：两张分开的训练损失图（口径不同，不比较绝对高低）\n"
        "- label_distribution.png：五类阳性数与标签数分布\n"
        "- split_label_rates.png：按集合的五类阳性率（分母为该集合记录数）\n"
        "注意：验证曲线不能称作训练损失；重新训练生成的新权重不能混入原冻结版本；绘图依赖 matplotlib 需单独安装。\n",
        encoding="utf-8",
    )
    print(f"已生成报告素材到 {out_dir}（materials.md 与 6 张 PNG、README.txt）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
