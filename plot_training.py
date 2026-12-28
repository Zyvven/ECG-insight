"""Day05 A：从本地产物生成报告素材（共现图、训练曲线、方法与统计文字）。

输出到 artifacts/day05/materials/A/：cooccurrence.png、training_curves.png、materials.md、README.txt。
只读取本地汇总/历史/配置，不训练、不推理、不联网。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
DEFAULT_SUMMARY = Path("artifacts") / "data" / "summary.json"
DEFAULT_OUT_DIR = Path("artifacts") / "day05" / "materials" / "A"


def read_history(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "val_macro_auroc": float(row["val_macro_auroc"]),
                }
            )
    if not rows:
        raise ValueError(f"训练历史为空：{path}")
    return rows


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
    ax.set_title(
        f"Label co-occurrence, valid records n={summary['after']['records']}"
    )
    vmax = matrix.max()
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = int(matrix[row, col])
            color = "white" if value > vmax * 0.55 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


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
        ax_auroc.annotate(
            f"best e{best}: {best_row['val_macro_auroc']:.6f}",
            xy=(best, best_row["val_macro_auroc"]),
            xytext=(-8, 10 if name == "cnn_weighted" else -16),
            textcoords="offset points",
            fontsize=8,
            ha="right",
            color=color,
        )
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
    fig.suptitle(
        "cnn (ordinary) vs cnn_weighted; train loss differs in scale and is not comparable",
        fontsize=9,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def build_materials_md(
    summary: dict,
    histories: dict[str, list[dict]],
    configs: dict[str, dict],
    best_epochs: dict[str, int],
) -> str:
    counts = summary["positive_counts"]
    rates = summary["positive_rates"]
    splits = summary["splits"]
    train_pos = configs["cnn_weighted"].get("train_positive_counts", [])
    weights = configs["cnn_weighted"].get("pos_weight", [])
    lines = [
        "# Day05 A 报告素材（方法、统计与拟合曲线）",
        "",
        "以下内容只由本地 `artifacts/` 与官方两张 CSV 的汇总生成，仅供组内写报告/PPT；不含逐条记录编号、分数或患者信息。",
        "",
        "## 1. 数据来源与划分",
        "",
        "- 数据集：PTB-XL v1.0.3（100 Hz，`records100/`），官方提供 `ptbxl_database.csv` 与 `scp_statements.csv`。",
        f"- 元数据共 {summary['before']['records']} 条记录、{summary['before']['patients']} 名患者；按 `scp_codes` 仅取 diagnostic=1 并映射到五类诊断超类取并集，排除 {summary['excluded_no_label']} 条无有效诊断类的记录后保留 {summary['after']['records']} 条、{summary['after']['patients']} 名患者。",
        f"- 官方 fold 划分（按 `ecg_id` 升序；同一患者不跨集合）：训练 fold 1–8 {splits['train']['records']} 条 / {splits['train']['patients']} 人；验证 fold 9 {splits['val']['records']} 条 / {splits['val']['patients']} 人；测试 fold 10 {splits['test']['records']} 条 / {splits['test']['patients']} 人。",
        f"- 多标签记录（至少 2 个阳性类）：{summary['multi_label_records']} 条。",
        "",
        "## 2. 有效记录的标签统计（分母 = 保留记录数 "
        f"{summary['after']['records']}）",
        "",
        "| 类别 | 阳性数 | 占比 |",
        "|---|---:|---:|",
    ]
    for label, count, rate in zip(summary["labels"], counts, rates):
        lines.append(f"| {label} | {count} | {rate * 100:.2f}% |")
    lines += [
        "",
        "五类占比之和可超过 100%，因为一条记录可同时有多个阳性标签。",
        "",
        "共现图见 `cooccurrence.png`（对角线等于各类阳性数，矩阵对称）。",
        "",
        "## 3. 方法段落（可直接引用）",
        "",
        "输入为 PTB-XL v1.0.3 的 100 Hz、12 导联、10 秒原始心电图（物理单位 mV，形状 [12, 1000]）。",
        "按官方 fold 划分训练（fold 1–8）与验证（fold 9），标准化参数仅由训练集逐导联统计（总体均值与总体标准差，ddof=0，标准差下限 1e-6），验证集只复用该参数变换一次。",
        "模型为轻量一维卷积神经网络：三个卷积块（通道 16/32/64，卷积核 7/5/3，ReLU，最大池化 2），随后全局平均池化与线性层输出五个 logits，对应标签顺序 NORM、MI、STTC、CD、HYP。",
        "训练使用 Adam（学习率 0.001）、批大小 64、12 个轮次、固定随机种子 42（第 k 轮打乱用 42+k−1，保留最后不足一批）；每轮在完整验证集上以连续分数计算 macro-AUROC，按未舍入值选最佳轮（并列取较早轮）。",
        "普通模型 `cnn` 使用未加权 BCEWithLogitsLoss；加权模型 `cnn_weighted` 仅在训练损失中为五类阳性样本设置 `pos_weight = (N − P)/P`（N 为训练记录数 17084，P 为该类训练集阳性数），只加权阳性项，验证损失仍为未加权 BCE。",
        "因此两个模型的训练损失数值不可直接比较，横向比较应看验证损失（同一未加权口径）、验证 macro-AUROC 与固定/调优阈值下的分类指标；推理分数为 logits 经一次 sigmoid 后的概率，按原值 `p ≥ threshold` 判定。",
        "",
        f"本周实测训练集阳性数：{', '.join(f'{l}={c}' for l, c in zip(LABELS, train_pos))}；对应 pos_weight：{', '.join(f'{l}={w:.4f}' for l, w in zip(LABELS, weights))}。",
        "",
        "## 4. 拟合曲线与最佳轮",
        "",
        "曲线见 `training_curves.png`（同口径：验证损失为未加权 BCE，验证 macro-AUROC 为连续分数；星标为最佳轮）。",
        "",
        "| 模型 | 最佳轮 | 验证 macro-AUROC | 训练耗时（秒） | 设备 | 线程 | 批大小 |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for name in ("cnn", "cnn_weighted"):
        config = configs[name]
        lines.append(
            f"| {name} | {best_epochs[name]} | {config['best_macro_auroc']:.6f} | "
            f"{config['train_seconds']} | {config['device']} | {config['threads']} | {config['batch_size']} |"
        )
    lines += [
        "",
        "每轮明细见 `artifacts/cnn/history.csv` 与 `artifacts/cnn_weighted/history.csv`（仅本地）。",
        "",
        "## 5. 环境与数据完整性",
        "",
        f"- Python {configs['cnn']['python_version']}，torch {configs['cnn']['torch_version']}，numpy {configs['cnn']['numpy_version']}，Windows x64，CPU {configs['cnn']['threads']} 线程。",
        "- 训练与验证共 19,230 对 100 Hz 文件、测试 fold 10 共 2,158 对文件均已从官方来源补齐并校验（12 导联、100 Hz、1000 点、mV、有限值、导联顺序一致）。",
        "- 四组实验编号：A1=cnn+fixed(0.50)、A2=cnn+tuned、B1=cnn_weighted+fixed(0.50)、B2=cnn_weighted+tuned；两套模型各只做一次正式测试推理，由 C 用两套阈值评分。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Day05 A：生成报告素材（图、方法文字、统计）")
    parser.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)

    artifacts_root = Path(args.artifacts_root)
    out_dir = Path(args.out)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    configs: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {}
    best_epochs: dict[str, int] = {}
    for name in ("cnn", "cnn_weighted"):
        config = json.loads((artifacts_root / name / "config.json").read_text(encoding="utf-8"))
        configs[name] = config
        histories[name] = read_history(artifacts_root / name / "history.csv")
        best_epochs[name] = int(config["best_epoch"])

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cooccurrence(summary, out_dir / "cooccurrence.png")
    plot_curves(histories, best_epochs, out_dir / "training_curves.png")
    (out_dir / "materials.md").write_text(
        build_materials_md(summary, histories, configs, best_epochs), encoding="utf-8"
    )
    (out_dir / "README.txt").write_text(
        "Day05 A 报告素材（本地，仅组内使用）\n"
        "- materials.md：数据来源、统计表、方法段落、拟合曲线说明、环境\n"
        "- cooccurrence.png：有效记录五类标签共现热图（对角线=各类阳性数）\n"
        "- training_curves.png：普通/加权模型的验证损失与验证 macro-AUROC 曲线（同口径，星标最佳轮）\n"
        "注意：普通训练损失（未加权 BCE）与加权训练损失（pos_weight）数值不可直接比较，图中只画同口径的验证指标。\n",
        encoding="utf-8",
    )
    print(f"已生成报告素材到 {out_dir}：materials.md、cooccurrence.png、training_curves.png、README.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
