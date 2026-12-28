"""Day05 A：冻结模型核验与正式测试推理的纯函数。

- 核验 artifacts/day04/manifest.json（固定 SHA256）与清单 12 项文件哈希，不重新生成清单。
- 加载两套已冻结模型（cnn / cnn_weighted），检查配置、标签、导联、标准化参数与权重，
  严格匹配、拒绝两套目录对调；测试入口不使用 val_before_reload.csv，也不加载训练集波形。
- 两套模型各自从同一批原始 mV 波形开始，各用自己的训练集标准化参数只变换一次；
  CPU、eval、禁用梯度、batch 64（尾批保留），输出五个单次 sigmoid 分数。
- 输出成套发布：先写临时文件并校验，再按 cnn.csv → cnn_weighted.csv → inference.json 顺序替换；
  任一替换失败回滚旧文件，回滚失败保留备份并提示路径。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import src.training as training
import train as train_module
from src.data import (
    CLASSES,
    build_labeled_table,
    load_database,
    load_many_samples,
    load_statements,
    split_ids,
)
from src.model import build_model

FREEZE_MANIFEST_SHA256 = "d0b1209766b48b18ec10eb3bacc8a516e4309a5af52e3fb1e2add0daa74f50a7"
FREEZE_SPLIT = "val"
FREEZE_SAMPLE_COUNT = 2146
TEST_SPLIT = "test"
TEST_SAMPLE_COUNT = 2158
MODEL_NAMES = ("cnn", "cnn_weighted")
MODEL_FILES = ("best.pt", "config.json", "normalization.json", "history.csv", "val.csv")
FREEZE_EXTRA_FILES = ("metrics.json", "thresholds.json")
OUTPUT_FILES = ("cnn.csv", "cnn_weighted.csv", "inference.json")
DEFAULT_BATCH_SIZE = 64
DEFAULT_THREADS = 8
DEFAULT_OUTPUT_DIR = Path("artifacts") / "day05" / "inference"


def sha256_file(path: Path) -> str:
    """小写 64 位 SHA256（按文件实际字节）。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_freeze_keys() -> set[str]:
    keys = set(FREEZE_EXTRA_FILES)
    for model_name in MODEL_NAMES:
        for name in MODEL_FILES:
            keys.add(f"{model_name}/{name}")
    return keys


def verify_freeze_manifest(
    artifacts_root, *, expected_manifest_sha256: str = FREEZE_MANIFEST_SHA256
) -> dict:
    """核验冻结清单（固定 SHA256、字段与 12 项文件哈希）；只读，绝不重新生成清单。"""
    artifacts_root = Path(artifacts_root)
    manifest_path = artifacts_root / "day04" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少冻结清单：{manifest_path}")
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash.lower() != str(expected_manifest_sha256).lower():
        raise ValueError(
            f"冻结清单 SHA256 不符：期望 {expected_manifest_sha256}，实际 {actual_manifest_hash}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("冻结清单应为 JSON 对象")
    if manifest.get("split") != FREEZE_SPLIT:
        raise ValueError(f"冻结清单 split 应为 {FREEZE_SPLIT}，实际 {manifest.get('split')!r}")
    if manifest.get("sample_count") != FREEZE_SAMPLE_COUNT:
        raise ValueError(
            f"冻结清单 sample_count 应为 {FREEZE_SAMPLE_COUNT}，实际 {manifest.get('sample_count')!r}"
        )
    if manifest.get("labels") != list(CLASSES):
        raise ValueError(f"冻结清单 labels 应为 {list(CLASSES)}，实际 {manifest.get('labels')!r}")
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("冻结清单缺少 sha256 对象")
    expected = expected_freeze_keys()
    if set(hashes) != expected:
        missing = sorted(expected - set(hashes))
        extra = sorted(set(hashes) - expected)
        raise ValueError(f"冻结清单文件项不符：缺 {missing}，多 {extra}")
    verified = 0
    for key in sorted(hashes):
        expected_hash = str(hashes[key]).lower()
        if len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash):
            raise ValueError(f"冻结清单 {key} 的哈希格式不合法")
        if key in FREEZE_EXTRA_FILES:
            path = artifacts_root / "day04" / key
        else:
            path = artifacts_root / key
        if not path.is_file():
            raise FileNotFoundError(f"缺少冻结文件：{path}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"冻结文件哈希不符：{key}（期望 {expected_hash}，实际 {actual_hash}）"
            )
        verified += 1
    return {
        "manifest": manifest,
        "manifest_sha256": actual_manifest_hash,
        "manifest_path": str(manifest_path),
        "verified_files": verified,
    }


def load_frozen_model(artifacts_root, model_name: str, *, manifest: dict | None = None) -> dict:
    """严格加载一套冻结模型：配置/标签/导联/标准化/权重维度都对上，错配即拒绝。"""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"未知模型：{model_name}")
    artifacts_root = Path(artifacts_root)
    model_dir = artifacts_root / model_name
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    normalization = json.loads((model_dir / "normalization.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json 应为对象")
    config_leads = config.get("leads")
    if not isinstance(config_leads, list) or not all(isinstance(v, str) for v in config_leads):
        raise ValueError("config.json 的 leads 缺失或格式不对")
    leads = [str(value) for value in config_leads]
    training.validate_full_config(
        config,
        leads=leads,
        train_count=train_module.FULL_TRAIN_COUNT,
        val_count=train_module.FULL_VAL_COUNT,
        expected_model=model_name,
    )
    train_module.validate_normalization(normalization, leads)
    if manifest is not None and isinstance(manifest.get("sha256"), dict):
        best_expected = str(manifest["sha256"].get(f"{model_name}/best.pt", "")).lower()
        if best_expected and sha256_file(model_dir / "best.pt") != best_expected:
            raise ValueError(f"{model_name}/best.pt 哈希与冻结清单不符")
    model = build_model(n_leads=len(leads), n_classes=len(CLASSES))
    state = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"{model_name}/best.pt 与模型结构不匹配：{exc}") from exc
    model.eval()
    return {
        "model_name": model_name,
        "model": model,
        "config": config,
        "normalization": normalization,
        "leads": leads,
        "model_sha256": sha256_file(model_dir / "best.pt"),
    }


def predict_scores_for_model(
    frozen: dict,
    signals: np.ndarray,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threads: int = DEFAULT_THREADS,
) -> np.ndarray:
    """单个模型：用自己已保存的标准化参数把原始波形只变换一次，分批 eval+禁梯度+一次 sigmoid。"""
    if batch_size < 1:
        raise ValueError("batch_size 至少为 1")
    if threads < 1:
        raise ValueError("threads 至少为 1")
    torch.set_num_threads(int(threads))
    x = np.asarray(signals)
    leads = frozen["leads"]
    if x.ndim != 3 or x.shape[1] != len(leads) or x.shape[2] != 1000:
        raise ValueError(f"原始波形应为 [N, {len(leads)}, 1000]，实际为 {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("原始波形包含 NaN 或 Inf")
    normalized = train_module.normalize_signals(x, frozen["normalization"], leads=leads)
    tensor = torch.from_numpy(normalized)
    model = frozen["model"]
    batches: list[np.ndarray] = []
    for start in range(0, len(tensor), batch_size):
        xb = tensor[start : start + batch_size]
        batches.append(train_module.predict_scores(model, xb))
    scores = np.concatenate(batches, axis=0)
    if scores.shape != (len(tensor), len(CLASSES)):
        raise ValueError(f"分数形状应为 [{len(tensor)}, {len(CLASSES)}]，实际 {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("分数包含 NaN 或 Inf")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("分数应落在 [0, 1] 内")
    return scores.astype(np.float32, copy=False)


def load_test_records(data_root, *, progress_every: int = 0) -> dict:
    """只加载官方 fold 10 的有效记录（2,158 条）的原始波形与标签，不加载训练/验证波形。"""
    root = Path(data_root)
    database = load_database(root)
    statements = load_statements(root)
    table, labels = build_labeled_table(database, statements)
    ids = split_ids(table, labels)
    test_ids = ids["test"]
    if (
        len(test_ids) != TEST_SAMPLE_COUNT
        or len(ids["train"]) != train_module.FULL_TRAIN_COUNT
        or len(ids["val"]) != train_module.FULL_VAL_COUNT
    ):
        raise ValueError(
            f"有效记录数应为 训练/验证/测试={train_module.FULL_TRAIN_COUNT}/"
            f"{train_module.FULL_VAL_COUNT}/{TEST_SAMPLE_COUNT}，"
            f"实际 {len(ids['train'])}/{len(ids['val'])}/{len(test_ids)}（请核对数据版本）"
        )
    x, leads, y = load_many_samples(
        test_ids,
        data_root=root,
        database=database,
        statements=statements,
        progress_every=progress_every,
    )
    return {"ids": test_ids, "x": x, "y": y, "leads": leads}


def validate_inference_inputs(ids, y, scores_by_model: dict[str, np.ndarray]) -> None:
    """检查两套模型的输出：同一组编号、无重复、升序、标签 0/1、分数有限且在 [0, 1]。"""
    id_list = [int(value) for value in ids]
    if len(id_list) != TEST_SAMPLE_COUNT:
        raise ValueError(f"测试样本数应为 {TEST_SAMPLE_COUNT}，实际 {len(id_list)}")
    if len(set(id_list)) != len(id_list):
        raise ValueError("测试编号存在重复")
    if id_list != sorted(id_list):
        raise ValueError("测试编号应按数值升序")
    y_arr = np.asarray(y)
    if y_arr.shape != (TEST_SAMPLE_COUNT, len(CLASSES)):
        raise ValueError(f"测试标签形状应为 [{TEST_SAMPLE_COUNT}, {len(CLASSES)}]，实际 {y_arr.shape}")
    if not np.isin(y_arr, (0, 1)).all():
        raise ValueError("测试标签只能为 0 或 1")
    if set(scores_by_model) != set(MODEL_NAMES):
        raise ValueError(f"scores_by_model 应包含 {MODEL_NAMES}")
    for model_name in MODEL_NAMES:
        scores = np.asarray(scores_by_model[model_name])
        if scores.shape != (TEST_SAMPLE_COUNT, len(CLASSES)):
            raise ValueError(
                f"{model_name} 分数形状应为 [{TEST_SAMPLE_COUNT}, {len(CLASSES)}]，实际 {scores.shape}"
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"{model_name} 分数包含 NaN 或 Inf")
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError(f"{model_name} 分数应落在 [0, 1] 内")


def publish_inference_outputs(
    out_dir,
    ecg_ids,
    y,
    scores_by_model: dict[str, np.ndarray],
    *,
    freeze_sha256: str,
    model_sha256: dict[str, str],
    overwrite: bool = False,
) -> dict:
    """成套发布两份预测表与来源清单：临时文件 → 校验 → 按 csv、csv、清单顺序替换，失败回滚。"""
    out_dir = Path(out_dir)
    ids = [int(value) for value in ecg_ids]
    validate_inference_inputs(ids, y, scores_by_model)
    if set(model_sha256) != set(MODEL_NAMES):
        raise ValueError(f"model_sha256 应包含 {MODEL_NAMES}")
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"已有正式推理输出：{out_dir}（{'、'.join(existing)}）；如确认覆盖请显式加 --overwrite"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{os.getpid()}-{int(time.time())}"
    tmp_files: dict[str, Path] = {}
    for model_name in MODEL_NAMES:
        tmp = out_dir / f".{model_name}.{stamp}.csv.tmp"
        train_module.write_val_csv(tmp, ids, np.asarray(y), np.asarray(scores_by_model[model_name]))
        tmp_files[f"{model_name}.csv"] = tmp
    table_hashes = {
        f"{model_name}.csv": sha256_file(tmp_files[f"{model_name}.csv"])
        for model_name in MODEL_NAMES
    }
    manifest_payload = {
        "split": TEST_SPLIT,
        "sample_count": len(ids),
        "labels": list(CLASSES),
        "freeze_sha256": str(freeze_sha256).lower(),
        "sha256": table_hashes,
        "model_sha256": {
            name: str(model_sha256[name]).lower() for name in MODEL_NAMES
        },
    }
    manifest_tmp = out_dir / f".inference.{stamp}.json.tmp"
    manifest_tmp.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_files["inference.json"] = manifest_tmp

    backup_dir = out_dir / f".backup-{stamp}"
    backups: dict[str, Path] = {}
    for name in OUTPUT_FILES:
        final = out_dir / name
        if final.is_file():
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup = backup_dir / name
            shutil.copy2(final, backup)
            backups[name] = backup

    replaced: list[str] = []
    try:
        for name in OUTPUT_FILES:  # 清单最后写
            os.replace(tmp_files[name], out_dir / name)
            replaced.append(name)
    except Exception as exc:  # noqa: BLE001 - 统一回滚并保留现场
        rollback_ok = True
        for name in reversed(replaced):
            final = out_dir / name
            try:
                if name in backups:
                    os.replace(backups[name], final)
                elif final.exists():
                    final.unlink()
            except Exception:  # noqa: BLE001
                rollback_ok = False
        for tmp in tmp_files.values():
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        if rollback_ok:
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            raise RuntimeError(f"发布失败，已恢复到发布前的文件：{exc}") from exc
        raise RuntimeError(
            f"发布失败且回滚未完成，旧文件备份保留在 {backup_dir}：{exc}"
        ) from exc

    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    return manifest_payload
