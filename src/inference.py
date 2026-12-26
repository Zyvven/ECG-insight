"""Day03 B：本地 CNN 推理服务。

只从启动时选定的模型目录读取权重、配置和训练集标准化参数；每次预测重新
读取完整记录。运行中的服务不读取 val.csv，也不接收客户端给出的模型路径。
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from src.data import CLASSES, EXPECTED_SAMPLES, load_sample
from src.model import build_model
from train import normalize_signals, predict_scores, validate_normalization

MODEL_ID = "cnn"
FIXED_THRESHOLDS = [0.5 for _ in CLASSES]
EXPECTED_LEAD_ORDER = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
MODEL_RUNS: dict[str, tuple[Path, str]] = {
    "smoke": (Path("artifacts") / "day02" / "cnn", "smoke.pt"),
    "full": (Path("artifacts") / "cnn", "best.pt"),
}


class InferenceError(RuntimeError):
    """推理链路不可用；对外只返回简短错误。"""


class ModelUnavailableError(InferenceError):
    """模型、配置、权重或标准化参数不可用或错配。"""


class InferenceInputError(InferenceError):
    """待推理的记录缺失、形状异常或导联顺序不符。"""


@dataclass(frozen=True)
class LoadedModel:
    config: dict[str, Any]
    normalization: dict[str, Any]
    model: torch.nn.Module


class InferenceService:
    """严格加载一套已选定的 CNN 产物，并按记录现场推理。"""

    def __init__(
        self,
        data_root: str | Path,
        artifact_dir: str | Path,
        run: str,
        weights_file: str | Path,
        *,
        sample_loader: Callable[..., tuple[Any, Any, Any]] = load_sample,
    ) -> None:
        if run not in MODEL_RUNS:
            raise ValueError(f"不支持的模型运行模式：{run}")
        self.data_root = Path(data_root)
        self.artifact_dir = Path(artifact_dir)
        self.run = run
        self.weights_path = self.artifact_dir / weights_file
        self._sample_loader = sample_loader
        self._loaded: LoadedModel | None = None
        self._load_lock = threading.Lock()

    @classmethod
    def for_run(
        cls,
        data_root: str | Path,
        run: str,
        *,
        repo_root: str | Path | None = None,
        sample_loader: Callable[..., tuple[Any, Any, Any]] = load_sample,
    ) -> "InferenceService":
        if run not in MODEL_RUNS:
            raise ValueError(f"不支持的模型运行模式：{run}")
        root = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parents[1]
        )
        artifact_relative, weights_file = MODEL_RUNS[run]
        return cls(
            data_root=data_root,
            artifact_dir=root / artifact_relative,
            run=run,
            weights_file=weights_file,
            sample_loader=sample_loader,
        )

    def info(self) -> dict[str, Any]:
        return {
            "mode": "inference",
            "model": MODEL_ID,
            "run": self.run,
            "available": self.available(),
        }

    def available(self) -> bool:
        try:
            self._ensure_loaded()
            return True
        except InferenceError:
            return False

    def _ensure_loaded(self) -> LoadedModel:
        if self._loaded is not None:
            return self._loaded
        with self._load_lock:
            if self._loaded is None:
                self._loaded = self._load()
            return self._loaded

    def _load(self) -> LoadedModel:
        config_path = self.artifact_dir / "config.json"
        normalization_path = self.artifact_dir / "normalization.json"
        for path in (config_path, normalization_path, self.weights_path):
            if not path.is_file():
                raise ModelUnavailableError("模型文件不完整")

        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelUnavailableError("模型配置不可读") from exc
        if not isinstance(config, dict):
            raise ModelUnavailableError("模型配置格式不正确")
        if config.get("run") != self.run:
            raise ModelUnavailableError("模型运行模式不匹配")
        if config.get("model") != MODEL_ID:
            raise ModelUnavailableError("模型类型不匹配")
        if config.get("labels") != list(CLASSES):
            raise ModelUnavailableError("模型标签顺序不匹配")
        if config.get("leads") != list(EXPECTED_LEAD_ORDER):
            raise ModelUnavailableError("模型导联顺序不匹配")

        try:
            normalization = json.loads(
                normalization_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelUnavailableError("标准化参数不可用") from exc
        try:
            validate_normalization(normalization, list(EXPECTED_LEAD_ORDER))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelUnavailableError("标准化参数不可用") from exc

        try:
            state = torch.load(
                self.weights_path,
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(state, dict):
                raise ValueError("权重文件不是 state_dict")
            model = build_model(
                n_leads=len(EXPECTED_LEAD_ORDER),
                n_classes=len(CLASSES),
            )
            model.load_state_dict(state, strict=True)
            model.eval()
        except Exception as exc:
            raise ModelUnavailableError("模型权重不可用") from exc

        return LoadedModel(
            config=config,
            normalization=normalization,
            model=model,
        )

    def predict(self, ecg_id: int) -> list[float]:
        loaded = self._ensure_loaded()
        try:
            signal, leads, _y = self._sample_loader(
                ecg_id,
                data_root=self.data_root,
            )
        except Exception as exc:
            raise InferenceInputError("真实样本数据暂不可用") from exc

        try:
            array = np.asarray(signal, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InferenceInputError("真实样本波形格式不正确") from exc
        if array.shape != (len(EXPECTED_LEAD_ORDER), EXPECTED_SAMPLES):
            raise InferenceInputError("真实样本波形形状不正确")
        if not np.isfinite(array).all():
            raise InferenceInputError("真实样本波形包含非有限值")
        if list(leads) != list(EXPECTED_LEAD_ORDER):
            raise InferenceInputError("真实样本导联顺序不匹配")

        try:
            normalized = normalize_signals(
                array[np.newaxis, :, :],
                loaded.normalization,
                leads=list(EXPECTED_LEAD_ORDER),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelUnavailableError("标准化参数不可用") from exc
        if normalized.shape != (1, len(EXPECTED_LEAD_ORDER), EXPECTED_SAMPLES):
            raise ModelUnavailableError("标准化结果形状不正确")
        if not np.isfinite(normalized).all():
            raise ModelUnavailableError("标准化结果包含非有限值")

        try:
            scores = predict_scores(
                loaded.model,
                torch.from_numpy(normalized),
            )
        except Exception as exc:
            raise ModelUnavailableError("模型推理失败") from exc
        if scores.shape != (1, len(CLASSES)):
            raise ModelUnavailableError("模型输出形状不正确")
        if not np.isfinite(scores).all():
            raise ModelUnavailableError("模型输出包含非有限值")
        if ((scores < 0) | (scores > 1)).any():
            raise ModelUnavailableError("模型输出超出 0–1 范围")

        probabilities = [float(value) for value in scores[0]]
        if not all(math.isfinite(value) for value in probabilities):
            raise ModelUnavailableError("模型输出包含非有限值")
        return probabilities

    def predict_payload(self, ecg_id: int) -> dict[str, Any]:
        return {
            "ecg_id": int(ecg_id),
            "model_id": MODEL_ID,
            "run": self.run,
            "labels": list(CLASSES),
            "p": self.predict(ecg_id),
            "thresholds": list(FIXED_THRESHOLDS),
        }
