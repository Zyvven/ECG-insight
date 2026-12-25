"""Day02 A 最小一维 CNN 模型。

输入 [batch, 12, 1000]（12 导联、100 Hz、10 秒），输出 [batch, 5] 的 logits，
顺序固定为 NORM, MI, STTC, CD, HYP。训练直接使用 logits + BCEWithLogitsLoss，
导出分数时才做一次 sigmoid（五个标签可以同时成立，不用 softmax）。
"""

from __future__ import annotations

import torch
from torch import nn


class ECGCNN(nn.Module):
    """三个一维卷积块（通道 16/32/64）+ 全局平均池化 + 线性层输出 5 个 logits。"""

    def __init__(self, n_leads: int = 12, n_classes: int = 5) -> None:
        super().__init__()
        self.n_leads = n_leads
        self.n_classes = n_classes
        self.features = nn.Sequential(
            nn.Conv1d(n_leads, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_leads:
            raise ValueError(f"输入应为 [batch, {self.n_leads}, 1000]，实际为 {tuple(x.shape)}")
        if x.shape[2] != 1000:
            raise ValueError(f"输入长度应为 1000，实际为 {x.shape[2]}")
        features = self.features(x)
        pooled = self.pool(features).flatten(1)
        return self.classifier(pooled)


def build_model(n_leads: int = 12, n_classes: int = 5) -> ECGCNN:
    """按约定结构创建模型（通道 16/32/64，输出五个 logits）。"""
    return ECGCNN(n_leads=n_leads, n_classes=n_classes)
