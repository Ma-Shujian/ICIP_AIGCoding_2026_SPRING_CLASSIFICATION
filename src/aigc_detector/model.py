from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel

from .data import NUMERIC_FEATURE_DIM


# last_hidden_state: (batch_size, seq_len, hidden_size)
# attention_mask: (batch_size, seq_len)
# 张量在函数内的流动：
# 1. attention_mask通过unsqueeze(-1)变为(batch_size, seq_len, 1)，并转换为float类型。
# 2. last_hidden_state与mask逐元素相乘，得到masked张量，形状仍为(batch_size, seq_len, hidden_size)，但被mask掉的部分变为0。
# 3. masked在seq_len维度上求和，得到summed张量，形状为(batch_size, hidden_size)，表示每个样本的所有token的隐藏状态的加权和。
# 4. mask在seq_len维度上求和，得到denom张量，形状为(batch_size, 1)，表示每个样本的有效token数量（即未被mask掉的token数量）。使用clamp(min=1e-6)避免除以0的情况。
# 5. 最后将summed除以denom，得到每个样本的平均隐藏状态，形状为(batch_size, hidden_size)，这就是masked mean pooling的结果。
def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


class AIGCTransformerClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_statuses: int,
        num_years: int,
        dropout: float = 0.1,
        use_metadata: bool = False,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_metadata = use_metadata
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_size = int(self.backbone.config.hidden_size)
        self.dropout = nn.Dropout(dropout)

        fusion_size = hidden_size
        if use_metadata:
            meta_dim = 16
            self.status_embedding = nn.Embedding(num_statuses, meta_dim)
            self.year_embedding = nn.Embedding(num_years, meta_dim)
            self.numeric_projection = nn.Sequential(
                nn.Linear(NUMERIC_FEATURE_DIM, 32),
                nn.GELU(),
                nn.LayerNorm(32),
                nn.Dropout(dropout),
            )
            fusion_size += meta_dim * 2 + 32
        else:
            self.status_embedding = None
            self.year_embedding = None
            self.numeric_projection = None

        self.classifier = nn.Sequential(
            nn.Linear(fusion_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        status_id: torch.Tensor | None = None,
        year_id: torch.Tensor | None = None,
        numeric_features: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(outputs.last_hidden_state, attention_mask)

        if self.use_metadata:
            if status_id is None or year_id is None or numeric_features is None:
                raise ValueError("Metadata tensors are required when use_metadata=True")
            meta_parts = [
                self.status_embedding(status_id),
                self.year_embedding(year_id),
                self.numeric_projection(numeric_features),
            ]
            pooled = torch.cat([pooled] + meta_parts, dim=-1)

        logits = self.classifier(self.dropout(pooled))
        result: dict[str, torch.Tensor] = {
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=-1),
        }
        if labels is not None:
            result["loss"] = self.loss_fn(logits, labels)
        return result


def build_model(
    backbone_name: str,
    num_statuses: int,
    num_years: int,
    dropout: float,
    use_metadata: bool,
    class_weights: torch.Tensor | None,
    label_smoothing: float,
) -> AIGCTransformerClassifier:
    return AIGCTransformerClassifier(
        backbone_name=backbone_name,
        num_statuses=num_statuses,
        num_years=num_years,
        dropout=dropout,
        use_metadata=use_metadata,
        class_weights=class_weights,
        label_smoothing=label_smoothing,
    )

