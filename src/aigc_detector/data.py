from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .config import DataConfig
from .features import build_model_text, build_numeric_features, extract_year


LABEL_TO_ID = {"human": 0, "ai": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
NUMERIC_FEATURE_DIM = 5


def read_jsonl(path: str | Path, sample_size: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if sample_size is not None and idx >= sample_size:
                break
            records.append(json.loads(line))
    return records


@dataclass
# 这个类的作用是，把除了文本以外的其他特征进行编码，构建一个词表（vocab），以便在训练模型时能够将这些特征转换为数值形式。
# 在第一版的数据处理中，这个类被关掉，而只用文本数据进行训练。
class MetadataVocab:
    status_to_id: dict[str, int]
    year_to_id: dict[int, int]

    @classmethod
    def fit(cls, records: list[dict[str, Any]]) -> "MetadataVocab":
        statuses = sorted({str(record.get("status", "<missing>")) for record in records})
        years = sorted({extract_year(record.get("timestamp")) for record in records})
        status_to_id = {"<unk>": 0}
        for status in statuses:
            status_to_id[status] = len(status_to_id)
        year_to_id = {-1: 0}
        for year in years:
            if year not in year_to_id:
                year_to_id[year] = len(year_to_id)
        return cls(status_to_id=status_to_id, year_to_id=year_to_id)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MetadataVocab":
        year_to_id = {int(key): value for key, value in payload["year_to_id"].items()}
        return cls(status_to_id=payload["status_to_id"], year_to_id=year_to_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_to_id": self.status_to_id,
            "year_to_id": {str(key): value for key, value in self.year_to_id.items()},
        }

    def encode_status(self, status: Any) -> int:
        return self.status_to_id.get(str(status), self.status_to_id["<unk>"])

    def encode_year(self, timestamp: Any) -> int:
        year = extract_year(timestamp)
        return self.year_to_id.get(year, self.year_to_id[-1])


# 对训练前的数据进行加工，把文本数据进行编码，构建输入模型的特征向量，同时把其他的元数据特征也进行编码，构建一个完整的输入样本。
# 返回的样本是一个字典，包含了input_ids、attention_mask、status_id、year_id、numeric_features等字段，这些字段会被模型用来进行训练或者推理。
class AIGCDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        data_config: DataConfig,
        metadata_vocab: MetadataVocab,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data_config = data_config
        self.metadata_vocab = metadata_vocab

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        text = build_model_text(
            record=record,
            include_status=self.data_config.include_status_in_text,
            include_timestamp=self.data_config.include_timestamp_in_text,
        )
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        item: dict[str, Any] = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "status_id": self.metadata_vocab.encode_status(record.get("status")),
            "year_id": self.metadata_vocab.encode_year(record.get("timestamp")),
            "numeric_features": build_numeric_features(record),
            "sample_id": record["id"],
        }
        if "label" in record:
            item["labels"] = LABEL_TO_ID[record["label"]]
        return item


# 也是数据处理类，主要作用是把一个batch的数据进行collate，构建成模型输入的格式。它会把文本数据进行padding，把其他的特征进行堆叠，构建成一个完整的输入batch。
# 返回的也是一个字典，但是里面是一个batch的数据。
class CodeCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        labels = [item["labels"] for item in batch if "labels" in item]
        sample_ids = [item["sample_id"] for item in batch]
        token_batch = self.tokenizer.pad(
            {
                "input_ids": [item["input_ids"] for item in batch],
                "attention_mask": [item["attention_mask"] for item in batch],
            },
            return_tensors="pt",
        )
        token_batch["status_id"] = torch.tensor([item["status_id"] for item in batch], dtype=torch.long)
        token_batch["year_id"] = torch.tensor([item["year_id"] for item in batch], dtype=torch.long)
        token_batch["numeric_features"] = torch.tensor(
            [item["numeric_features"] for item in batch],
            dtype=torch.float32,
        )
        token_batch["sample_ids"] = sample_ids
        if labels:
            token_batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return token_batch

