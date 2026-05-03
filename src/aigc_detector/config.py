from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    train_file: str
    val_file: str
    test_file: str
    output_dir: str
    sample_submission_file: str | None = None


@dataclass
class ModelConfig:
    backbone_name: str
    max_length: int = 512
    dropout: float = 0.1
    gradient_checkpointing: bool = True
    use_metadata: bool = False
    freeze_backbone_epochs: int = 0


@dataclass
class TrainConfig:
    batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 2.0e-5
    head_learning_rate: float = 1.0e-3
    weight_decay: float = 0.01
    epochs: int = 3
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    mixed_precision: str = "fp16"
    num_workers: int = 0
    early_stopping_patience: int = 2
    positive_class_weight: str | float | None = "auto"
    label_smoothing: float = 0.0
    selection_metric: str = "f1"


@dataclass
class DataConfig:
    include_status_in_text: bool = False
    include_timestamp_in_text: bool = False
    sample_size: int | None = None


@dataclass
class InferenceConfig:
    threshold: float = 0.5
    submission_path: str = "outputs/submission.csv"


@dataclass
class ExperimentConfig:
    seed: int
    paths: PathsConfig
    model: ModelConfig
    train: TrainConfig
    data: DataConfig
    inference: InferenceConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config file: {path}")
    return data


def load_config(path: str | Path) -> ExperimentConfig:
    raw = _read_yaml(path)
    return ExperimentConfig(
        seed=raw["seed"],
        paths=PathsConfig(**raw["paths"]),
        model=ModelConfig(**raw["model"]),
        train=TrainConfig(**raw["train"]),
        data=DataConfig(**raw["data"]),
        inference=InferenceConfig(**raw["inference"]),
    )


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False, allow_unicode=True)
