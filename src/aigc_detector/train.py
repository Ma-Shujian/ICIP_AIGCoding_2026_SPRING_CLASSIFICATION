from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from math import ceil
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .config import ExperimentConfig, load_config, save_config
from .data import AIGCDataset, CodeCollator, ID_TO_LABEL, MetadataVocab, read_jsonl
from .metrics import classification_metrics, search_best_threshold
from .model import build_model
from .submission import write_submission
from .utils import append_jsonl, ensure_dir, move_batch_to_device, resolve_device, save_json, set_seed


# 读命令行参数
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer for AIGC code classification.")
    parser.add_argument("--config", required=True, help="Path to yaml config.")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cuda or cpu.")
    return parser.parse_args()


# 读数据集并返回训练、验证和测试记录
def load_records(config: ExperimentConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_records = read_jsonl(config.paths.train_file, sample_size=config.data.sample_size)
    val_records = read_jsonl(config.paths.val_file, sample_size=config.data.sample_size)
    test_records: list[dict[str, Any]] = []
    test_path = Path(config.paths.test_file)
    if test_path.exists():
        test_records = read_jsonl(test_path, sample_size=config.data.sample_size)
    return train_records, val_records, test_records


def build_class_weights(train_records: list[dict[str, Any]]) -> torch.Tensor | None:
    label_counts = Counter(record["label"] for record in train_records)
    human = label_counts["human"]
    ai = label_counts["ai"]
    if ai == 0:
        return None
    positive_weight = human / ai
    return torch.tensor([1.0, positive_weight], dtype=torch.float32)


def build_optimizer(model: torch.nn.Module, learning_rate: float, head_learning_rate: float, weight_decay: float) -> AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    backbone_params = []
    backbone_no_decay = []
    head_params = []
    head_no_decay = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_backbone = name.startswith("backbone.")
        has_no_decay = any(token in name for token in no_decay)
        if is_backbone and has_no_decay:
            backbone_no_decay.append(parameter)
        elif is_backbone:
            backbone_params.append(parameter)
        elif has_no_decay:
            head_no_decay.append(parameter)
        else:
            head_params.append(parameter)

    optimizer_groups = [
        {"params": backbone_params, "lr": learning_rate, "weight_decay": weight_decay},
        {"params": backbone_no_decay, "lr": learning_rate, "weight_decay": 0.0},
        {"params": head_params, "lr": head_learning_rate, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": head_learning_rate, "weight_decay": 0.0},
    ]
    optimizer_groups = [group for group in optimizer_groups if group["params"]]
    return AdamW(optimizer_groups)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cuda", enabled=False)


def run_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mixed_precision: str,
    threshold: float = 0.5,
) -> tuple[dict[str, float], list[str], list[int], list[float]]:
    model.eval()
    sample_ids: list[str] = []
    all_labels: list[int] = []
    all_probs: list[float] = []
    total_loss = 0.0
    steps = 0

    progress = tqdm(loader, desc="valid", leave=False)
    with torch.no_grad():
        for batch in progress:
            batch_ids = batch.pop("sample_ids")
            labels = batch.get("labels")
            batch = move_batch_to_device(batch, device)
            with autocast_context(device, mixed_precision):
                outputs = model(**batch)
            probabilities = outputs["probabilities"][:, 1].detach().cpu().tolist()
            all_probs.extend(probabilities)
            sample_ids.extend(batch_ids)
            if labels is not None:
                total_loss += float(outputs["loss"].detach().cpu().item())
                steps += 1
                all_labels.extend(labels.tolist())

    metrics: dict[str, float] = {}
    if all_labels:
        predictions = [1 if prob >= threshold else 0 for prob in all_probs]
        metrics = classification_metrics(all_labels, predictions, all_probs)
        metrics["loss"] = total_loss / max(steps, 1)
        metrics["threshold"] = threshold
    return metrics, sample_ids, all_labels, all_probs


def write_predictions(sample_ids: list[str], probabilities: list[float], path: str | Path, threshold: float) -> None:
    predictions = ["ai" if prob >= threshold else "human" for prob in probabilities]
    frame = pd.DataFrame({"id": sample_ids, "label": predictions, "prob_ai": probabilities})
    frame.to_csv(path, index=False)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler: Any,
    device: torch.device,
    mixed_precision: str,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
) -> float:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and mixed_precision == "fp16"))
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    progress = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(progress, start=1):
        batch.pop("sample_ids")
        batch = move_batch_to_device(batch, device)
        with autocast_context(device, mixed_precision):
            outputs = model(**batch)
            loss = outputs["loss"] / gradient_accumulation_steps

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if step % gradient_accumulation_steps == 0 or step == len(loader):
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_grad_norm)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu().item()) * gradient_accumulation_steps
        progress.set_postfix({"loss": f"{total_loss / step:.4f}"})

    return total_loss / max(len(loader), 1)


def infer_on_test(
    model: torch.nn.Module,
    tokenizer: Any,
    config: ExperimentConfig,
    metadata_vocab: MetadataVocab,
    device: torch.device,
    threshold: float,
) -> None:
    test_path = Path(config.paths.test_file)
    if not test_path.exists():
        return
    test_records = read_jsonl(test_path, sample_size=config.data.sample_size)
    test_dataset = AIGCDataset(
        records=test_records,
        tokenizer=tokenizer,
        max_length=config.model.max_length,
        data_config=config.data,
        metadata_vocab=metadata_vocab,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.train.eval_batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=CodeCollator(tokenizer),
    )
    _, sample_ids, _, probabilities = run_validation(
        model=model,
        loader=test_loader,
        device=device,
        mixed_precision=config.train.mixed_precision,
        threshold=threshold,
    )
    submission_path = Path(config.inference.submission_path)
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(
        sample_ids=sample_ids,
        probabilities=probabilities,
        output_path=submission_path,
        threshold=threshold,
        sample_submission_path=config.paths.sample_submission_file,
    )
    print(f"Saved submission to {submission_path}")


# 训练主函数
def main() -> None:
    args = parse_args() # 解析命令行参数
    config = load_config(args.config) # 从yaml文件加载配置
    output_dir = ensure_dir(config.paths.output_dir) # 确保输出目录存在
    save_config(config, output_dir / "run_config.yaml") # 保存配置到输出目录
    set_seed(config.seed) # 设置随机种子
    device = resolve_device(args.device) # 解析设备

    train_records, val_records, test_records = load_records(config) # 加载训练、验证和测试记录
    metadata_vocab = MetadataVocab.fit(train_records + val_records + test_records) # 构建元数据词汇表
    save_json(metadata_vocab.to_dict(), output_dir / "metadata_vocab.json") # 保存元数据词汇表到输出目录

    tokenizer = AutoTokenizer.from_pretrained(config.model.backbone_name) # 加载预训练分词器
    tokenizer_dir = output_dir / "tokenizer" # 定义分词器保存目录
    tokenizer.save_pretrained(tokenizer_dir) # 保存分词器到输出目录

    # 构建训练和验证数据集与数据加载器
    train_dataset = AIGCDataset(
        records=train_records,
        tokenizer=tokenizer,
        max_length=config.model.max_length,
        data_config=config.data,
        metadata_vocab=metadata_vocab,
    )
    val_dataset = AIGCDataset(
        records=val_records,
        tokenizer=tokenizer,
        max_length=config.model.max_length,
        data_config=config.data,
        metadata_vocab=metadata_vocab,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        collate_fn=CodeCollator(tokenizer),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.eval_batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=CodeCollator(tokenizer),
    )

    # 先准备类别权重，再开始构建模型。
    # 例如，如果训练集中AI生成的代码远少于人类编写的代码，使用自动计算的类别权重可以帮助模型更好地学习少数类。
    class_weights = None
    if config.train.positive_class_weight == "auto":
        class_weights = build_class_weights(train_records)
    elif isinstance(config.train.positive_class_weight, (int, float)):
        class_weights = torch.tensor([1.0, float(config.train.positive_class_weight)], dtype=torch.float32)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    # 构建模型、优化器和学习率调度器
    model = build_model(
        backbone_name=config.model.backbone_name,
        num_statuses=len(metadata_vocab.status_to_id),
        num_years=len(metadata_vocab.year_to_id),
        dropout=config.model.dropout,
        use_metadata=config.model.use_metadata,
        class_weights=class_weights,
        label_smoothing=config.train.label_smoothing,
    )
    if config.model.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    model.to(device)

    optimizer = build_optimizer(
        model=model,
        learning_rate=config.train.learning_rate,
        head_learning_rate=config.train.head_learning_rate,
        weight_decay=config.train.weight_decay,
    )
    total_training_steps = max(
        ceil((len(train_loader) * config.train.epochs) / max(config.train.gradient_accumulation_steps, 1)),
        1,
    )
    warmup_steps = int(total_training_steps * config.train.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    # 最开始只训练分类头，冻结预训练模型的权重。训练几个epoch后再解冻预训练模型进行微调。
    best_metric = float("-inf")
    best_threshold = config.inference.threshold
    epochs_without_improvement = 0
    best_checkpoint_path = output_dir / "best_model.pt"
    metrics_path = output_dir / "metrics.jsonl"

    # 后面这部分是训练的核心环节
    # 首先根据配置决定是否冻结预训练模型的权重。
    # 然后进行一个epoch的训练。
    # 接着在验证集上评估模型性能，计算各种指标，并搜索最佳的分类阈值。
    # 最后根据选定的指标判断是否保存当前模型为最佳模型，并进行早停判断。
    for epoch in range(1, config.train.epochs + 1):
        if epoch <= config.model.freeze_backbone_epochs:
            model.freeze_backbone()
        else:
            model.unfreeze_backbone()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            mixed_precision=config.train.mixed_precision,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            max_grad_norm=config.train.max_grad_norm,
        )
        base_metrics, sample_ids, labels, probabilities = run_validation(
            model=model,
            loader=val_loader,
            device=device,
            mixed_precision=config.train.mixed_precision,
            threshold=config.inference.threshold,
        )
        tuned_threshold, tuned_metrics = search_best_threshold(labels, probabilities)
        tuned_metrics["loss"] = base_metrics["loss"]
        tuned_metrics["train_loss"] = train_loss
        tuned_metrics["epoch"] = epoch

        append_jsonl(tuned_metrics, metrics_path)
        print(
            f"Epoch {epoch} | train_loss={train_loss:.4f} "
            f"| val_f1={tuned_metrics['f1']:.4f} "
            f"| val_acc={tuned_metrics['accuracy']:.4f} "
            f"| threshold={tuned_threshold:.2f}"
        )

        selected_metric = tuned_metrics[config.train.selection_metric]
        if selected_metric > best_metric:
            best_metric = selected_metric
            best_threshold = tuned_threshold
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "best_metric": best_metric,
                    "best_threshold": best_threshold,
                    "config": asdict(config),
                    "metadata_vocab": metadata_vocab.to_dict(),
                },
                best_checkpoint_path,
            )
            write_predictions(sample_ids, probabilities, output_dir / "val_predictions.csv", best_threshold)
            print(f"Saved best checkpoint to {best_checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.train.early_stopping_patience:
                print("Early stopping triggered.")
                break

    # 训练完成后，加载最佳模型并在测试集上进行推断，生成提交文件。
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    infer_on_test(
        model=model,
        tokenizer=tokenizer,
        config=config,
        metadata_vocab=metadata_vocab,
        device=device,
        threshold=float(checkpoint.get("best_threshold", best_threshold)),
    )


if __name__ == "__main__":
    main()
