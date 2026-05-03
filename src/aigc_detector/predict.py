from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import load_config
from .data import AIGCDataset, CodeCollator, MetadataVocab, read_jsonl
from .metrics import classification_metrics
from .model import build_model
from .submission import write_submission
from .utils import move_batch_to_device, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for AIGC code classification.")
    parser.add_argument("--config", required=True, help="Path to yaml config.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint.")
    parser.add_argument("--input-file", required=True, help="Path to input jsonl.")
    parser.add_argument("--output-file", required=True, help="Path to output csv.")
    parser.add_argument("--device", default=None, help="Optional device override.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    metadata_vocab = MetadataVocab.from_dict(checkpoint["metadata_vocab"])

    checkpoint_dir = Path(args.checkpoint).resolve().parent
    tokenizer_path = checkpoint_dir / "tokenizer"
    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model.backbone_name)

    records = read_jsonl(args.input_file, sample_size=config.data.sample_size)
    dataset = AIGCDataset(
        records=records,
        tokenizer=tokenizer,
        max_length=config.model.max_length,
        data_config=config.data,
        metadata_vocab=metadata_vocab,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.train.eval_batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=CodeCollator(tokenizer),
    )

    model = build_model(
        backbone_name=config.model.backbone_name,
        num_statuses=len(metadata_vocab.status_to_id),
        num_years=len(metadata_vocab.year_to_id),
        dropout=config.model.dropout,
        use_metadata=config.model.use_metadata,
        class_weights=None,
        label_smoothing=0.0,
    )
    state_dict = dict(checkpoint["model_state"])
    state_dict.pop("loss_fn.weight", None)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    threshold = args.threshold
    if threshold is None:
        threshold = float(checkpoint.get("best_threshold", config.inference.threshold))

    sample_ids: list[str] = []
    probabilities: list[float] = []
    labels: list[int] = []

    with torch.no_grad():
        for batch in loader:
            batch_ids = batch.pop("sample_ids")
            batch_labels = batch.pop("labels", None)
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            probs = outputs["probabilities"][:, 1].detach().cpu().tolist()
            sample_ids.extend(batch_ids)
            probabilities.extend(probs)
            if batch_labels is not None:
                labels.extend(batch_labels.tolist())

    output_path = Path(args.output_file)
    write_submission(
        sample_ids=sample_ids,
        probabilities=probabilities,
        output_path=output_path,
        threshold=threshold,
        sample_submission_path=config.paths.sample_submission_file,
    )
    print(f"Saved predictions to {output_path}")

    if labels:
        y_pred = [1 if prob >= threshold else 0 for prob in probabilities]
        metrics = classification_metrics(labels, y_pred, probabilities)
        metrics["threshold"] = threshold
        print(metrics)


if __name__ == "__main__":
    main()
