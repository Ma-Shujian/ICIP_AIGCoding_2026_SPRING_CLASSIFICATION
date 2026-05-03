from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _can_use_sample_for_reordering(sample_frame: pd.DataFrame, sample_ids: list[str]) -> bool:
    if len(sample_frame) != len(sample_ids):
        return False
    return set(sample_frame["id"].tolist()) == set(sample_ids)


def build_submission_frame(
    sample_ids: list[str],
    labels: list[str],
    sample_submission_path: str | Path | None = None,
) -> pd.DataFrame:
    prediction_map = dict(zip(sample_ids, labels))
    if sample_submission_path is not None and Path(sample_submission_path).exists():
        sample_frame = pd.read_csv(sample_submission_path)
        required_columns = ["id", "label"]
        if list(sample_frame.columns)[:2] != required_columns and set(required_columns) - set(sample_frame.columns):
            raise ValueError("Sample submission must contain columns: id,label")
        sample_frame = sample_frame[required_columns].copy()
        if _can_use_sample_for_reordering(sample_frame, sample_ids):
            sample_frame["label"] = sample_frame["id"].map(prediction_map)
            if sample_frame["label"].isna().any():
                missing_ids = sample_frame.loc[sample_frame["label"].isna(), "id"].tolist()[:10]
                raise ValueError(f"Missing predictions for sample ids: {missing_ids}")
            return sample_frame
    return pd.DataFrame({"id": sample_ids, "label": labels})


def validate_submission_frame(
    frame: pd.DataFrame,
    sample_submission_path: str | Path | None = None,
) -> list[str]:
    issues: list[str] = []
    expected_columns = ["id", "label"]
    if list(frame.columns) != expected_columns:
        issues.append(f"Columns must be exactly {expected_columns}, got {list(frame.columns)}")
    if "label" in frame.columns:
        invalid_labels = sorted(set(frame["label"]) - {"human", "ai"})
        if invalid_labels:
            issues.append(f"Invalid labels found: {invalid_labels}")
    if sample_submission_path is not None and Path(sample_submission_path).exists():
        sample_frame = pd.read_csv(sample_submission_path)
        if "id" in frame.columns and "id" in sample_frame.columns and _can_use_sample_for_reordering(sample_frame, frame["id"].tolist()):
            if frame["id"].tolist() != sample_frame["id"].tolist():
                issues.append("Submission id order does not match sample submission.")
    return issues


def write_submission(
    sample_ids: list[str],
    probabilities: list[float],
    output_path: str | Path,
    threshold: float,
    sample_submission_path: str | Path | None = None,
) -> None:
    labels = ["ai" if prob >= threshold else "human" for prob in probabilities]
    frame = build_submission_frame(
        sample_ids=sample_ids,
        labels=labels,
        sample_submission_path=sample_submission_path,
    )
    issues = validate_submission_frame(frame, sample_submission_path=sample_submission_path)
    if issues:
        raise ValueError("Invalid submission frame: " + " | ".join(issues))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Kaggle submission format.")
    parser.add_argument("--submission", required=True, help="Path to the generated submission csv.")
    parser.add_argument("--sample", default=None, help="Optional sample submission path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.submission)
    issues = validate_submission_frame(frame, sample_submission_path=args.sample)
    if issues:
        print("Submission validation failed:")
        for issue in issues:
            print(f"- {issue}")
        raise SystemExit(1)
    print("Submission validation passed.")
