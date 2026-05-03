from __future__ import annotations

from datetime import datetime, timezone
from math import log1p
from typing import Any


def normalize_code(code: str) -> str:
    return code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def extract_year(timestamp: Any) -> int:
    if timestamp is None:
        return -1
    if isinstance(timestamp, str):
        value = timestamp.strip()
        if value.isdigit():
            number = int(value)
            if len(value) == 4:
                return number
            timestamp = number
        else:
            return -1
    if isinstance(timestamp, (int, float)):
        number = int(timestamp)
        if number == 0:
            return 0
        if 1900 <= number <= 2100:
            return number
        if number > 100_000_000:
            try:
                return datetime.fromtimestamp(number, tz=timezone.utc).year
            except (OverflowError, OSError, ValueError):
                return -1
    return -1


def build_model_text(record: dict[str, Any], include_status: bool, include_timestamp: bool) -> str:
    code = normalize_code(record.get("code", ""))
    prefix: list[str] = []
    if include_status and "status" in record:
        prefix.append(f"# status: {record['status']}")
    if include_timestamp and "timestamp" in record:
        prefix.append(f"# timestamp: {record['timestamp']}")
    if prefix:
        return "\n".join(prefix + [code])
    return code


def build_numeric_features(record: dict[str, Any]) -> list[float]:
    code = normalize_code(record.get("code", ""))
    lines = code.split("\n") if code else []
    line_count = max(len(lines), 1)
    char_count = len(code)
    comment_markers = code.count("#") + code.count("//") + code.count("/*")
    non_ascii_chars = sum(ord(char) > 127 for char in code)
    year = extract_year(record.get("timestamp"))
    return [
        log1p(char_count),
        log1p(line_count),
        comment_markers / line_count,
        non_ascii_chars / max(char_count, 1),
        float(year),
    ]
