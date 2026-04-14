"""Shared parsing and descriptive-statistics helpers for Task 2."""

from __future__ import annotations

import ast
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable


EMPTY_MARKERS = {"", "na", "n/a", "nan", "none", "null", "missing", "not available"}
DATE_PATTERNS = ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d")
GROUP_CANDIDATES = (("page_id",), ("page_id", "ad_id"))


def is_blankish(raw_token: object) -> bool:
    if raw_token is None:
        return True
    return str(raw_token).strip().lower() in EMPTY_MARKERS


def number_from_text(raw_token: object) -> float | None:
    if is_blankish(raw_token):
        return None
    polished_token = str(raw_token).strip()
    for removable_piece in ("$", ","):
        polished_token = polished_token.replace(removable_piece, "")
    if polished_token.endswith("%"):
        polished_token = polished_token[:-1]
    try:
        return float(polished_token)
    except ValueError:
        return None


def date_from_text(raw_token: object) -> datetime | None:
    if is_blankish(raw_token):
        return None
    polished_token = str(raw_token).strip()
    for date_pattern in DATE_PATTERNS:
        try:
            return datetime.strptime(polished_token, date_pattern)
        except ValueError:
            continue
    return None


def literal_from_text(raw_token: object) -> object | None:
    if is_blankish(raw_token):
        return None
    try:
        return ast.literal_eval(str(raw_token))
    except (ValueError, SyntaxError):
        return None


def literal_list_from_text(raw_token: object) -> list[str]:
    decoded_bundle = literal_from_text(raw_token)
    if not isinstance(decoded_bundle, list):
        return []
    return [str(item).strip() for item in decoded_bundle if str(item).strip()]


def infer_column_type(field_name: str, raw_values: Iterable[object]) -> str:
    nonblank_values = [value for value in raw_values if not is_blankish(value)]
    if not nonblank_values:
        return "empty"
    if all(number_from_text(value) is not None for value in nonblank_values):
        return "numeric"
    if all(date_from_text(value) is not None for value in nonblank_values):
        return "date"
    decoded_values = [literal_from_text(value) for value in nonblank_values[:200]]
    if decoded_values and all(isinstance(value, (dict, list)) for value in decoded_values):
        return "complex"
    return "categorical"


def sample_standard_deviation(numeric_values: list[float]) -> float:
    if len(numeric_values) < 2:
        return 0.0
    center_value = sum(numeric_values) / len(numeric_values)
    squared_gap_total = sum((value - center_value) ** 2 for value in numeric_values)
    return math.sqrt(squared_gap_total / (len(numeric_values) - 1))


def median_value(numeric_values: list[float]) -> float | None:
    if not numeric_values:
        return None
    ordered_values = sorted(numeric_values)
    middle_slot = len(ordered_values) // 2
    if len(ordered_values) % 2 == 1:
        return ordered_values[middle_slot]
    return (ordered_values[middle_slot - 1] + ordered_values[middle_slot]) / 2


def numeric_profile(numeric_values: list[float]) -> dict[str, float | int | None]:
    if not numeric_values:
        return {
            "count": 0,
            "mean": None,
            "minimum": None,
            "maximum": None,
            "std_dev": None,
            "median": None,
            "sum": None,
        }
    return {
        "count": len(numeric_values),
        "mean": sum(numeric_values) / len(numeric_values),
        "minimum": min(numeric_values),
        "maximum": max(numeric_values),
        "std_dev": sample_standard_deviation(numeric_values),
        "median": median_value(numeric_values),
        "sum": sum(numeric_values),
    }


def categorical_profile(raw_values: list[object], top_limit: int = 5) -> dict[str, object]:
    nonblank_values = [str(value) for value in raw_values if not is_blankish(value)]
    frequency_board = Counter(nonblank_values)
    top_values = frequency_board.most_common(top_limit)
    mode_value, mode_count = ("", 0)
    if top_values:
        mode_value, mode_count = top_values[0]
    return {
        "count": len(nonblank_values),
        "unique": len(frequency_board),
        "mode": mode_value,
        "mode_frequency": mode_count,
        "top_values": top_values,
    }


def date_profile(raw_values: list[object]) -> dict[str, object]:
    parsed_dates = [date_from_text(value) for value in raw_values if date_from_text(value) is not None]
    if not parsed_dates:
        return {"count": 0, "minimum": None, "maximum": None}
    return {
        "count": len(parsed_dates),
        "minimum": min(parsed_dates).date().isoformat(),
        "maximum": max(parsed_dates).date().isoformat(),
    }


def render_number(raw_number: float | int | None) -> str:
    if raw_number is None:
        return "n/a"
    if isinstance(raw_number, int):
        return f"{raw_number:,}"
    return f"{raw_number:,.2f}"


def choose_groupings(field_names: list[str]) -> list[tuple[str, ...]]:
    return [group_key for group_key in GROUP_CANDIDATES if all(field in field_names for field in group_key)]


def safe_dataset_label(csv_path: Path) -> str:
    return csv_path.name.replace("_", " ").replace(".csv", "")
