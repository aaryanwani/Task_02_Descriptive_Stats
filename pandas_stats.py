#!/usr/bin/env python3
"""Task 2 descriptive statistics using Pandas."""

from __future__ import annotations

import argparse
import math
from io import StringIO
from pathlib import Path

import pandas as pd

from stats_helpers import (
    DATE_PATTERNS,
    EMPTY_MARKERS,
    categorical_profile,
    choose_groupings,
    date_profile,
    infer_column_type,
    is_blankish,
    literal_list_from_text,
    number_from_text,
    numeric_profile,
    render_number,
    safe_dataset_label,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser_shell = argparse.ArgumentParser(
        description="Compute Task 2 statistics and grouped analysis with Pandas."
    )
    parser_shell.add_argument(
        "csv_path",
        nargs="?",
        default="data/2024_fb_ads_president_scored_anon.csv",
        help="Path to the Task 2 Facebook ads CSV.",
    )
    parser_shell.add_argument("--top-limit", type=int, default=5)
    parser_shell.add_argument("--group-detail-limit", type=int, default=3)
    return parser_shell


def numeric_series_from_text(source_series: pd.Series) -> pd.Series:
    polished_series = source_series.astype(str).str.strip()
    polished_series = polished_series.str.replace("$", "", regex=False)
    polished_series = polished_series.str.replace(",", "", regex=False)
    polished_series = polished_series.str.replace("%", "", regex=False)
    polished_series = polished_series.mask(polished_series.str.lower().isin(EMPTY_MARKERS))
    return pd.to_numeric(polished_series, errors="coerce")


def date_series_from_text(source_series: pd.Series) -> pd.Series:
    parsed_series = pd.Series(pd.NaT, index=source_series.index, dtype="datetime64[ns]")
    for date_pattern in DATE_PATTERNS:
        fresh_attempt = pd.to_datetime(source_series, format=date_pattern, errors="coerce")
        parsed_series = parsed_series.fillna(fresh_attempt)
    return parsed_series


def build_typed_frame(ad_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    typed_frame = pd.DataFrame(index=ad_frame.index)
    type_ledger: dict[str, str] = {}

    for field_name in ad_frame.columns:
        field_type = infer_column_type(field_name, ad_frame[field_name].tolist())
        type_ledger[field_name] = field_type
        if field_type == "numeric":
            typed_frame[field_name] = numeric_series_from_text(ad_frame[field_name])
        elif field_type == "date":
            typed_frame[field_name] = date_series_from_text(ad_frame[field_name])
        else:
            typed_frame[field_name] = ad_frame[field_name].mask(ad_frame[field_name].map(is_blankish))

    return typed_frame, type_ledger


def print_basic_structure(csv_path: Path, ad_frame: pd.DataFrame) -> None:
    print("PANDAS TASK 2 DESCRIPTIVE STATISTICS")
    print("=" * 38)
    print(f"Dataset: {safe_dataset_label(csv_path)}")
    print(f"CSV path: {csv_path}")
    print(f"Shape: {ad_frame.shape[0]:,} rows x {ad_frame.shape[1]:,} columns")
    print()
    print("Raw dtypes")
    print("-" * 10)
    print(ad_frame.dtypes.to_string())
    print()
    print("info()")
    print("-" * 6)
    buffer_harbor = StringIO()
    ad_frame.info(buf=buffer_harbor)
    print(buffer_harbor.getvalue())


def print_missing_report(ad_frame: pd.DataFrame, type_ledger: dict[str, str]) -> None:
    print("Missing values and inferred data types")
    print("-" * 39)
    missing_counts = ad_frame.apply(lambda series: series.map(is_blankish).sum())
    missing_percentages = missing_counts / len(ad_frame) * 100
    for field_name in ad_frame.columns:
        print(
            f"{field_name}: missing={int(missing_counts[field_name]):,} "
            f"({missing_percentages[field_name]:.2f}%), inferred_type={type_ledger[field_name]}"
        )


def print_describe_blocks(typed_frame: pd.DataFrame) -> None:
    print()
    print("DataFrame.describe(include='all') on typed columns")
    print("-" * 50)
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(typed_frame.describe(include="all").to_string())


def print_column_profiles(
    ad_frame: pd.DataFrame,
    type_ledger: dict[str, str],
    top_limit: int,
) -> None:
    print()
    print("Column-level statistics")
    print("-" * 23)
    for field_name in ad_frame.columns:
        field_type = type_ledger[field_name]
        print()
        print(f"[{field_name}] {field_type}")
        raw_values = ad_frame[field_name].tolist()
        if field_type == "numeric":
            numeric_values = [number_from_text(value) for value in raw_values if number_from_text(value) is not None]
            stats_card = numeric_profile(numeric_values)
            print(
                "count={count}, mean={mean}, min={minimum}, max={maximum}, "
                "std_dev={std_dev}, median={median}, sum={sum}".format(
                    count=render_number(stats_card["count"]),
                    mean=render_number(stats_card["mean"]),
                    minimum=render_number(stats_card["minimum"]),
                    maximum=render_number(stats_card["maximum"]),
                    std_dev=render_number(stats_card["std_dev"]),
                    median=render_number(stats_card["median"]),
                    sum=render_number(stats_card["sum"]),
                )
            )
        elif field_type == "date":
            stats_card = date_profile(raw_values)
            print(
                f"count={stats_card['count']:,}, min={stats_card['minimum']}, "
                f"max={stats_card['maximum']}"
            )
        else:
            stats_card = categorical_profile(raw_values, top_limit)
            print(
                f"count={stats_card['count']:,}, unique={stats_card['unique']:,}, "
                f"mode={stats_card['mode']!r}, mode_frequency={stats_card['mode_frequency']:,}"
            )
            print("top values:")
            for value_label, value_count in stats_card["top_values"]:
                print(f"  - {value_label!r}: {value_count:,}")


def print_numeric_verification(ad_frame: pd.DataFrame, type_ledger: dict[str, str]) -> None:
    print()
    print("Numeric verification against manual formulas")
    print("-" * 45)
    for field_name, field_type in type_ledger.items():
        if field_type != "numeric":
            continue
        pandas_series = numeric_series_from_text(ad_frame[field_name])
        pandas_card = {
            "count": int(pandas_series.count()),
            "mean": pandas_series.mean(),
            "minimum": pandas_series.min(),
            "maximum": pandas_series.max(),
            "std_dev": pandas_series.std(ddof=1) if pandas_series.count() > 1 else 0.0,
            "median": pandas_series.median(),
        }
        manual_card = numeric_profile([float(value) for value in pandas_series.dropna().tolist()])
        fields_agree = True
        for stat_name in ("count", "mean", "minimum", "maximum", "std_dev", "median"):
            manual_value = manual_card[stat_name]
            pandas_value = pandas_card[stat_name]
            if manual_value is None and pd.isna(pandas_value):
                continue
            if stat_name == "count":
                fields_agree = fields_agree and int(manual_value) == int(pandas_value)
            else:
                fields_agree = fields_agree and math.isclose(
                    float(manual_value), float(pandas_value), rel_tol=1e-9, abs_tol=1e-9
                )
        print(f"[{field_name}] match={fields_agree}")


def print_grouped_analysis(
    typed_frame: pd.DataFrame,
    type_ledger: dict[str, str],
    grouping_fields: tuple[str, ...],
    top_limit: int,
    group_detail_limit: int,
) -> None:
    numeric_fields = [field for field, field_type in type_ledger.items() if field_type == "numeric"]
    grouped_frame = typed_frame.groupby(list(grouping_fields), dropna=False)
    row_counts = grouped_frame.size().sort_values(ascending=False)

    print()
    print(f"Grouped overview by {', '.join(grouping_fields)}")
    print("-" * (20 + len(', '.join(grouping_fields))))
    print("Top groups by row count:")
    print(row_counts.head(top_limit).to_string())

    for metric_name in ("estimated_spend", "estimated_impressions", "estimated_audience_size"):
        if metric_name not in numeric_fields:
            continue
        print()
        print(f"Top groups by {metric_name} sum:")
        metric_totals = grouped_frame[metric_name].sum().sort_values(ascending=False)
        print(metric_totals.head(top_limit).to_string())

    print()
    print(f"Detailed grouped statistics for top {group_detail_limit} groups")
    print("-" * 54)
    for group_key in row_counts.head(group_detail_limit).index:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_mask = pd.Series(True, index=typed_frame.index)
        for field_name, key_value in zip(grouping_fields, group_key):
            group_mask &= typed_frame[field_name].fillna("").eq("" if pd.isna(key_value) else key_value)
        group_slice = typed_frame[group_mask]
        print()
        print(f"GROUP: {' | '.join(str(value) for value in group_key)}")
        print(group_slice.describe(include="all").to_string())


def print_campaign_findings(ad_frame: pd.DataFrame) -> None:
    spend_series = numeric_series_from_text(ad_frame["estimated_spend"])
    enriched_frame = ad_frame.assign(estimated_spend_numeric=spend_series)

    mention_counter: dict[str, int] = {}
    for mention_pack in ad_frame["illuminating_mentions"].map(literal_list_from_text):
        for mention_name in mention_pack:
            mention_counter[mention_name] = mention_counter.get(mention_name, 0) + 1

    print()
    print("Campaign-focused findings")
    print("-" * 25)
    print(f"Total estimated spend: ${spend_series.sum():,.2f}")

    print()
    print("Top bylines by estimated spend:")
    print(enriched_frame.groupby("bylines", dropna=False)["estimated_spend_numeric"].sum().sort_values(ascending=False).head(10).to_string())

    print()
    print("Top page_id values by estimated spend:")
    print(enriched_frame.groupby("page_id", dropna=False)["estimated_spend_numeric"].sum().sort_values(ascending=False).head(10).to_string())

    print()
    print("Most frequent candidate mentions:")
    for mention_name, mention_count in sorted(mention_counter.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  - {mention_name}: {mention_count:,}")

    print()
    print("Most common ad creation dates:")
    print(ad_frame["ad_creation_time"].value_counts().head(10).to_string())


def main() -> None:
    parser_shell = build_argument_parser()
    cli_bundle = parser_shell.parse_args()
    csv_path = Path(cli_bundle.csv_path).expanduser()

    if not csv_path.exists():
        raise SystemExit(
            f"Could not find {csv_path}. Place the dataset at "
            "data/2024_fb_ads_president_scored_anon.csv or pass its path."
        )

    ad_frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    typed_frame, type_ledger = build_typed_frame(ad_frame)

    print_basic_structure(csv_path, ad_frame)
    print_missing_report(ad_frame, type_ledger)
    print_describe_blocks(typed_frame)
    print_column_profiles(ad_frame, type_ledger, cli_bundle.top_limit)
    print_numeric_verification(ad_frame, type_ledger)
    for grouping_fields in choose_groupings(list(ad_frame.columns)):
        print_grouped_analysis(
            typed_frame,
            type_ledger,
            grouping_fields,
            cli_bundle.top_limit,
            cli_bundle.group_detail_limit,
        )
    print_campaign_findings(ad_frame)


if __name__ == "__main__":
    main()
