#!/usr/bin/env python3
"""Task 2 descriptive statistics using Polars."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import polars as pl

from stats_helpers import (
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
        description="Compute Task 2 statistics and grouped analysis with Polars."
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


def numeric_expression(field_name: str) -> pl.Expr:
    return (
        pl.col(field_name)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.replace_all(r"[$,%]", "")
        .cast(pl.Float64, strict=False)
        .alias(field_name)
    )


def cleaned_text_expression(field_name: str) -> pl.Expr:
    return (
        pl.when(
            pl.col(field_name)
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_lowercase()
            .is_in(["", "na", "n/a", "nan", "none", "null", "missing", "not available"])
        )
        .then(None)
        .otherwise(pl.col(field_name))
        .alias(field_name)
    )


def build_typed_frame(ad_frame: pl.DataFrame, type_ledger: dict[str, str]) -> pl.DataFrame:
    typed_expressions: list[pl.Expr] = []
    for field_name in ad_frame.columns:
        if type_ledger[field_name] == "numeric":
            typed_expressions.append(numeric_expression(field_name))
        else:
            typed_expressions.append(cleaned_text_expression(field_name))
    return ad_frame.select(typed_expressions)


def print_basic_structure(csv_path: Path, ad_frame: pl.DataFrame) -> None:
    print("POLARS TASK 2 DESCRIPTIVE STATISTICS")
    print("=" * 38)
    print(f"Dataset: {safe_dataset_label(csv_path)}")
    print(f"CSV path: {csv_path}")
    print(f"Shape: {ad_frame.height:,} rows x {ad_frame.width:,} columns")
    print()
    print("Raw schema")
    print("-" * 10)
    for field_name, field_type in ad_frame.schema.items():
        print(f"{field_name}: {field_type}")


def print_missing_report(
    ad_frame: pl.DataFrame,
    type_ledger: dict[str, str],
    column_harvest: dict[str, list[str]],
) -> None:
    print()
    print("Missing values and inferred data types")
    print("-" * 39)
    for field_name in ad_frame.columns:
        missing_count = sum(1 for value in column_harvest[field_name] if is_blankish(value))
        missing_share = missing_count / ad_frame.height * 100 if ad_frame.height else 0
        print(
            f"{field_name}: missing={missing_count:,} ({missing_share:.2f}%), "
            f"inferred_type={type_ledger[field_name]}"
        )


def print_describe_blocks(typed_frame: pl.DataFrame) -> None:
    print()
    print("DataFrame.describe() on typed columns")
    print("-" * 39)
    print(typed_frame.describe())


def print_column_profiles(
    ad_frame: pl.DataFrame,
    column_harvest: dict[str, list[str]],
    type_ledger: dict[str, str],
    top_limit: int,
) -> None:
    print()
    print("Column-level statistics")
    print("-" * 23)
    for field_name in ad_frame.columns:
        field_type = type_ledger[field_name]
        raw_values = column_harvest[field_name]
        print()
        print(f"[{field_name}] {field_type}")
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

        if field_type in {"categorical", "complex"}:
            value_counts = ad_frame.select(pl.col(field_name).value_counts(sort=True).alias(field_name)).unnest(
                field_name
            )
            print("polars value_counts() preview:")
            print(value_counts.head(top_limit))


def print_numeric_verification(typed_frame: pl.DataFrame, type_ledger: dict[str, str]) -> None:
    print()
    print("Numeric verification against manual formulas")
    print("-" * 45)
    for field_name, field_type in type_ledger.items():
        if field_type != "numeric":
            continue
        polars_series = typed_frame[field_name].drop_nulls()
        polars_card = {
            "count": polars_series.len(),
            "mean": polars_series.mean(),
            "minimum": polars_series.min(),
            "maximum": polars_series.max(),
            "std_dev": polars_series.std(ddof=1) if polars_series.len() > 1 else 0.0,
            "median": polars_series.median(),
        }
        manual_card = numeric_profile([float(value) for value in polars_series.to_list()])
        fields_agree = True
        for stat_name in ("count", "mean", "minimum", "maximum", "std_dev", "median"):
            manual_value = manual_card[stat_name]
            polars_value = polars_card[stat_name]
            if stat_name == "count":
                fields_agree = fields_agree and int(manual_value) == int(polars_value)
            else:
                fields_agree = fields_agree and math.isclose(
                    float(manual_value), float(polars_value), rel_tol=1e-9, abs_tol=1e-9
                )
        print(f"[{field_name}] match={fields_agree}")


def print_grouped_analysis(
    typed_frame: pl.DataFrame,
    type_ledger: dict[str, str],
    grouping_fields: tuple[str, ...],
    top_limit: int,
    group_detail_limit: int,
) -> None:
    numeric_fields = [field for field, field_type in type_ledger.items() if field_type == "numeric"]
    row_counts = (
        typed_frame.group_by(list(grouping_fields))
        .agg(pl.len().alias("row_count"))
        .sort("row_count", descending=True)
    )

    print()
    print(f"Grouped overview by {', '.join(grouping_fields)}")
    print("-" * (20 + len(", ".join(grouping_fields))))
    print("Top groups by row count:")
    print(row_counts.head(top_limit))

    aggregation_expressions: list[pl.Expr] = [pl.len().alias("row_count")]
    for field_name in numeric_fields:
        aggregation_expressions.extend(
            [
                pl.col(field_name).count().alias(f"{field_name}_count"),
                pl.col(field_name).mean().alias(f"{field_name}_mean"),
                pl.col(field_name).min().alias(f"{field_name}_min"),
                pl.col(field_name).max().alias(f"{field_name}_max"),
                pl.col(field_name).std().alias(f"{field_name}_std"),
                pl.col(field_name).median().alias(f"{field_name}_median"),
                pl.col(field_name).sum().alias(f"{field_name}_sum"),
            ]
        )
    grouped_stats = typed_frame.group_by(list(grouping_fields)).agg(aggregation_expressions)

    for metric_name in ("estimated_spend", "estimated_impressions", "estimated_audience_size"):
        metric_sum = f"{metric_name}_sum"
        if metric_sum not in grouped_stats.columns:
            continue
        print()
        print(f"Top groups by {metric_name} sum:")
        print(grouped_stats.select([*grouping_fields, metric_sum]).sort(metric_sum, descending=True).head(top_limit))

    print()
    print(f"Detailed grouped numeric statistics for top {group_detail_limit} row-count groups:")
    top_group_keys = row_counts.head(group_detail_limit).select(list(grouping_fields)).iter_rows()
    for group_key in top_group_keys:
        filters = [pl.col(field_name) == key_value for field_name, key_value in zip(grouping_fields, group_key)]
        group_slice = grouped_stats.filter(*filters)
        print(group_slice)


def print_campaign_findings(ad_frame: pl.DataFrame, column_harvest: dict[str, list[str]]) -> None:
    typed_spend = ad_frame.select(numeric_expression("estimated_spend")).to_series()
    spend_values = [value or 0.0 for value in typed_spend.to_list()]
    total_spend = sum(spend_values)

    page_spend: dict[str, float] = {}
    byline_spend: dict[str, float] = {}
    mention_counter: dict[str, int] = {}

    for row_index, spend_value in enumerate(spend_values):
        page_id = column_harvest["page_id"][row_index]
        byline_name = column_harvest["bylines"][row_index] or "(missing byline)"
        page_spend[page_id] = page_spend.get(page_id, 0.0) + spend_value
        byline_spend[byline_name] = byline_spend.get(byline_name, 0.0) + spend_value
        for mention_name in literal_list_from_text(column_harvest["illuminating_mentions"][row_index]):
            mention_counter[mention_name] = mention_counter.get(mention_name, 0) + 1

    print()
    print("Campaign-focused findings")
    print("-" * 25)
    print(f"Total estimated spend: ${total_spend:,.2f}")

    print()
    print("Top bylines by estimated spend:")
    for byline_name, spend_total in sorted(byline_spend.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  - {byline_name}: ${spend_total:,.2f}")

    print()
    print("Top page_id values by estimated spend:")
    for page_id, spend_total in sorted(page_spend.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  - {page_id}: ${spend_total:,.2f}")

    print()
    print("Most frequent candidate mentions:")
    for mention_name, mention_count in sorted(mention_counter.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  - {mention_name}: {mention_count:,}")

    print()
    print("Most common ad creation dates:")
    print(ad_frame.select(pl.col("ad_creation_time").value_counts(sort=True)).head(10))


def main() -> None:
    parser_shell = build_argument_parser()
    cli_bundle = parser_shell.parse_args()
    csv_path = Path(cli_bundle.csv_path).expanduser()

    if not csv_path.exists():
        raise SystemExit(
            f"Could not find {csv_path}. Place the dataset at "
            "data/2024_fb_ads_president_scored_anon.csv or pass its path."
        )

    ad_frame = pl.read_csv(csv_path, infer_schema=False, null_values=[], ignore_errors=True)
    column_harvest = {field_name: ad_frame[field_name].to_list() for field_name in ad_frame.columns}
    type_ledger = {
        field_name: infer_column_type(field_name, column_harvest[field_name]) for field_name in ad_frame.columns
    }
    typed_frame = build_typed_frame(ad_frame, type_ledger)

    print_basic_structure(csv_path, ad_frame)
    print_missing_report(ad_frame, type_ledger, column_harvest)
    print_describe_blocks(typed_frame)
    print_column_profiles(ad_frame, column_harvest, type_ledger, cli_bundle.top_limit)
    print_numeric_verification(typed_frame, type_ledger)
    for grouping_fields in choose_groupings(ad_frame.columns):
        print_grouped_analysis(
            typed_frame,
            type_ledger,
            grouping_fields,
            cli_bundle.top_limit,
            cli_bundle.group_detail_limit,
        )
    print_campaign_findings(ad_frame, column_harvest)


if __name__ == "__main__":
    main()
