#!/usr/bin/env python3
"""Task 2 descriptive statistics using only the Python standard library."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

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
        description="Compute Task 2 statistics and grouped analysis without third-party packages."
    )
    parser_shell.add_argument(
        "csv_path",
        nargs="?",
        default="data/2024_fb_ads_president_scored_anon.csv",
        help="Path to the Task 2 Facebook ads CSV.",
    )
    parser_shell.add_argument("--top-limit", type=int, default=5)
    parser_shell.add_argument(
        "--group-detail-limit",
        type=int,
        default=3,
        help="Number of largest groups to print with full column-level detail.",
    )
    return parser_shell


def load_column_harvest(csv_path: Path) -> tuple[list[str], dict[str, list[str]], int]:
    with csv_path.open(newline="", encoding="utf-8-sig") as source_stream:
        ledger_reader = csv.DictReader(source_stream)
        if ledger_reader.fieldnames is None:
            raise ValueError("The CSV has no header row.")

        field_roster = list(ledger_reader.fieldnames)
        column_harvest: dict[str, list[str]] = {field_name: [] for field_name in field_roster}
        observed_rows = 0

        for ledger_record in ledger_reader:
            observed_rows += 1
            for field_name in field_roster:
                column_harvest[field_name].append(ledger_record.get(field_name, ""))

    return field_roster, column_harvest, observed_rows


def print_dataset_overview(
    csv_path: Path,
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    observed_rows: int,
) -> dict[str, str]:
    print("PURE PYTHON TASK 2 DESCRIPTIVE STATISTICS")
    print("=" * 45)
    print(f"Dataset: {safe_dataset_label(csv_path)}")
    print(f"CSV path: {csv_path}")
    print(f"Total row count: {observed_rows:,}")
    print(f"Total column count: {len(field_roster):,}")
    print()
    print("Missing values and inferred data types")
    print("-" * 39)

    type_ledger: dict[str, str] = {}
    for field_name in field_roster:
        missing_count = sum(1 for value in column_harvest[field_name] if is_blankish(value))
        missing_share = (missing_count / observed_rows * 100) if observed_rows else 0
        field_type = infer_column_type(field_name, column_harvest[field_name])
        type_ledger[field_name] = field_type
        print(
            f"{field_name}: missing={missing_count:,} ({missing_share:.2f}%), "
            f"inferred_type={field_type}"
        )
    return type_ledger


def print_column_profiles(
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    type_ledger: dict[str, str],
    top_limit: int,
) -> None:
    print()
    print("Column-level statistics")
    print("-" * 23)
    for field_name in field_roster:
        raw_values = column_harvest[field_name]
        field_type = type_ledger[field_name]
        print()
        print(f"[{field_name}] {field_type}")

        if field_type == "numeric":
            numeric_values = [
                number_from_text(value) for value in raw_values if number_from_text(value) is not None
            ]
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


def group_key_at_index(
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    grouping_fields: tuple[str, ...],
    row_index: int,
) -> tuple[str, ...]:
    return tuple(column_harvest[field_name][row_index] for field_name in grouping_fields)


def print_group_overview(
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    type_ledger: dict[str, str],
    observed_rows: int,
    grouping_fields: tuple[str, ...],
    top_limit: int,
) -> list[tuple[str, ...]]:
    group_counts: Counter[tuple[str, ...]] = Counter()
    numeric_totals: defaultdict[tuple[str, ...], defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    numeric_fields = [field for field, field_type in type_ledger.items() if field_type == "numeric"]

    for row_index in range(observed_rows):
        group_key = group_key_at_index(field_roster, column_harvest, grouping_fields, row_index)
        group_counts[group_key] += 1
        for field_name in numeric_fields:
            numeric_value = number_from_text(column_harvest[field_name][row_index])
            if numeric_value is not None:
                numeric_totals[group_key][field_name] += numeric_value

    ranked_groups = group_counts.most_common(top_limit)
    print()
    print(f"Grouped overview by {', '.join(grouping_fields)}")
    print("-" * (20 + len(', '.join(grouping_fields))))
    print("Top groups by row count:")
    for group_key, row_count in ranked_groups:
        share = row_count / observed_rows * 100 if observed_rows else 0
        key_label = " | ".join(group_key)
        print(f"  - {key_label}: rows={row_count:,} ({share:.2f}%)")
        for metric_name in ("estimated_spend", "estimated_impressions", "estimated_audience_size"):
            if metric_name in numeric_fields:
                print(f"      {metric_name}_sum={numeric_totals[group_key][metric_name]:,.2f}")

    return [group_key for group_key, _ in ranked_groups]


def print_group_details(
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    type_ledger: dict[str, str],
    observed_rows: int,
    grouping_fields: tuple[str, ...],
    selected_groups: list[tuple[str, ...]],
    top_limit: int,
) -> None:
    group_set = set(selected_groups)
    group_harvest: dict[tuple[str, ...], dict[str, list[str]]] = {
        group_key: {field_name: [] for field_name in field_roster} for group_key in selected_groups
    }

    for row_index in range(observed_rows):
        group_key = group_key_at_index(field_roster, column_harvest, grouping_fields, row_index)
        if group_key not in group_set:
            continue
        for field_name in field_roster:
            group_harvest[group_key][field_name].append(column_harvest[field_name][row_index])

    print()
    print(f"Detailed grouped statistics for top {len(selected_groups)} groups")
    print("-" * 54)
    for group_key in selected_groups:
        key_label = " | ".join(group_key)
        print()
        print(f"GROUP: {key_label}")
        for field_name in field_roster:
            raw_values = group_harvest[group_key][field_name]
            field_type = type_ledger[field_name]
            if field_type == "numeric":
                numeric_values = [
                    number_from_text(value) for value in raw_values if number_from_text(value) is not None
                ]
                stats_card = numeric_profile(numeric_values)
                print(
                    f"  {field_name}: count={render_number(stats_card['count'])}, "
                    f"mean={render_number(stats_card['mean'])}, min={render_number(stats_card['minimum'])}, "
                    f"max={render_number(stats_card['maximum'])}, median={render_number(stats_card['median'])}"
                )
            elif field_type == "date":
                stats_card = date_profile(raw_values)
                print(
                    f"  {field_name}: count={stats_card['count']:,}, "
                    f"min={stats_card['minimum']}, max={stats_card['maximum']}"
                )
            else:
                stats_card = categorical_profile(raw_values, top_limit)
                print(
                    f"  {field_name}: count={stats_card['count']:,}, "
                    f"unique={stats_card['unique']:,}, mode={stats_card['mode']!r}"
                )


def print_campaign_findings(
    field_roster: list[str],
    column_harvest: dict[str, list[str]],
    observed_rows: int,
) -> None:
    page_spend: defaultdict[str, float] = defaultdict(float)
    byline_spend: defaultdict[str, float] = defaultdict(float)
    mention_counter: Counter[str] = Counter()
    date_counter: Counter[str] = Counter()
    total_spend = 0.0

    for row_index in range(observed_rows):
        spend_value = number_from_text(column_harvest.get("estimated_spend", [""])[row_index]) or 0.0
        total_spend += spend_value
        page_id = column_harvest.get("page_id", [""])[row_index] or "(missing page_id)"
        byline_name = column_harvest.get("bylines", [""])[row_index] or "(missing byline)"
        page_spend[page_id] += spend_value
        byline_spend[byline_name] += spend_value
        date_counter[column_harvest.get("ad_creation_time", [""])[row_index]] += 1
        for mention_name in literal_list_from_text(column_harvest.get("illuminating_mentions", [""])[row_index]):
            mention_counter[mention_name] += 1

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
    for mention_name, mention_count in mention_counter.most_common(10):
        print(f"  - {mention_name}: {mention_count:,}")

    print()
    print("Most common ad creation dates:")
    for ad_date, ad_count in date_counter.most_common(10):
        print(f"  - {ad_date}: {ad_count:,}")


def main() -> None:
    parser_shell = build_argument_parser()
    cli_bundle = parser_shell.parse_args()
    csv_path = Path(cli_bundle.csv_path).expanduser()

    if not csv_path.exists():
        raise SystemExit(
            f"Could not find {csv_path}. Place the dataset at "
            "data/2024_fb_ads_president_scored_anon.csv or pass its path."
        )

    field_roster, column_harvest, observed_rows = load_column_harvest(csv_path)
    type_ledger = print_dataset_overview(csv_path, field_roster, column_harvest, observed_rows)
    print_column_profiles(field_roster, column_harvest, type_ledger, cli_bundle.top_limit)

    for grouping_fields in choose_groupings(field_roster):
        selected_groups = print_group_overview(
            field_roster,
            column_harvest,
            type_ledger,
            observed_rows,
            grouping_fields,
            cli_bundle.top_limit,
        )
        print_group_details(
            field_roster,
            column_harvest,
            type_ledger,
            observed_rows,
            grouping_fields,
            selected_groups[: cli_bundle.group_detail_limit],
            cli_bundle.top_limit,
        )

    print_campaign_findings(field_roster, column_harvest, observed_rows)


if __name__ == "__main__":
    main()
