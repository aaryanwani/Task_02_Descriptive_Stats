# Task_02_Descriptive_Stats

This repository completes Milestone A from Research Tasks 2 and 3: descriptive statistics with pure Python, Pandas, and Polars. It analyzes the Task 2 Facebook political ads dataset from the 2024 U.S. presidential election and adds grouped analysis by `page_id` and by the combination of `page_id` and `ad_id`.

The scripts systematically analyze the dataset structure, infer column types, report missingness, compute descriptive statistics, and compare grouped advertising patterns across pages and individual ads.

## Dataset

Source: Google Drive Task 2 dataset

https://drive.google.com/file/d/1UPo11lH2Mlk2cnLtjv8P9XqlKitms-gp/view?usp=sharing

Expected file name after unzipping:

```text
2024_fb_ads_president_scored_anon.csv
```

Do not commit the CSV. Place it at:

```text
data/2024_fb_ads_president_scored_anon.csv
```

or pass the file path directly when running any script.

## Setup

The pure-Python script uses only the standard library. The Pandas and Polars scripts need the packages in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This project was verified with Python 3.14.3, Pandas 3.0.2, and Polars 1.39.3.

## Run

If the CSV is in `data/`:

```bash
python pure_python_stats.py
python pandas_stats.py
python polars_stats.py
```

If the CSV is elsewhere:

```bash
python pure_python_stats.py "/path/to/2024_fb_ads_president_scored_anon.csv"
python pandas_stats.py "/path/to/2024_fb_ads_president_scored_anon.csv"
python polars_stats.py "/path/to/2024_fb_ads_president_scored_anon.csv"
```

Optional display controls:

```bash
python polars_stats.py "/path/to/2024_fb_ads_president_scored_anon.csv" --top-limit 3 --group-detail-limit 1
```

## What The Scripts Compute

For every column, the scripts infer whether the values are numeric, dates, categorical text, or complex structures such as dictionaries and lists.

For numeric columns, each script computes count, mean, minimum, maximum, sample standard deviation, median, and sum.

For non-numeric columns, each script computes non-null count, number of unique values, mode with frequency, and top values by frequency.

For the dataset overall, each script reports total row count, total column count, missing value counts and percentages, and inferred data types.

For grouped analysis, each script analyzes:

- `page_id`
- `page_id` plus `ad_id`

The grouped output reports top groups by row count and by key numeric totals such as `estimated_spend`, `estimated_impressions`, and `estimated_audience_size`. The scripts also print detailed grouped statistics for the largest groups.

## Summary Of Findings

The dataset contains 246,745 rows and 41 columns. The Task 2 file differs from Task 1 because it uses exact numeric fields such as `estimated_spend`, `estimated_impressions`, and `estimated_audience_size`, while also adding complex nested columns such as `delivery_by_region` and `demographic_distribution`.

Missingness is low. The only notable missing column is `bylines`, with 1,009 missing values, or 0.41 percent of rows. The main spending, impression, audience, page, ad, and message-label fields are complete.

Total estimated spend is $261,868,355. The mean estimated spend per ad is $1,061.29, while the median is only $49. This large gap shows that spending is highly skewed: many ads are small purchases, while a smaller number of ads account for a large share of the money.

The top bylines by estimated spend are `HARRIS VICTORY FUND` at $52,878,538, `HARRIS FOR PRESIDENT` at $46,565,262, and `BIDEN VICTORY FUND` at $34,473,611. The leading Republican-side bylines in the top group are `Trump National Committee JFC` at $11,561,921 and `DONALD J. TRUMP FOR PRESIDENT 2024, INC.` at $9,051,888.

Grouped by `page_id`, the largest page group contains 55,503 ads and accounts for $82,795,647 in estimated spend. The next largest groups contain 23,988 ads and 14,822 ads. Grouping shows that page-level activity is highly concentrated, not evenly distributed across the 4,475 unique page IDs.

Grouped by `page_id` and `ad_id`, most groups contain exactly one row because `ad_id` is unique in this dataset. That result is still useful: it confirms that the page/ad grouping mostly represents individual ad records rather than repeated observations.

Candidate mentions are concentrated as well. The most frequent parsed mentions are `Donald Trump` with 78,324 appearances, `Kamala Harris` with 53,239, `Joe Biden` with 24,247, `President Trump` with 22,153, and `President Biden` with 16,517.

The most common ad creation dates cluster near the end of the campaign. The top dates are 2024-10-27 with 8,619 ads, 2024-10-28 with 7,356, and 2024-10-26 with 6,414. This suggests a major late-cycle advertising push in the final stretch before Election Day.

These findings matter because they show how political advertising spending is concentrated among a few major organizations and intensifies close to election dates. That pattern reflects real campaign strategy: campaigns and allied organizations spend heavily during moments when voter persuasion, turnout, fundraising, and narrative control are most urgent.

Such patterns are important for understanding the role of money in democratic processes and for supporting further research in political science, campaign communication, and media transparency.

## Comparison Of Approaches

The pure Python implementation required explicit handling of missing values, type inference, statistical formulas, grouped dictionaries, and edge cases. This made the analysis transparent and forced every assumption into the code.

The Pandas implementation was more concise for `describe()`, `value_counts()`, `nunique()`, and `groupby()`. It was easier to express grouped summaries, but the script still needed custom cleaning so that Pandas did not silently treat numeric-looking strings or complex values incorrectly.

The Polars implementation used stricter typing and expression-based transformations. It was fast and clear for grouped aggregation, but its syntax required more care than Pandas, especially around value counts, nulls, and string-to-number conversion.

The Pandas and Polars implementations explicitly compare their numeric outputs against the same manual formulas used in the pure-Python logic. The numeric results matched, confirming that all three approaches are applying consistent assumptions about missing values, type conversion, and sample standard deviation.

See `REFLECTION.md` for a longer discussion of the three approaches and the research questions.

## Repository Contents

- `pure_python_stats.py`: descriptive statistics and grouped analysis using the standard library.
- `pandas_stats.py`: equivalent analysis using Pandas.
- `polars_stats.py`: equivalent analysis using Polars.
- `stats_helpers.py`: shared parsing, type inference, and statistics helpers.
- `requirements.txt`: dependencies for Pandas and Polars.
- `REFLECTION.md`: comparison of the three approaches and research-question responses.
- `data/README.md`: dataset download and placement instructions.
