"""Generate a clean, well-structured Jupyter notebook mirroring src/netflix_eda.py."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "netflix_eda.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


cells = [
    md_cell(
        """# Netflix Movies & TV Shows — Exploratory Data Analysis

**Project 3 (Independent Project)**

This notebook explores the Netflix catalog dataset (`data/netflix_titles.csv`, 7,787 titles) across five core dimensions plus a bonus ratings & release-lag deep dive:
1. Movies vs TV Shows
2. Country-wise content distribution
3. Genre distribution
4. Year-wise trends (release year & year added)
5. Duration analysis (Movie minutes & TV Show seasons)
6. Bonus: Maturity ratings & time-to-Netflix lag"""
    ),
    code_cell(
        """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
TEAL = "#1B7F79"

DATA_PATH = Path("../data/netflix_titles.csv")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
df.head()"""
    ),
    md_cell("## Data Quality & Cleaning"),
    code_cell(
        """print("Duplicates:", df.duplicated().sum())
print("\\nMissing values:")
print(df.isna().sum()[df.isna().sum() > 0])

for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].astype("string").str.strip()

df["date_added_dt"] = pd.to_datetime(df["date_added"], errors="coerce")
df["year_added"] = df["date_added_dt"].dt.year.astype("Int64")
df["duration_value"] = pd.to_numeric(df["duration"].str.extract(r"(\\d+)")[0], errors="coerce")
df["added_lag_years"] = df["year_added"].astype("Float64") - df["release_year"]
df["rating_clean"] = df["rating"].fillna("Not Rated")

df.info()"""
    ),
    md_cell("## 1. Movies vs TV Shows"),
    code_cell(
        """type_counts = df["type"].value_counts().reindex(["Movie", "TV Show"])
display(pd.DataFrame({"count": type_counts, "pct": (type_counts / len(df) * 100).round(2)}))

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(type_counts.index, type_counts.values, color=[NETFLIX_RED, CHARCOAL], width=0.5)
for bar, val in zip(bars, type_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 100, f"{val:,} ({val/len(df)*100:.1f}%)", ha="center", fontweight="bold")
ax.set_title("Netflix Titles: Movies vs TV Shows")
ax.set_ylabel("Number of Titles")
sns.despine()
plt.show()"""
    ),
    md_cell("## 2. Country-wise Content Distribution"),
    code_cell(
        """countries = df[["show_id", "type", "country"]].dropna(subset=["country"]).copy()
countries["country"] = countries["country"].str.split(",")
countries = countries.explode("country")
countries["country"] = countries["country"].str.strip()
countries = countries[countries["country"] != ""]

top15_countries = countries["country"].value_counts().head(15)
display(top15_countries)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(top15_countries.index[::-1], top15_countries.values[::-1], color=NETFLIX_RED)
ax.set_title("Top 15 Content-Producing Countries on Netflix")
ax.set_xlabel("Number of Title Credits")
sns.despine()
plt.show()"""
    ),
    md_cell("## 3. Genre Distribution"),
    code_cell(
        """genres = df[["show_id", "type", "duration_value", "listed_in"]].dropna(subset=["listed_in"]).copy()
genres["listed_in"] = genres["listed_in"].str.split(",")
genres = genres.explode("listed_in")
genres["listed_in"] = genres["listed_in"].str.strip()

top15_genres = genres["listed_in"].value_counts().head(15)
display(top15_genres)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(top15_genres.index[::-1], top15_genres.values[::-1], color=CHARCOAL)
ax.set_title("Top 15 Genres Overall")
ax.set_xlabel("Number of Title Tags")
sns.despine()
plt.show()"""
    ),
    md_cell("## 4. Year-wise Trends"),
    code_cell(
        """rel = df[(df["release_year"] >= 2000) & (df["release_year"] <= 2020)].groupby(["release_year", "type"]).size().unstack(fill_value=0)
added = df.dropna(subset=["year_added"])
added = added[(added["year_added"] >= 2012) & (added["year_added"] <= 2020)].groupby(["year_added", "type"]).size().unstack(fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
rel.plot(ax=axes[0], marker="o", color=[NETFLIX_RED, CHARCOAL], title="Original Release Year (2000-2020)")
added.plot(kind="bar", stacked=True, ax=axes[1], color=[NETFLIX_RED, CHARCOAL], title="Titles Added to Netflix (2012-2020)")
axes[1].tick_params(axis="x", rotation=0)
sns.despine()
plt.tight_layout()
plt.show()"""
    ),
    md_cell("## 5. Duration Analysis"),
    code_cell(
        """movies = df[df["type"] == "Movie"].dropna(subset=["duration_value"])
shows = df[df["type"] == "TV Show"].dropna(subset=["duration_value"])

print(movies["duration_value"].describe())
print(f"\\nSingle-season TV shows: {(shows['duration_value'] == 1).mean()*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(movies["duration_value"], bins=40, kde=True, color=NETFLIX_RED, ax=axes[0])
axes[0].axvline(movies["duration_value"].median(), color=CHARCOAL, linestyle="--", label=f"Median: {movies['duration_value'].median():.0f} min")
axes[0].set_title("Movie Runtime Distribution (Minutes)")
axes[0].legend()

season_counts = shows["duration_value"].clip(upper=7).astype(int).value_counts().sort_index()
labels = [f"{i}S" if i < 7 else "7+S" for i in season_counts.index]
axes[1].bar(labels, season_counts.values, color=CHARCOAL)
axes[1].set_title("TV Show Seasons Distribution")
axes[1].set_ylabel("Number of TV Shows")
sns.despine()
plt.tight_layout()
plt.show()"""
    ),
    md_cell(
        """## 6. Key Findings Summary

See the full report and high-resolution figures in [`../README.md`](../README.md) and [`../outputs/figures/`](../outputs/figures/), generated reproducibly by running:

```bash
python src/netflix_eda.py
```"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Notebook written to {NB_PATH}")
