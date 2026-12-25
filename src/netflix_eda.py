"""
Netflix Movies & TV Shows — Exploratory Data Analysis (EDA)
============================================================
Independent project covering:
1. Movies vs TV Shows split & share
2. Country-wise content distribution (multi-country safe)
3. Genre distribution (overall, Movies vs TV Shows)
4. Year-wise trends (release year & year added to Netflix)
5. Duration analysis (Movie minutes, TV Show seasons, genre runtime)
6. Bonus: Maturity ratings breakdown & release-to-Netflix lag

Usage:
    python src/netflix_eda.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths & Visual Theme
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "netflix_titles.csv"
FIG_DIR = ROOT / "outputs" / "figures"
METRICS_PATH = ROOT / "outputs" / "summary_metrics.json"

NETFLIX_RED = "#E50914"
CHARCOAL = "#221F1F"
SLATE = "#5F6B7A"
TEAL = "#1B7F79"
AMBER = "#D9822B"
LIGHT_GRAY = "#E6E8EC"
BG = "#FFFFFF"

TYPE_COLORS = {"Movie": NETFLIX_RED, "TV Show": CHARCOAL}


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#D0D5DD",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": CHARCOAL,
            "axes.labelsize": 10.5,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "grid.color": LIGHT_GRAY,
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "savefig.facecolor": BG,
        }
    )


def save_fig(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Load & Clean
# ---------------------------------------------------------------------------
def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    missing_before = raw.isna().sum().to_dict()
    duplicates = int(raw.duplicated().sum())

    df = raw.copy()
    # Trim string whitespace
    str_cols = df.select_dtypes(include=["object", "str"]).columns
    for col in str_cols:
        df[col] = df[col].astype("string").str.strip()

    # Parse date_added cleanly
    df["date_added_dt"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["year_added"] = df["date_added_dt"].dt.year.astype("Int64")
    df["month_added"] = df["date_added_dt"].dt.month.astype("Int64")
    df["month_name_added"] = df["date_added_dt"].dt.month_name()

    # Parse numeric duration (minutes for Movie, seasons for TV Show)
    df["duration_value"] = pd.to_numeric(
        df["duration"].str.extract(r"(\d+)")[0], errors="coerce"
    )
    df["duration_unit"] = np.where(df["type"] == "Movie", "min", "seasons")

    # Release-to-addition lag in years (non-negative subset analyzed separately)
    df["added_lag_years"] = df["year_added"].astype("Float64") - df["release_year"]

    # Fill missing categorical display columns for non-dropping summaries
    df["country_clean"] = df["country"].fillna("Unknown")
    df["director_clean"] = df["director"].fillna("Unknown")
    df["cast_clean"] = df["cast"].fillna("Unknown")
    df["rating_clean"] = df["rating"].fillna("Not Rated")

    cleaning_info = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "raw_columns": int(raw.shape[1]),
        "duplicate_rows": duplicates,
        "missing_before": {k: int(v) for k, v in missing_before.items() if v > 0},
        "release_year_min": int(df["release_year"].min()),
        "release_year_max": int(df["release_year"].max()),
        "date_added_min": str(df["date_added_dt"].min().date()),
        "date_added_max": str(df["date_added_dt"].max().date()),
    }
    return df, cleaning_info


def explode_column(df: pd.DataFrame, col: str, drop_unknown: bool = True) -> pd.DataFrame:
    sub = df[["show_id", "type", "release_year", "year_added", "duration_value", col]].copy()
    sub = sub.dropna(subset=[col])
    sub[col] = sub[col].str.split(",")
    sub = sub.explode(col)
    sub[col] = sub[col].str.strip()
    sub = sub[sub[col] != ""]
    if drop_unknown:
        sub = sub[sub[col] != "Unknown"]
    return sub


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def plot_movies_vs_tv(df: pd.DataFrame) -> dict:
    counts = df["type"].value_counts().reindex(["Movie", "TV Show"])
    total = int(counts.sum())
    pcts = counts / total * 100

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.suptitle("1. Netflix Catalog Composition: Movies vs TV Shows", fontsize=15, fontweight="bold", y=1.02, color=CHARCOAL)

    # Donut chart
    wedges, _ = axes[0].pie(
        counts.values,
        colors=[TYPE_COLORS[k] for k in counts.index],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": BG, "linewidth": 2.5},
    )
    axes[0].text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=21, fontweight="bold", color=CHARCOAL)
    axes[0].text(0, -0.15, "Total Titles", ha="center", va="center", fontsize=10, color=SLATE)
    axes[0].legend(
        wedges,
        [f"{k}: {counts[k]:,} ({pcts[k]:.1f}%)" for k in counts.index],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.1),
        frameon=False,
        ncol=1,
        fontsize=10.5,
    )
    axes[0].set_title("Share of Total Catalog", pad=10)

    # Horizontal bar chart
    y = np.arange(len(counts))
    bars = axes[1].barh(y, counts.values, color=[TYPE_COLORS[k] for k in counts.index], height=0.52)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(counts.index, fontsize=11.5, fontweight="bold")
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, counts.max() * 1.24)
    axes[1].set_xlabel("Number of Titles")
    axes[1].set_title("Title Count Comparison", pad=10)
    axes[1].grid(axis="y", visible=False)
    for bar, val, pct in zip(bars, counts.values, pcts.values):
        axes[1].text(
            val + counts.max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} titles\n({pct:.1f}%)",
            va="center",
            fontsize=10,
            color=CHARCOAL,
            fontweight="bold",
        )
    sns.despine(ax=axes[1], left=True, bottom=False)

    plt.tight_layout()
    save_fig(fig, "01_movies_vs_tv_shows.png")

    return {
        "total_titles": total,
        "movies_count": int(counts["Movie"]),
        "movies_pct": round(float(pcts["Movie"]), 2),
        "tv_shows_count": int(counts["TV Show"]),
        "tv_shows_pct": round(float(pcts["TV Show"]), 2),
        "movie_to_tv_ratio": round(float(counts["Movie"] / counts["TV Show"]), 2),
    }


def plot_countries(df: pd.DataFrame) -> dict:
    exploded = explode_column(df, "country", drop_unknown=True)
    top15 = exploded["country"].value_counts().head(15)
    top10_names = top15.head(10).index.tolist()

    # Movie vs TV Show split for top 10 countries
    ct = (
        exploded[exploded["country"].isin(top10_names)]
        .groupby(["country", "type"])
        .size()
        .unstack(fill_value=0)
        .reindex(top10_names)
    )
    ct = ct[["Movie", "TV Show"]]
    ct_share_tv = (ct["TV Show"] / ct.sum(axis=1) * 100).round(1)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "2. Country-wise Content Production (Multi-Country Titles Credited to Each Country)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
        color=CHARCOAL,
    )

    # Left: Top 15 countries overall
    y1 = np.arange(len(top15))
    colors1 = [NETFLIX_RED if i == 0 else (CHARCOAL if i < 3 else "#8C96A5") for i in range(len(top15))]
    bars = axes[0].barh(y1, top15.values, color=colors1, height=0.68)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(top15.index, fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, top15.max() * 1.18)
    axes[0].set_xlabel("Number of Title Credits")
    axes[0].set_title("Top 15 Producing Countries", pad=10)
    axes[0].grid(axis="y", visible=False)
    for bar, val in zip(bars, top15.values):
        axes[0].text(val + top15.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9, color=CHARCOAL)
    sns.despine(ax=axes[0], left=True)

    # Right: Stacked Movie vs TV Show for Top 10
    y2 = np.arange(len(ct))
    axes[1].barh(y2, ct["Movie"], color=NETFLIX_RED, height=0.65, label="Movie")
    axes[1].barh(y2, ct["TV Show"], left=ct["Movie"], color=CHARCOAL, height=0.65, label="TV Show")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(ct.index, fontsize=10)
    axes[1].invert_yaxis()
    totals10 = ct.sum(axis=1)
    axes[1].set_xlim(0, totals10.max() * 1.24)
    axes[1].set_xlabel("Number of Title Credits")
    axes[1].set_title("Top 10 Countries: Movies vs TV Shows (% TV)", pad=10)
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(frameon=False, loc="lower right")
    for idx, (tot, tv_pct) in enumerate(zip(totals10.values, ct_share_tv.values)):
        axes[1].text(tot + totals10.max() * 0.018, idx, f"{tv_pct:.0f}% TV", va="center", fontsize=8.8, color=SLATE, fontweight="bold")
    sns.despine(ax=axes[1], left=True)

    fig.text(
        0.01,
        -0.02,
        f"Note: {int(df['country'].isna().sum())} titles have missing country metadata and are excluded above. "
        f"{exploded['country'].nunique()} unique countries appear across the catalog.",
        fontsize=8.8,
        color=SLATE,
    )
    plt.tight_layout()
    save_fig(fig, "02_country_distribution.png")

    return {
        "unique_countries": int(exploded["country"].nunique()),
        "missing_country_titles": int(df["country"].isna().sum()),
        "top_10_countries": [
            {
                "country": c,
                "total": int(top15[c]),
                "movies": int(ct.loc[c, "Movie"]),
                "tv_shows": int(ct.loc[c, "TV Show"]),
                "tv_pct": float(ct_share_tv[c]),
            }
            for c in top10_names
        ],
    }


def plot_genres(df: pd.DataFrame) -> dict:
    exploded = explode_column(df, "listed_in", drop_unknown=True)
    top15_all = exploded["listed_in"].value_counts().head(15)
    top10_movie = exploded[exploded["type"] == "Movie"]["listed_in"].value_counts().head(10)
    top10_tv = exploded[exploded["type"] == "TV Show"]["listed_in"].value_counts().head(10)

    fig = plt.figure(figsize=(14.2, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.42, wspace=0.42)
    fig.suptitle("3. Genre Distribution Across Netflix (Multi-Label Categories)", fontsize=15, fontweight="bold", y=0.98, color=CHARCOAL)

    # Left spanning both rows: Top 15 overall
    ax_all = fig.add_subplot(gs[:, 0])
    y_all = np.arange(len(top15_all))
    bars = ax_all.barh(y_all, top15_all.values, color=[NETFLIX_RED if i < 3 else "#6C7582" for i in range(len(top15_all))], height=0.68)
    ax_all.set_yticks(y_all)
    ax_all.set_yticklabels(top15_all.index, fontsize=9.8)
    ax_all.invert_yaxis()
    ax_all.set_xlim(0, top15_all.max() * 1.18)
    ax_all.set_xlabel("Number of Title Tags")
    ax_all.set_title("Top 15 Genres Overall", pad=10)
    ax_all.grid(axis="y", visible=False)
    for bar, val in zip(bars, top15_all.values):
        ax_all.text(val + top15_all.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9, color=CHARCOAL)
    sns.despine(ax=ax_all, left=True)

    # Top-right: Top 10 Movie genres
    ax_m = fig.add_subplot(gs[0, 1])
    y_m = np.arange(len(top10_movie))
    bars_m = ax_m.barh(y_m, top10_movie.values, color=NETFLIX_RED, alpha=0.88, height=0.66)
    ax_m.set_yticks(y_m)
    ax_m.set_yticklabels(top10_movie.index, fontsize=9)
    ax_m.invert_yaxis()
    ax_m.set_xlim(0, top10_movie.max() * 1.18)
    ax_m.set_title("Top 10 Movie Genres", pad=8)
    ax_m.grid(axis="y", visible=False)
    for bar, val in zip(bars_m, top10_movie.values):
        ax_m.text(val + top10_movie.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8.5, color=CHARCOAL)
    sns.despine(ax=ax_m, left=True)

    # Bottom-right: Top 10 TV Show genres
    ax_t = fig.add_subplot(gs[1, 1])
    y_t = np.arange(len(top10_tv))
    bars_t = ax_t.barh(y_t, top10_tv.values, color=CHARCOAL, alpha=0.92, height=0.66)
    ax_t.set_yticks(y_t)
    ax_t.set_yticklabels(top10_tv.index, fontsize=9)
    ax_t.invert_yaxis()
    ax_t.set_xlim(0, top10_tv.max() * 1.18)
    ax_t.set_xlabel("Number of Title Tags")
    ax_t.set_title("Top 10 TV Show Genres", pad=8)
    ax_t.grid(axis="y", visible=False)
    for bar, val in zip(bars_t, top10_tv.values):
        ax_t.text(val + top10_tv.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8.5, color=CHARCOAL)
    sns.despine(ax=ax_t, left=True)

    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.19, right=0.97)
    save_fig(fig, "03_genre_distribution.png")

    avg_genres_per_title = float(exploded.groupby("show_id").size().mean())
    return {
        "unique_genres": int(exploded["listed_in"].nunique()),
        "avg_genres_per_title": round(avg_genres_per_title, 2),
        "top_10_overall": [{"genre": k, "count": int(v)} for k, v in top15_all.head(10).items()],
        "top_5_movie_genres": [{"genre": k, "count": int(v)} for k, v in top10_movie.head(5).items()],
        "top_5_tv_genres": [{"genre": k, "count": int(v)} for k, v in top10_tv.head(5).items()],
    }


def plot_year_trends(df: pd.DataFrame) -> dict:
    # Release year trend (2000-2020 complete years)
    rel = (
        df[(df["release_year"] >= 2000) & (df["release_year"] <= 2020)]
        .groupby(["release_year", "type"])
        .size()
        .unstack(fill_value=0)[["Movie", "TV Show"]]
    )

    # Year added trend (2012-2020 complete years; note 2021 is Jan-only snapshot)
    added_all = (
        df.dropna(subset=["year_added"])
        .groupby(["year_added", "type"])
        .size()
        .unstack(fill_value=0)[["Movie", "TV Show"]]
    )
    added = added_all.loc[(added_all.index >= 2012) & (added_all.index <= 2020)]
    tv_share_added = (added["TV Show"] / added.sum(axis=1) * 100).round(1)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle(
        "4. Year-wise Content Trends (Complete Years Through 2020; 2021 Partial Snapshot Excluded)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color=CHARCOAL,
    )

    # Left: Titles by release year
    axes[0].plot(rel.index, rel["Movie"], marker="o", linewidth=2.3, color=NETFLIX_RED, label="Movie")
    axes[0].plot(rel.index, rel["TV Show"], marker="s", linewidth=2.3, color=CHARCOAL, label="TV Show")
    axes[0].fill_between(rel.index, rel["Movie"], alpha=0.08, color=NETFLIX_RED)
    axes[0].fill_between(rel.index, rel["TV Show"], alpha=0.08, color=CHARCOAL)
    axes[0].set_title("Titles by Original Release Year (2000–2020)", pad=10)
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Number of Titles")
    axes[0].set_xticks(range(2000, 2021, 4))
    axes[0].legend(frameon=False)
    axes[0].set_ylim(0, rel["Movie"].max() * 1.18)
    peak_rel_yr = int(rel.sum(axis=1).idxmax())
    peak_rel_val = int(rel.sum(axis=1).max())
    axes[0].annotate(
        f"Peak total: {peak_rel_yr}\n({peak_rel_val:,} titles)",
        xy=(peak_rel_yr, rel.loc[peak_rel_yr, "Movie"]),
        xytext=(peak_rel_yr - 8.2, rel.loc[peak_rel_yr, "Movie"] - 95),
        fontsize=8.8,
        fontweight="bold",
        color=CHARCOAL,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFFFFF", "edgecolor": "#D0D5DD", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.1},
    )
    sns.despine(ax=axes[0])

    # Right: Stacked bars of titles added to Netflix + TV Show % line (2015+ for stable %)
    years = added.index.astype(int)
    axes[1].bar(years, added["Movie"], color=NETFLIX_RED, label="Movie Added", width=0.68)
    axes[1].bar(years, added["TV Show"], bottom=added["Movie"], color=CHARCOAL, label="TV Show Added", width=0.68)
    axes[1].set_title("Titles Added to Netflix per Year & TV Share (2012–2020)", pad=10)
    axes[1].set_xlabel("Year Added to Netflix")
    axes[1].set_ylabel("Titles Added")
    axes[1].set_xticks(years)
    axes[1].grid(axis="x", visible=False)

    tv_share_stable = tv_share_added.loc[tv_share_added.index >= 2015]
    ax2 = axes[1].twinx()
    ax2.plot(
        tv_share_stable.index.astype(int),
        tv_share_stable.values,
        color=TEAL,
        marker="D",
        linewidth=2.2,
        markersize=5.8,
        label="TV Show Share % (2015+)",
    )
    ax2.set_ylabel("TV Show Share (%)", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.set_ylim(0, 65)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.grid(False)
    sns.despine(ax=ax2, left=True, right=False)

    # Combine legends cleanly
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
    sns.despine(ax=axes[1], right=True)

    plt.tight_layout()
    save_fig(fig, "04_year_wise_trends.png")

    peak_add_yr = int(added.sum(axis=1).idxmax())
    peak_add_val = int(added.sum(axis=1).max())
    return {
        "peak_release_year": peak_rel_yr,
        "peak_release_count": peak_rel_val,
        "peak_added_year": peak_add_yr,
        "peak_added_count": peak_add_val,
        "added_2019": int(added.loc[2019].sum()),
        "added_2020": int(added.loc[2020].sum()),
        "added_2021_partial": int(added_all.loc[2021].sum()) if 2021 in added_all.index else 0,
        "tv_share_2016_added_pct": float(tv_share_added.loc[2016]),
        "tv_share_2020_added_pct": float(tv_share_added.loc[2020]),
        "titles_missing_date_added": int(df["year_added"].isna().sum()),
    }


def plot_duration(df: pd.DataFrame) -> dict:
    movies = df[df["type"] == "Movie"].dropna(subset=["duration_value"]).copy()
    shows = df[df["type"] == "TV Show"].dropna(subset=["duration_value"]).copy()

    m_mean = float(movies["duration_value"].mean())
    m_median = float(movies["duration_value"].median())
    m_q25 = float(movies["duration_value"].quantile(0.25))
    m_q75 = float(movies["duration_value"].quantile(0.75))

    longest_movie = movies.loc[movies["duration_value"].idxmax()]
    shortest_movie = movies.loc[movies["duration_value"].idxmin()]

    # Seasons grouped 1..6, 7+
    season_bucket = shows["duration_value"].clip(upper=7).astype(int)
    season_counts = season_bucket.value_counts().sort_index()
    season_labels = [f"{i} Season" if i == 1 else (f"{i} Seasons" if i < 7 else "7+ Seasons") for i in season_counts.index]
    single_season_pct = float((shows["duration_value"] == 1).mean() * 100)
    longest_show = shows.loc[shows["duration_value"].idxmax()]

    # Movie duration by top 8 Movie genres (boxplot)
    m_genres = explode_column(movies, "listed_in", drop_unknown=True)
    top8_mg = m_genres["listed_in"].value_counts().head(8).index.tolist()
    order_mg = (
        m_genres[m_genres["listed_in"].isin(top8_mg)]
        .groupby("listed_in")["duration_value"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = plt.figure(figsize=(14.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.28)
    fig.suptitle("5. Duration Analysis: Movie Runtimes & TV Show Seasons", fontsize=15, fontweight="bold", y=0.98, color=CHARCOAL)

    # Top-left: Movie runtime distribution
    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(movies["duration_value"], bins=40, kde=True, color=NETFLIX_RED, alpha=0.55, edgecolor="white", ax=ax1)
    ax1.axvline(m_median, color=CHARCOAL, linestyle="--", linewidth=1.8, label=f"Median: {m_median:.0f} min")
    ax1.axvline(m_mean, color=TEAL, linestyle=":", linewidth=1.9, label=f"Mean: {m_mean:.1f} min")
    ax1.axvspan(m_q25, m_q75, color=CHARCOAL, alpha=0.07, label=f"IQR: {m_q25:.0f}–{m_q75:.0f} min")
    ax1.set_title("Movie Runtime Distribution (Minutes)", pad=10)
    ax1.set_xlabel("Duration (Minutes)")
    ax1.set_ylabel("Number of Movies")
    ax1.legend(frameon=False, fontsize=8.8)
    sns.despine(ax=ax1)

    # Top-right: TV Show seasons bar chart
    ax2 = fig.add_subplot(gs[0, 1])
    x2 = np.arange(len(season_counts))
    bars = ax2.bar(x2, season_counts.values, color=[CHARCOAL if i == 0 else "#7B8494" for i in range(len(season_counts))], width=0.66)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(season_labels, rotation=18, ha="right", fontsize=9)
    ax2.set_ylim(0, season_counts.max() * 1.18)
    ax2.set_title("TV Show Length Distribution (Seasons)", pad=10)
    ax2.set_ylabel("Number of TV Shows")
    ax2.grid(axis="x", visible=False)
    for bar, val in zip(bars, season_counts.values):
        pct = val / len(shows) * 100
        ax2.text(bar.get_x() + bar.get_width() / 2, val + season_counts.max() * 0.02, f"{val:,}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.3, color=CHARCOAL)
    sns.despine(ax=ax2)

    # Bottom spanning both columns: Movie runtime by top 8 genres
    ax3 = fig.add_subplot(gs[1, :])
    sns.boxplot(
        data=m_genres[m_genres["listed_in"].isin(order_mg)],
        x="duration_value",
        y="listed_in",
        order=order_mg,
        color=NETFLIX_RED,
        boxprops={"alpha": 0.45},
        medianprops={"color": CHARCOAL, "linewidth": 2.0},
        fliersize=2.2,
        ax=ax3,
    )
    ax3.set_xlim(0, 230)
    ax3.set_title("Movie Runtime Spread Across Top 8 Movie Genres (Sorted by Median)", pad=10)
    ax3.set_xlabel("Duration (Minutes)")
    ax3.set_ylabel("")
    ax3.grid(axis="y", visible=False)
    sns.despine(ax=ax3, left=True)

    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.16, right=0.97)
    save_fig(fig, "05_duration_analysis.png")

    return {
        "movie_mean_min": round(m_mean, 1),
        "movie_median_min": round(m_median, 1),
        "movie_iqr_min": [round(m_q25, 1), round(m_q75, 1)],
        "movie_min": {"title": str(shortest_movie["title"]), "duration_min": int(shortest_movie["duration_value"])},
        "movie_max": {"title": str(longest_movie["title"]), "duration_min": int(longest_movie["duration_value"])},
        "tv_single_season_count": int((shows["duration_value"] == 1).sum()),
        "tv_single_season_pct": round(single_season_pct, 1),
        "tv_max_seasons": {"title": str(longest_show["title"]), "seasons": int(longest_show["duration_value"])},
    }


def plot_ratings_and_lag(df: pd.DataFrame) -> dict:
    top_ratings = df["rating_clean"].value_counts().head(10).index.tolist()
    rt = (
        df[df["rating_clean"].isin(top_ratings)]
        .groupby(["rating_clean", "type"])
        .size()
        .unstack(fill_value=0)
        .reindex(top_ratings)[["Movie", "TV Show"]]
    )

    lag_df = df.dropna(subset=["added_lag_years"]).copy()
    lag_df = lag_df[(lag_df["added_lag_years"] >= 0) & (lag_df["added_lag_years"] <= 20)]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    fig.suptitle("6. Bonus Deep Dive: Content Ratings & Time-to-Netflix Lag", fontsize=14.2, fontweight="bold", y=1.02, color=CHARCOAL)

    y = np.arange(len(rt))
    axes[0].barh(y, rt["Movie"], color=NETFLIX_RED, height=0.66, label="Movie")
    axes[0].barh(y, rt["TV Show"], left=rt["Movie"], color=CHARCOAL, height=0.66, label="TV Show")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(rt.index, fontsize=9.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Titles")
    axes[0].set_title("Top 10 Maturity Ratings by Content Type", pad=10)
    axes[0].grid(axis="y", visible=False)
    axes[0].legend(frameon=False, loc="lower right")
    sns.despine(ax=axes[0], left=True)

    # Lag distribution
    sns.histplot(
        data=lag_df,
        x="added_lag_years",
        hue="type",
        hue_order=["Movie", "TV Show"],
        palette=TYPE_COLORS,
        bins=np.arange(-0.5, 21.5, 1),
        multiple="dodge",
        shrink=0.82,
        ax=axes[1],
    )
    axes[1].set_title("Years Between Release & Netflix Addition (0–20 yrs)", pad=10)
    axes[1].set_xlabel("Lag (Year Added − Release Year)")
    axes[1].set_ylabel("Number of Titles")
    axes[1].set_xticks(range(0, 21, 2))
    axes[1].set_xlim(-0.7, 20.7)
    axes[1].grid(axis="x", visible=False)
    leg = axes[1].get_legend()
    if leg is not None:
        leg.set_title("Content Type")
        leg.set_frame_on(False)
    sns.despine(ax=axes[1])

    plt.tight_layout()
    save_fig(fig, "06_ratings_and_lag_bonus.png")

    all_nonneg_lag = df["added_lag_years"].dropna()
    all_nonneg_lag = all_nonneg_lag[all_nonneg_lag >= 0]
    same_year_pct = float((all_nonneg_lag == 0).mean() * 100)
    return {
        "top_rating": str(top_ratings[0]),
        "top_rating_count": int(rt.iloc[0].sum()),
        "top_3_ratings": [{"rating": r, "count": int(rt.loc[r].sum())} for r in top_ratings[:3]],
        "median_lag_years": round(float(all_nonneg_lag.median()), 1),
        "same_year_added_pct": round(same_year_pct, 1),
    }


def main() -> None:
    configure_style()
    df, cleaning_info = load_and_clean(DATA_PATH)

    metrics = {
        "dataset": cleaning_info,
        "movies_vs_tv": plot_movies_vs_tv(df),
        "countries": plot_countries(df),
        "genres": plot_genres(df),
        "year_trends": plot_year_trends(df),
        "duration": plot_duration(df),
        "ratings_and_lag": plot_ratings_and_lag(df),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("EDA pipeline complete.")
    print(f"Figures saved to: {FIG_DIR}")
    print(f"Summary metrics saved to: {METRICS_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
