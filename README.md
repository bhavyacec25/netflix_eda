# Netflix Movies & TV Shows — Exploratory Data Analysis

> **Project 3 (Independent Project)** — End-to-end exploratory data analysis of Netflix's catalog (`7,787` titles across `117` countries and `42` genres) covering catalog composition, country production, genre breakdown, year-wise growth trends, duration analysis, and bonus insights on maturity ratings and release-to-addition lag.

![Movies vs TV Shows](outputs/figures/01_movies_vs_tv_shows.png)

---

## Key Takeaways at a Glance

| Metric | Value |
| :--- | :--- |
| **Total Titles Analyzed** | **7,787** (0 duplicate rows) |
| **Movies vs TV Shows** | **5,377 Movies (69.05%)** vs **2,410 TV Shows (30.95%)** — 2.23× ratio |
| **Top Producing Country** | **United States** (3,297 credits), followed by **India** (990) and **United Kingdom** (723) |
| **Most Common Genres** | **International Movies** (2,437), **Dramas** (2,106), **Comedies** (1,471) |
| **Peak Release / Added Years** | **2018** (1,121 releases) / **2019** (2,153 added to Netflix) |
| **Typical Movie Runtime** | **98 min median** (99.3 min mean; IQR **86–114 min**) |
| **Single-Season TV Shows** | **1,608 of 2,410 (66.7%)**; longest show: *Grey's Anatomy* (16 seasons) |
| **Top Maturity Rating** | **TV-MA** (2,863 titles), followed by **TV-14** (1,931) and **TV-PG** (806) |
| **Release-to-Netflix Lag** | **1.0 yr median**; **36.4%** of titles added the same year they released |

---

## Dataset & Cleaning Notes

- **Source:** Netflix Titles dataset via TidyTuesday (`2021-04-20` release) — stored in [`data/netflix_titles.csv`](data/netflix_titles.csv).
- **Coverage:** Original release years `1925–2021`; Netflix addition dates `2008-01-01` through `2021-01-16` (partial January 2021 snapshot of 117 additions).
- **Raw Schema:** `7,787` rows × `12` columns (`0` duplicate rows).
- **Missing Values Handled:** `director` (2,389), `cast` (718), `country` (507), `date_added` (10), `rating` (7). Multi-value columns (`country`, `listed_in`) were split and trimmed before aggregation so co-productions and multi-genre titles are counted accurately.

---

## Analysis Breakdown

### 1. Movies vs TV Shows
Movies account for **69.05%** (`5,377`) of the catalog compared to **30.95%** (`2,410`) for TV Shows — roughly **2.23 movies for every TV series**.

---

### 2. Country-wise Content Production
Across **117 unique countries** (excluding 507 titles with missing country metadata), the **United States** leads by a wide margin (`3,297` credits). Content format mix varies dramatically by market:
- **India** (#2 overall, `990` credits) is **92.4% Movies** (`7.6%` TV Shows).
- **South Korea** (`74.1%` TV Shows) and **Japan** (`64.1%` TV Shows) skew strongly toward series.

![Country-wise Content Distribution](outputs/figures/02_country_distribution.png)

| Rank | Country | Total Credits | Movies | TV Shows | TV Share |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | United States | 3,297 | 2,431 | 866 | 26.3% |
| 2 | India | 990 | 915 | 75 | 7.6% |
| 3 | United Kingdom | 723 | 467 | 256 | 35.4% |
| 4 | Canada | 412 | 286 | 126 | 30.6% |
| 5 | France | 349 | 265 | 84 | 24.1% |
| 6 | Japan | 287 | 103 | 184 | 64.1% |
| 7 | Spain | 215 | 158 | 57 | 26.5% |
| 8 | South Korea | 212 | 55 | 157 | 74.1% |
| 9 | Germany | 199 | 157 | 42 | 21.1% |
| 10 | Mexico | 154 | 101 | 53 | 34.4% |

---

### 3. Genre Distribution
There are **42 unique genre tags** with an average of **2.19 tags per title**.
- **Top Movie Genres:** International Movies (`2,437`), Dramas (`2,106`), Comedies (`1,471`), Documentaries (`786`), Action & Adventure (`721`).
- **Top TV Show Genres:** International TV Shows (`1,199`), TV Dramas (`704`), TV Comedies (`525`), Crime TV Shows (`427`), Kids' TV (`414`).

![Genre Distribution](outputs/figures/03_genre_distribution.png)

---

### 4. Year-wise Trends
- Original content releases surged after 2014 and peaked in **2018** with **1,121 titles**.
- Titles **added to Netflix** climbed rapidly from 2015 to a peak of **2,153 in 2019**, then dipped slightly to **2,009 in 2020** (likely reflecting pandemic-era production delays).
- The partial `2021` snapshot (`117` titles through Jan 16, 2021) is excluded from annual trend charts to avoid artificial drop-offs.
- The TV Show share of annual additions stood at **41.8% in 2016** and **34.7% in 2020**.

![Year-wise Trends](outputs/figures/04_year_wise_trends.png)

---

### 5. Duration Analysis
- **Movies:** Runtimes center tightly around a **98-minute median** (mean `99.3 min`, IQR `86–114 min`). Outliers include short film *Silent* (`3 min`) and interactive feature *Black Mirror: Bandersnatch* (`312 min`).
- **TV Shows:** **66.7%** (`1,608` shows) have just **1 season**, reflecting limited series, miniseries, and recent originals. The longest-running series in the dataset is *Grey's Anatomy* (`16 seasons`).
- **Genre Spread:** Dramas and Action & Adventure movies run noticeably longer than Documentaries and Children & Family Movies.

![Duration Analysis](outputs/figures/05_duration_analysis.png)

---

### 6. Bonus: Maturity Ratings & Time-to-Netflix Lag
Netflix's catalog leans heavily toward mature and teen audiences (**TV-MA**: `2,863`, **TV-14**: `1,931`, **TV-PG**: `806`). **36.4%** of titles are added within the same calendar year as release (median lag: **1.0 year**).

![Ratings and Lag Bonus](outputs/figures/06_ratings_and_lag_bonus.png)

---

## Project Structure

```text
netflix-eda/
├── data/
│   └── netflix_titles.csv          # Raw dataset (7,787 titles)
├── notebooks/
│   └── netflix_eda.ipynb           # Interactive Jupyter notebook
├── outputs/
│   ├── figures/                    # 6 high-DPI PNG visualizations
│   └── summary_metrics.json        # Verified machine-readable summary stats
├── src/
│   ├── netflix_eda.py              # Reproducible Python EDA pipeline
│   └── build_notebook.py           # Generator script for the Jupyter notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/<your-username>/netflix-eda.git
cd netflix-eda
pip install -r requirements.txt
python src/netflix_eda.py
```

Or explore interactively in Jupyter:

```bash
jupyter notebook notebooks/netflix_eda.ipynb
```

---

## Future Extensions
- Sentiment / topic modeling on `description` summaries
- Director and actor collaboration network analysis
- Monthly seasonality & release-window analysis
- Interactive dashboard (Plotly / Streamlit)
