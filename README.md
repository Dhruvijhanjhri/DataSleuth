# DataSleuth – Intelligent Dataset Auditor & ML Readiness Assistant

DataSleuth is a Streamlit dashboard that audits a CSV file, scores its quality,
repairs common problems on a *copy* of the data, and gives a heuristic check of
how ready the data is for machine learning.

**Stack:** Python, Streamlit, Pandas, NumPy, Plotly. No external APIs, no
database, no login.

## Project structure

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI (sidebar navigation, metric cards, charts, tables) |
| `analyzer.py` | Read-only analysis: loading/validation, detective checks, health score, ML readiness |
| `cleaner.py` | Auto-Repair on a copy of the data, before/after metrics, CSV export |
| `requirements.txt` | Python dependencies |
| `sample_data.csv` | Demo dataset containing deliberate quality problems |

## Run it

```bash
cd "D:\projects\Terrific minds\DataSleuth"
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload `sample_data.csv` (or your own CSV)
from the sidebar.

## Modules

1. **Dataset Explorer** - upload, preview, dimensions, column types, descriptive statistics.
2. **Health Score** - a score out of 100, starting at 100 and losing points:
   - Missing values: 2 points per 1% of empty cells (max 40)
   - Duplicate rows: 2 points per 1% of duplicate rows (max 20)
   - Quality issues: 5 per constant column, 3 per column with inconsistent
     categories, 2 per column with IQR outliers (max 40)
   - Ratings: 90+ Excellent, 75+ Good, 50+ Fair, below 50 Poor
3. **Data Detective** - missing values, duplicate rows, IQR outliers
   (1.5 x IQR fences), constant columns, inconsistent categorical formatting
   (values differing only by case, spaces, `_` or `-`).
4. **Auto-Repair** - remove duplicates, fill numeric gaps with the median,
   fill categorical gaps with the mode, optionally drop selected columns,
   show before/after metrics and download `cleaned_data.csv`.
5. **ML Readiness** - choose a target; checks missing target values, class
   imbalance, constant features, high-cardinality categorical features and
   leakage warnings.

## Design decisions and limits

- The uploaded dataset is kept unchanged in session state; repairs run on a copy.
- Outliers and possible leakage columns are **reported but never removed automatically**.
- Optionally protect your ML target column in Auto-Repair: its missing labels are
  never imputed (guessed labels would look like real ground truth). The ML
  Readiness page also warns whenever the target contains missing values.
- The app follows Streamlit's light/dark theme (switch it from the menu at the
  top right, Settings > Theme); charts and cards adapt automatically.
- The "after repair" health score uses the same formula as the Health Score
  page. A constant column that is not dropped still costs 5 points, so the score
  after the default repair on `sample_data.csv` is 88.0; dropping `country` as
  well gives 93.0.
- Auto-Repair does not standardise inconsistent category labels; it only reports them.
- **ML readiness is a heuristic assessment.** It uses simple thresholds (for
  example, a class under 10% of rows is flagged as imbalanced; a feature with
  |correlation| >= 0.95 with the target is flagged as possible leakage). It can
  produce false positives and false negatives and is not a guarantee of model
  performance.
- Only `.csv` files are accepted (maximum 200 MB; UTF-8 or Latin-1 encoding;
  the delimiter is auto-detected). Empty files, header-only files, unreadable
  files and non-CSV extensions are rejected with a clear message.
- Task type (classification or regression) is guessed: a categorical target,
  or a numeric target with 20 or fewer distinct values, is treated as classification.

## Try the sample data

`sample_data.csv` contains missing values, 3 duplicate rows, outliers in `age`
and `monthly_spend`, a constant column (`country`), inconsistent city spellings,
an imbalanced target (`churned`), a missing target value, and a leakage
candidate (`churn_score`).
