# AI-Based Startup–Investor Matching System

A small, explainable Python pipeline that recommends the **top 3 investors for every startup**.
It generates **synthetic** startup/investor data (with deliberate mess), cleans it with Pandas,
measures semantic similarity with **Sentence Transformers**, combines it with rule-based
compatibility scores, and explains every recommendation.

> **All data in this project is synthetic (fictional).** No real startup or investor is represented.
> Every generated row carries `data_source = SYNTHETIC`.

## Features
- Reproducible synthetic data: ~40 startups and 24 investors, plus messy rows (duplicates, `TBD`, `n/a`, mixed currencies, inconsistent spelling).
- Pandas cleaning: standardised sector / stage / location / amounts, duplicate removal, unique `startup_id` / `investor_id`, **no invented values**.
- `cleaning_report.csv` with missing values **before vs after** cleaning and what was changed.
- Semantic matching with `all-MiniLM-L6-v2` and scikit-learn cosine similarity (description ↔ thesis only).
- Separate structured scores: sector, stage, check size, geography. Configurable weights that must sum to 1.
- Unknown information earns **no credit** and is flagged (`info_coverage`, `Needs verification`).
- Per-match explanation, three charts, command-line interface (`argparse`), error handling.

## Technologies
Python 3.9+, pandas, NumPy, scikit-learn, sentence-transformers (`all-MiniLM-L6-v2`), matplotlib. No paid APIs.

## Project structure
```
startup_investor_matcher/
├── startup_investor_matcher.py   # the whole pipeline (functions grouped in 7 numbered sections)
├── requirements.txt
├── README.md
└── data/                          # created on first run (any folder via --data_dir)
    ├── startups.csv               # raw, messy, synthetic
    ├── investors.csv              # raw, messy, synthetic
    ├── cleaned_startups.csv
    ├── cleaned_investors.csv
    ├── cleaning_report.csv
    ├── top3_matches.csv
    └── plots/
        ├── top_matching_scores.png
        ├── sector_matching_analysis.png
        └── score_distribution.png
```

## Installation (Windows PowerShell)
```powershell
cd path\to\startup_investor_matcher
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
The first run downloads the model (~90 MB) from Hugging Face into your user cache folder (it is **not** stored in the project), so internet is needed once.

## How to run
```powershell
python startup_investor_matcher.py --data_dir data
```
Optional flags:

| Flag | Meaning |
|---|---|
| `--seed 42` | Random seed for data generation (same seed → identical files) |
| `--regenerate` | Overwrite `startups.csv` / `investors.csv` with fresh synthetic data |
| `--weights semantic=0.5,sector=0.2,stage=0.1,check_size=0.1,geography=0.1` | Custom weights (must sum to 1) |
| `--top_k 3` | Matches per startup (file becomes `top<k>_matches.csv`) |
| `--require_model` | Stop with an error if Sentence Transformers cannot load (no fallback) |
| `--no_plots` | Skip charts |

If `startups.csv` / `investors.csv` already exist in `--data_dir`, they are used as-is (so you can plug in your own CSVs with the same column names).
If the Sentence Transformers model cannot be loaded, the script prints a warning and uses a TF-IDF fallback so the pipeline still completes; the column `embedding_backend` in `top3_matches.csv` always says which method was used. For final results, use `--require_model`.

## Matching score formula
```
final_score = 0.40 × semantic
            + 0.20 × sector
            + 0.15 × stage
            + 0.15 × check_size
            + 0.10 × geography          (weights sum to 1.00; edit DEFAULT_WEIGHTS or use --weights)
```
All components are in the range 0–1, so `final_score` is also 0–1.

| Component | How it is calculated |
|---|---|
| **semantic** | Cosine similarity (scikit-learn) between the MiniLM embedding of the startup *description* and the investor *thesis*, clipped to 0–1. Sector/stage text is deliberately **not** embedded, so this stays independent of the structured scores. |
| **sector** | 1.0 if the startup sector is in the investor's focus list; 0.6 if the investor is a generalist; else 0. |
| **stage** | 1.0 exact stage match; 0.4 if one stage away (Pre-Seed → Seed → Series A → Series B); else 0. |
| **check_size** | 1.0 if the ask is between the investor's minimum cheque and 3× the maximum cheque (a round can have co-investors); otherwise it falls with distance (−2 per 10× away, minimum 0). |
| **geography** | 1.0 if the startup region is covered by the investor (or the investor is "Global"); else 0. |

**Unknown data:** if a component cannot be computed (e.g. ask = `TBD`, investor cheque undisclosed, missing description), it is `NaN`, contributes **0** to the final score, and lowers `info_coverage`. If coverage is below 0.70, `match_quality` becomes `Needs verification`. `Strong / Moderate / Weak` (≥0.70 / ≥0.50 / below) are simple labels, **not** a measured accuracy.

## Sample output
> This sample was produced in a build environment **without internet access to download the model**, so it used the TF-IDF fallback (see `embedding_backend`). With the real MiniLM model your `semantic_score` values will differ. Re-run locally with `--require_model` and replace this table with your own output.

`top3_matches.csv` for one startup (`Vedaly`, SaaS, Seed, Delhi, ask ≈ $2.0M):

| rank | investor_name | semantic | sector | stage | check_size | geography | final | match_quality |
|---|---|---|---|---|---|---|---|---|
| 1 | Vidya Ventures | 0.00 | 1.0 | 1.0 | 1.0 | 1.0 | 0.60 | Moderate |
| 2 | Liberty SaaS Fund | 0.05 | 1.0 | 1.0 | 1.0 | 0.0 | 0.52 | Moderate |
| 3 | Atlas Generalist Fund | 0.00 | 0.6 | 1.0 | 1.0 | 1.0 | 0.52 | Moderate |

Explanation column (rank 1): *"description-thesis semantic similarity 0.00 (low); sector SaaS is in the investor's focus (Edtech; SaaS); stage Seed matches the investor's stages (Seed; Series A); ask $2.0M fits cheque range $1.0M-$4.0M; India is covered by the investor (India)."*

Cleaning example from `cleaning_report.csv`: startups 43 → 40 rows (3 duplicates removed), investors 25 → 24.

## About the synthetic dataset
- **Startups (40 after cleaning):** 8 sectors × 5 distinct descriptions, 4 stages, 11 cities in 5 regions, asks from $150K to $25M written in many formats (`$250k`, `1.2M`, `Rs 2.00 cr`, `124 lakh INR`, `$1,200,000`).
- **Investors (24 after cleaning):** 24 hand-written, distinct profiles (angels, seed funds, growth funds, generalists, regional specialists) with different sectors, stages, cheque sizes (`$25K` to `$30M`), geographies and theses.
- **Deliberate mess:** duplicate rows (different case/spaces), `TBD`/`n/a`/`undisclosed` placeholders, blanks, inconsistent spellings (`Bangalore`/`BLR`, `pre seed`/`PRE-SEED`), mixed separators (`;`, `,`, `/`) and mixed amount formats.
- Generated with fixed seeds, so the same `--seed` always produces the same files.

## Limitations
- The data is synthetic and small; results show how the method works, **not** real-world investing performance. No accuracy claims are made.
- Weights and rules are hand-chosen defaults, not learned from outcomes.
- MiniLM cosine scores for short texts are usually modest (often 0.1–0.6), so the semantic part rarely reaches 1.0.
- Region, stage and sector are matched by fixed lists; unlisted values become `Other`/`Unknown`.
- INR amounts use a fixed rate (1 USD = 83 INR); the ask-vs-cheque rule is a simplification (3× co-investment).
- Missing information is not guessed, so startups with incomplete profiles score lower by design.
