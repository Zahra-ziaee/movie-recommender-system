# Movie Recommender System

[**Live Demo**](https://zahra-movie-recommender.onrender.com/) |
[**Quick Start**](#quick-start-movielens-100k-demo-windows) |
[**Research Results**](#experimental-results) |
[**Ablation Study**](README_ABLATION.md)

**Try the live demo:** Select a training user and generate
personalized movie recommendations with predicted ratings,
movie titles, genres, and IMDb links.

The demo runs on Render's free tier, so the first visit
after inactivity may take longer to load.

**Thesis-inspired recommender systems portfolio project** | Python · Collaborative Filtering · Matrix Factorization · Offline Evaluation · Streamlit

This repository explores a **Confidence-Aware Similarity Measure (CASM)** for user-based collaborative filtering, SGD-based matrix factorization (MF), hybrid rating prediction, and online incremental updates. The work is based on an MSc thesis about incremental collaborative filtering.

The emphasis is on **reproducible comparisons and honest evaluation**, rather than claiming that any one method wins on every metric. The measured experiments in this README use **MovieLens-100K**.

## At a glance

- **Recommendation components:** baseline biases, user-based CASM-CF, MF, fixed hybrid, and a validation-tuned cold-aware hybrid.
- **CASM experiments:** controlled comparisons with Pearson, eight similarity-factor ablations, and paired bootstrap analyses.
- **Offline protocols:** random or global-temporal interaction splits; full training-catalog or sampled-candidate ranking (results from these protocols are **not interchangeable**).
- **Incremental behavior:** rating/statistics updates, affected similarity-cache invalidation, and online SGD for latent factors; **not** a complete implementation of the thesis ISSSU algorithm.
- **Testing:** **58 passing automated tests** in the latest local run; one non-blocking deprecation warning from the `anyio` pytest plugin.
- **Demo:** Streamlit interface for user-ID-based movie recommendations.

## Research questions

1. Does confidence-aware similarity help rating prediction compared with ordinary Pearson CF?
2. Does lower rating error translate into better **Top-N ranking**?
3. Which CASM confidence factors account for observed changes?
4. How do CF, MF, and their hybrids behave on **warm versus cold-start** interactions under a chronological split?

## Methods

### Confidence-Aware Similarity Measure (CASM)

The similarity implemented in [`src/similarity.py`](src/similarity.py) is:

$$
\operatorname{CASM}(u,v)=\operatorname{Pearson}(u,v)
\cdot\frac{|I_u\cap I_v|}{|I_u\cap I_v|+\lambda}
\cdot\left(\frac{|I_u\cap I_v|}{|I_u\cup I_v|}\right)^\alpha
\cdot\left(E_u E_v\right)^\beta,
\qquad E_u=\min\left(1,\frac{|I_u|}{100}\right).
$$

The current defaults are **$\lambda=8$**, **$\alpha=0.65$**, **$\beta=0.35$**, and at least **three co-rated items**. Pearson is computed over the co-rated items. The `Expertise` term is more accurately described as a **user rating-activity proxy**, not an externally validated measure of domain expertise.

The original neighborhood CF component uses positively similar users with **global top-25 neighbor selection**, then weights available neighbor ratings for the requested item. Separate experimental views test **mean-centered** predictions while holding this rule fixed. A baseline fallback applies when useful neighborhood evidence is unavailable.

### Matrix factorization and hybrid predictions

MF learns latent user/item factors through stochastic gradient descent. Hybrid scoring mixes baseline, CF, and MF predictions; the fixed-weight hybrid and **validation-tuned cold-aware hybrid** are distinct experimental variants. The latter falls back to baseline for unseen user/item IDs.

### Incremental updates: scope and limitations

New interactions update stored ratings, baseline statistics/biases, and affected similarity-cache entries, with an online SGD update for MF factors. New user/item IDs can receive factors when feedback arrives. **This is not the full Incremental Sub-Similarity Space Update (ISSSU) method described in the thesis.** In the current implementation, refreshing baseline biases takes $O(|U|+|I|)$; overwriting a rating also does not reverse the previous MF optimizer trajectory. No equivalence-to-retraining or latency-speedup claim has been established.

## Dataset and evaluation design

[MovieLens-100K](https://grouplens.org/datasets/movielens/100k/) contains **100,000 ratings, 943 users, and 1,682 movies** (approximately **93.70% sparse**). The configured 1M/10M modes are not claimed to have been fully benchmarked here.

Prepared data are expected locally, for example at `data/processed/ratings_100k.csv`; rating files are **not committed**. Check [`src/config.py`](src/config.py) and the dataset preparation utility for configured paths.

| Protocol | Meaning | Caution |
|---|---|---|
| `random` split | Seeded random interaction split | Does not model the chronology of future interactions |
| `global_temporal` split | Earlier interactions used for training; later interactions held out | Produces substantial cold-start exposure |
| `full_catalog` ranking | All unseen items in the **training catalog** for each eligible evaluated user | Not all movies globally; potentially expensive |
| `sampled_candidates` ranking | Seeded subset of candidate items with held-out positives included | Metrics are **not comparable** with full-catalog ranking |

A relevant held-out item means an explicit rating **≥ 4.0**. Unrated items are not confirmed negatives. Ranking only includes **train-known users** with at least one relevant held-out item also known to the training catalog. Excluding cold users/items from ranking is an evaluation-scope limitation, not evidence of solved cold start.

Two separate experiment designs are preserved below. **Do not compare their raw scores as if they used identical train/test populations.**

## Experimental results

All figures are **observed local results**, not claims of universal superiority. See [`README_ABLATION.md`](README_ABLATION.md) for commands, full metric tables, paired analyses, and interpretation limitations.

### 1. Four-component comparison on a global-temporal 80/20 split (Test)

One fitted model; four inference-time scoring views; **3,000 sampled Test interactions** for rating error and **30 eligible full-catalog-ranking users**.

| Scoring view | RMSE ↓ | MAE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|---:|
| Baseline | 1.024774 | **0.822423** | 0.003160 | 0.008333 |
| CASM-CF | 1.033557 | 0.825519 | 0.024591 | 0.048148 |
| MF | 1.096471 | 0.922051 | **0.076772** | **0.105450** |
| Fixed hybrid | **1.021867** | 0.830637 | 0.034870 | 0.055132 |

Source outputs: `results/ablation_30users/ablation_100k_global_temporal_full_catalog.{csv,json}`.

### 2. Cold-aware hybrid: chronological 60/20/20 Train / Validation / Test

Weights selected on **514 warm Validation interactions** (from 3,000 sampled validation rows): baseline **0.0**, CASM-CF **0.2**, MF **0.8**. Test metrics shown here are from the **20-ranking-user archived run**, with rating metrics over 3,000 sampled Test rows.

| Scoring view | Test RMSE ↓ | Test MAE ↓ | Warm RMSE ↓ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|
| Baseline | 1.024730 | 0.821531 | 1.060541 | 0.011695 |
| MF | 1.100060 | 0.924811 | 1.012811 | **0.088805** |
| Fixed hybrid | 1.023596 | 0.829766 | 1.026404 | 0.041617 |
| Tuned cold-aware hybrid | **1.019923** | **0.817790** | **1.008336** | 0.055971 |

Source outputs: `results/validation/validation_tuned_100k_global_temporal.{csv,json}`.

**Additional archived Test run: all 72 eligible ranking users.** This uses the same chronological 60/20/20 split and **3,000 sampled Test rating interactions**, but scores **72 eligible users** for full-training-catalog ranking and includes the original `casm_cf` scoring view. Do not mix its ranking values with the 20-user table above.

| Scoring view | Test RMSE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|
| Baseline | 1.024730 | 0.004565 | 0.010417 |
| CASM-CF (original scoring view) | 1.032023 | 0.026041 | 0.036513 |
| MF | 1.100060 | **0.096454** | **0.158554** |
| Fixed hybrid | 1.023596 | 0.073037 | 0.140564 |
| Validation-tuned cold-aware hybrid | **1.019923** | 0.084173 | 0.136205 |

Source: `results/validation_72users_with_casm/validation_tuned_100k_global_temporal.{csv,json}`. The original CASM-CF view here is **not** the controlled mean-centered CASM experimental view described in section 3; those Validation-only results are distinct. These Test results are descriptive, not an independent confirmation of later Validation-guided model choices.

### 3. Pearson versus CASM (Validation-only, matched CF protocol)

Both methods use **global top-25 neighbors**, at least **three co-rated items**, **mean-centered CF prediction**, and identical full-catalog candidate sets. Warm rating errors in this first table use **514 sampled warm Validation interactions**; ranking metrics use **113 eligible Validation users**.

| Variant | Warm RMSE ↓ | Warm MAE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|---:|
| Pearson CF | 1.163012 | 0.903232 | **0.044554** | **0.073469** |
| CASM-CF, mean-centered | **1.096088** | **0.858664** | 0.029430 | 0.070119 |

A paired, user-level bootstrap for **NDCG@10 (CASM − Pearson)** yielded a mean difference of **−0.015124**, 95% percentile interval **[−0.032621, 0.001139]**. It **includes zero**. Of 113 eligible users, CASM was better for 12, Pearson for 21, and the methods tied for 80 (including 77 zero-NDCG ties).

### 4. CASM-factor ablation (Validation-only)

Eight controlled views were evaluated with the same mean-centered predictor. The lowest *sampled* warm RMSE was **No Expertise** (1.084717), while Pearson had the highest mean **NDCG@10** (0.044554). The complete table is in [`README_ABLATION.md`](README_ABLATION.md) and `results/casm_comparison/casm_component_ablation_validation.csv`.

A follow-up analysis scored **all 3,375 warm Validation interactions across 118 users**, with user-cluster bootstrap resampling (2,000 replicates):

| Variant | Warm RMSE ↓ | Warm MAE ↓ |
|---|---:|---:|
| Pearson | 1.172983 | 0.921831 |
| Full CASM | 1.119808 | 0.875707 |
| No Expertise | **1.117709** | **0.872694** |

For **RMSE (Full CASM − Pearson)**, the difference was **−0.053175**, with 95% cluster-bootstrap interval **[−0.088565, −0.021829]**. For **No Expertise − Full CASM**, the RMSE difference was **−0.002099**, interval **[−0.014638, 0.008158]**: this interval includes zero.

**Interpretation:** In this validation sample, confidence weighting improves *warm rating prediction* relative to Pearson, but does **not** establish superior Top-10 ranking. Removing Expertise has a small observed rating-error advantage, not a demonstrated robust one. These tests are **exploratory**: Validation has been reused in model development, many variants were inspected, and the reported intervals are not multiplicity- or model-selection-adjusted. The Test results in sections 1–2 do **not** constitute an independent confirmation of these later selected CASM variants.

## Quick start: MovieLens-100K demo (Windows)

These instructions were verified using a fresh Git clone,
a Python 3.12 virtual environment, and MovieLens-100K.

### 1. Clone and install

```cmd
git clone https://github.com/Zahra-ziaee/movie-recommender-system.git
cd movie-recommender-system
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download MovieLens-100K

Download `ml-100k.zip` from the official GroupLens website:

https://grouplens.org/datasets/movielens/100k/

Save the ZIP file in the repository root, then run:

```cmd
mkdir data\raw
powershell -NoProfile -Command "Expand-Archive -LiteralPath 'ml-100k.zip' -DestinationPath 'data\raw' -Force"
```

Confirm that these files exist:

- `data/raw/ml-100k/u.data` — rating interactions
- `data/raw/ml-100k/u.item` — movie titles, genres, and IMDb links

If command-line downloading fails due to an SSL certificate
error, use your browser to download the dataset. Do not
disable certificate verification.

### 3. Prepare the ratings

```cmd
.venv\Scripts\python.exe -c "from src.prepare_datasets import prepare_movielens_100k; prepare_movielens_100k()"
```

Expected output file:

`data/processed/ratings_100k.csv`

The 100K preparation function does not require MovieLens-1M
or MovieLens-10M. Avoid executing `src/prepare_datasets.py`
directly if only the 100K dataset has been downloaded,
because its main block processes all three datasets.

### 4. Run automated tests

```cmd
.venv\Scripts\python.exe -m pip install pytest
.venv\Scripts\python.exe -m pytest -q
```

Fresh-clone verification: 56 tests passed. One non-blocking
AnyIO/Pytest deprecation warning was observed.

### 5. Launch Streamlit

```cmd
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Select a training user and generate movie recommendations.

The first launch trains the demo model locally. Providing
`u.item` enables real movie titles, genres, and IMDb links.

The interactive demo is a research prototype. Its predictions
should not be confused with the separate offline evaluation
metrics documented below.

## Reproduce

Run from the **repository root**. Windows CMD examples use the project virtual environment explicitly:

```cmd
git clone https://github.com/Zahra-ziaee/movie-recommender-system.git
cd movie-recommender-system
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Prepare the MovieLens ratings CSV at the path configured in `src/config.py`. Then:

```cmd
REM Full project pipeline (uses configured defaults)
.venv\Scripts\python.exe main.py --dataset 100K --split-strategy global_temporal

REM 80/20 Test comparison (30 ranking users)
.venv\Scripts\python.exe run_ablation.py --dataset 100K --split-strategy global_temporal --ranking-users 30 --rating-sample-size 3000 --output-dir results\ablation_30users

REM 60/20/20 hybrid tuning and evaluation (20 ranking users)
.venv\Scripts\python.exe run_validation.py --dataset 100K --split-strategy global_temporal --ranking-users 20 --rating-sample-size 3000

REM Validation-only CASM research runs
.venv\Scripts\python.exe -m experiments.compare_pearson_casm
.venv\Scripts\python.exe -m experiments.ablate_casm_components
.venv\Scripts\python.exe -m experiments.paired_rating_bootstrap

REM Automated tests
.venv\Scripts\python.exe -m pytest -q
```

The last local check reported **56 passed, 1 warning**. The warning is a `PytestRemovedIn10Warning` from a dependency (`anyio`), not a failed test. Running the experiments retrains the MF model; the CI-style syntax/import/pytest checks do not require rerunning MovieLens training.

To launch the demo after installing dependencies:

```cmd
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## Repository guide

```text
movie-recommender-system/
├── app/                         # Streamlit demo
├── data/raw/, data/processed/    # Local dataset files (not committed)
├── experiments/                 # Pearson/CASM comparisons and exploratory analyses
├── results/
│   ├── figures/                 # Rating and ranking visualizations
│   ├── ablation_30users/        # Archived 80/20 Test comparison
│   ├── validation/              # Archived 60/20/20 Test comparison
│   └── casm_comparison/         # Validation-only analyses and metadata
├── screenshots/                 # Streamlit screenshots
├── src/                         # CF, CASM, MF, evaluation, and incremental logic
├── tests/                       # Automated checks
├── main.py
├── run_ablation.py
├── run_validation.py
├── README_ABLATION.md
└── README.md
```

![Streamlit recommendation demo](screenshots/recommender_app_overview.png)

![Rating evaluation](results/figures/rating_metrics.png)

![Ranking evaluation at K=10](results/figures/ranking_metrics_at_10.png)

*Plots in `results/figures/` may reflect a different archived evaluation configuration from the validation-only tables above; use their accompanying metrics/protocol rather than treating every figure as interchangeable.*

## Limitations and next steps

- Cold-start prediction remains difficult; the **global temporal** split exposes many new users, and ranking metrics exclude cold-user/cold-positive cases.
- No demonstrated full 10M benchmark, online A/B test, multi-seed generalization study, production performance guarantee, or measured incremental-update speedup.
- Bootstrap intervals summarize **these evaluated users/interactions** and do not correct for the adaptive search over variants.
- Planned engineering work: benchmark online versus batch updating; improve cold-start strategies; add CI, API, Docker, and movie-title enrichment.

## Author

**Zahra Ziaee**
MSc Computer Science — Data Mining
Thesis focus: incremental collaborative filtering, confidence-aware similarity, and hybrid recommender systems.
