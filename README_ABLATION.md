# Experimental evaluation and ablation notes

This document records the locally observed **MovieLens-100K** comparisons and their evaluation protocols. It complements the [main README](README.md). Metrics here are **not** evidence of universal superiority, and results from different splits, ranking samples, or candidate protocols must not be combined as though they came from one experiment.

## 1. Scoring-component ablation: 80/20 global-temporal Train / Test

```cmd
.venv\Scripts\python.exe run_ablation.py --dataset 100K --split-strategy global_temporal --ranking-users 30 --rating-sample-size 3000 --output-dir results\ablation_30users
```

A **single** `CompleteThesisRecommender` is fitted to the chronological train split. Four **inference-time views** share the same fit, 3,000 sampled Test interactions, and 30 eligible users with `full_catalog` (unseen items in the training catalog) ranking: `baseline`, `casm_cf`, `mf`, and `hybrid`. These are **not four independently tuned/trainable model runs**. The CASM-CF view uses a baseline fallback when eligible neighbors cannot supply the target rating.

| View | Test RMSE ↓ | Test MAE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|---:|
| Baseline | 1.024774 | **0.822423** | 0.003160 | 0.008333 |
| CASM-CF | 1.033557 | 0.825519 | 0.024591 | 0.048148 |
| MF | 1.096471 | 0.922051 | **0.076772** | **0.105450** |
| Fixed hybrid | **1.021867** | 0.830637 | 0.034870 | 0.055132 |

In that sampled run, 431 interactions were warm and 2,547 were cold-user-only. MF had the lowest reported warm RMSE (0.966784); baseline had the lowest reported cold-user-only RMSE (1.017011). Overall RMSE alone conceals this mixture. The very small overall RMSE difference between fixed hybrid and baseline has not undergone an independent significance analysis.

Files: `results/ablation_30users/ablation_100k_global_temporal_full_catalog.csv` and `.json`.

## 2. Validation-tuned cold-aware hybrid: chronological 60/20/20

```cmd
.venv\Scripts\python.exe run_validation.py --dataset 100K --split-strategy global_temporal --ranking-users 20 --rating-sample-size 3000
```

The run produces approximately **59,999 Train**, **20,000 Validation**, and **20,001 Test** interactions (global timestamp boundaries). A 3,000-row validation rating sample contained **514 warm ratings** used for weight selection by minimizing warm validation RMSE. The selected weights were **baseline 0.0 / CASM-CF 0.2 / MF 0.8**. The tuned variant uses baseline for cold user/item IDs.

The **archived 20-ranking-user Test run** reported:

| View | Test RMSE ↓ | Test MAE ↓ | Warm RMSE ↓ | Cold-user-only RMSE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.024730 | 0.821531 | 1.060541 | 1.016467 | 0.011695 | 0.025000 |
| MF | 1.100060 | 0.924811 | 1.012811 | 1.105088 | **0.088805** | **0.091726** |
| Fixed hybrid | 1.023596 | 0.829766 | 1.026404 | 1.018443 | 0.041617 | 0.091667 |
| Tuned cold-aware | **1.019923** | **0.817790** | **1.008336** | **1.016467** | 0.055971 | 0.057639 |

**Caution:** test ranking was computed for only 20 sampled eligible users in this archived result. The low overall-RMSE improvement of the tuned view is descriptive and should not be mistaken for a statistically established generalization gain.

Files: `results/validation/validation_tuned_100k_global_temporal.csv` and `.json`.

### Additional archived Test run: 72 eligible ranking users

The later run on the **same 60/20/20 chronological split** evaluates all **72 eligible Test ranking users** with `full_catalog`, and reports five views including `casm_cf`. Rating metrics are still computed from **3,000 sampled Test rows**, with **273 warm interactions** in that sample. The original CASM-CF view in this run uses the repository's existing CF scoring rule; it must **not** be equated with the separate *mean-centered* CASM view studied on Validation in section 3.

| Scoring view | Test RMSE ↓ | Test MAE ↓ | Warm RMSE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.024730 | 0.821531 | 1.060541 | 0.004565 | 0.010417 |
| CASM-CF | 1.032023 | 0.822285 | 1.135596 | 0.026041 | 0.036513 |
| MF | 1.100060 | 0.924811 | 1.012811 | **0.096454** | **0.158554** |
| Fixed hybrid | 1.023596 | 0.829766 | 1.026404 | 0.073037 | 0.140564 |
| Tuned cold-aware | **1.019923** | **0.817790** | **1.008336** | 0.084173 | 0.136205 |

The 72-user ranking values **replace neither the 20-user observations nor the Validation-only experiments**: the eligible-user counts and evaluation populations differ. The same 3,000-row Test rating sample explains why the overlapping RMSE/MAE values match between the archived runs. The global-temporal split leaves a large cold-start Test population; ranking excludes cold users and positives outside the training catalog.

Files: `results/validation_72users_with_casm/validation_tuned_100k_global_temporal.csv` and `.json`. A 72-user four-view precursor is retained locally but is not needed to reproduce this five-view table.

## 3. Pearson versus mean-centered CASM-CF: Validation only

```cmd
.venv\Scripts\python.exe -m experiments.compare_pearson_casm
```

This is a **controlled similarity comparison** on the Train/Validation portions of the 60/20/20 split. Both models use global **top-25** user-neighbor selection, at least **three co-rated items**, **mean-centered** rating prediction, and identical full-training-catalog candidates. Only similarity weighting changes.

Rating evaluation uses **514 sampled warm interactions**. Ranking evaluates **113 eligible Validation users**.

| Model | Warm RMSE ↓ | Warm MAE ↓ | NDCG@10 ↑ | MRR@10 ↑ | Precision@10 ↑ | Recall@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Pearson CF | 1.163012 | 0.903232 | **0.044554** | **0.073469** | **0.036283** | **0.051650** |
| CASM-CF, centered | **1.096088** | **0.858664** | 0.029430 | 0.070119 | 0.022124 | 0.022576 |

**Paired per-user NDCG@10 bootstrap** (2,000 draws; CASM − Pearson): mean **−0.015124**, 95% percentile CI **[−0.032621, 0.001139]** (includes zero). CASM better: **12** users; Pearson better: **21**; tied: **80**, including **77** zero-NDCG ties. A mean difference of the observed sign is not enough to claim a statistically clear ranking advantage.

Files in `results/casm_comparison/`: `pearson_vs_casm_validation.csv`, `pearson_casm_per_user.csv`, `pearson_casm_bootstrap.csv`.

## 4. CASM factor ablation: eight matched scoring variants (Validation only)

```cmd
.venv\Scripts\python.exe -m experiments.ablate_casm_components
```

The base formula is:

$$
\text{Similarity}=\text{Pearson}\times\text{Support}\times\text{Jaccard}^{0.65}\times\text{ActivityProxy}^{0.35},
$$

where `Support = common / (common + 8)` and `ActivityProxy = min(1, |Iu|/100) × min(1, |Iv|/100)`. The same mean-centered predictor is applied to all variants, with **25 global neighbors** and **three minimum common ratings**. `Expertise` in the code is based on rating activity, not independent subject-matter expertise.

| Variant | Enabled CASM factors | Warm RMSE ↓ | Warm MAE ↓ | NDCG@10 ↑ | MRR@10 ↑ |
|---|---|---:|---:|---:|---:|
| Pearson | None | 1.163012 | 0.903232 | **0.044554** | 0.073469 |
| Support only | Support | 1.121652 | 0.865331 | 0.023707 | 0.050302 |
| Jaccard only | Jaccard | 1.090477 | 0.848824 | 0.023221 | 0.059106 |
| Expertise only | Activity proxy | 1.155595 | 0.882804 | 0.044151 | **0.095389** |
| No Support | Jaccard + activity | 1.096728 | 0.863917 | 0.022324 | 0.058737 |
| No Jaccard | Support + activity | 1.092362 | 0.855454 | 0.033040 | 0.067903 |
| No Expertise | Support + Jaccard | **1.084717** | **0.848564** | 0.026352 | 0.064588 |
| Full CASM | All three | 1.096088 | 0.858664 | 0.029430 | 0.070119 |

All variants were evaluated on **514 sampled warm ratings** and **113 eligible ranking users**. The following **paired bootstrap differences in per-user NDCG@10** use variant A minus B; a CI spanning zero does not resolve the direction of the population difference:

| Difference (A − B) | Mean | 95% percentile CI |
|---|---:|---|
| Support only − Pearson | −0.020847 | [−0.037523, −0.005725] |
| Jaccard only − Pearson | −0.021334 | [−0.038329, −0.006218] |
| Expertise only − Pearson | −0.000404 | [−0.015199, 0.013301] |
| Full CASM − No Support | +0.007106 | [−0.003764, 0.019469] |
| Full CASM − No Jaccard | −0.003610 | [−0.017432, 0.011434] |
| Full CASM − No Expertise | +0.003078 | [−0.005080, 0.013520] |
| Full CASM − Pearson | −0.015124 | [−0.032621, 0.001139] |

The first two intervals exclude zero, but this was an **exploratory, multi-comparison, adaptively developed** analysis: no multiple-testing correction or post-selection adjustment was applied. Avoid standalone significance declarations about individual factors.

Files in `results/casm_comparison/`: `casm_component_ablation_validation.csv`, `casm_component_ablation_per_user.csv`, `casm_component_ablation_bootstrap.csv`, `casm_component_ablation_metadata.json`.

## 5. All-warm rating evaluation and user-cluster bootstrap (Validation only)

```cmd
.venv\Scripts\python.exe -m experiments.paired_rating_bootstrap
```

Unlike the sampled warm-RMSE results above, this run scores **all 3,375 warm Validation interactions belonging to 118 users**. It uses matched predictions and **2,000 user-cluster bootstrap resamples**. Users, not isolated rating rows, are sampled with replacement; each selected user contributes all associated interactions.

| Model | Warm RMSE ↓ | Warm MAE ↓ |
|---|---:|---:|
| Pearson | 1.172983 | 0.921831 |
| Full CASM | 1.119808 | 0.875707 |
| No Expertise | **1.117709** | **0.872694** |

| Paired difference (A − B) | Metric | Estimate | 95% percentile CI |
|---|---|---:|---|
| Full CASM − Pearson | RMSE | −0.053175 | [−0.088565, −0.021829] |
| Full CASM − Pearson | MAE | −0.046123 | [−0.074305, −0.020381] |
| No Expertise − Full CASM | RMSE | −0.002099 | [−0.014638, 0.008158] |
| No Expertise − Full CASM | MAE | −0.003013 | [−0.015167, 0.007989] |
| No Expertise − Pearson | RMSE | −0.055274 | [−0.090356, −0.024926] |
| No Expertise − Pearson | MAE | −0.049137 | [−0.077684, −0.024399] |

**Negative differences favor model A for error metrics.** The intervals for both Full CASM − Pearson error metrics exclude zero in this exploratory Validation analysis. The No Expertise − Full CASM intervals include zero; the small observed advantage does not establish that removing Expertise is better.

Files in `results/casm_comparison/`: `rating_warm_predictions_validation.csv`, `rating_all_warm_summary.csv`, `rating_user_cluster_bootstrap.csv`.

## 6. Interpretation and reproducibility boundaries

- **Rating ≠ Ranking:** lower warm RMSE did not necessarily mean better Top-10 recommendation quality. Pearson had the highest average NDCG@10 in the eight-variant Validation comparison.
- **Scope of warm rating results:** the 514-interaction sampled results and 3,375-interaction full-warm results are different measurement populations; numerical differences between the tables do not by themselves indicate a model change.
- **Scope of ranking:** ranking includes known users and relevant held-out items that exist in the *training* catalog. A global temporal split creates considerable new-user/item exposure outside this ranking population.
- **Evaluation independence:** experiments in sections 3–5 reuse Validation for designing/comparing variants. Intervals are unadjusted, and they do not independently confirm any model selected after inspecting those results. The earlier Test experiments in sections 1–2 are separate historical comparisons and should not be presented as unbiased confirmation for later variants.
- **Reproducibility:** preserve dataset preparation, split strategy, random seed, rating-sampling settings, eligible-user rules, candidate mode, top-K, and package versions when reproducing a table.
- **Incremental claims:** online updates and cache invalidation exist, but **complete ISSSU**, measured training-speedup, and full MovieLens-10M benchmarking remain future work.

## 7. Tests

From the repository root:

```cmd
.venv\Scripts\python.exe -m compileall -q src experiments tests main.py run_validation.py run_ablation.py
.venv\Scripts\python.exe -m pytest -q
```

Last local output: **56 passed, 1 warning**. The warning is a deprecation notice from the `anyio` pytest plugin. The tests cover, among other things, chronological split properties, ranking protocols, incremental behavior, similarity formulas and eight CASM factor combinations. The test suite is **not** a substitute for full MovieLens end-to-end benchmarking.
