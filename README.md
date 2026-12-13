# A Machine Learning-Based Real Estate Liquidity Risk Index for Portugal

**Authors:** António Santos and Estêvão Fernandes  
**Supervisor:** Miguel Matos  
Master's thesis, Master's in Business Analytics, NOVA SBE, December 2026

A housing **liquidity risk index** for mainland Portugal, by region and by municipality, plus a **forecasting layer** that tests whether macroeconomic and credit variables help forecast that liquidity one year ahead.

> *How can a housing liquidity risk index be used to assess the vulnerability of Portugal's regional housing markets under different macroeconomic and credit scenarios?*

The project has two layers:

1. **The index** (`lri_v4.py`, `build_index_v4.ipynb`). Five liquidity components from Confidencial Imobiliário (SIR – Sistema de Informação Residencial) and INE are scored against one common ruler and averaged into an index from 0 (most liquid) to 1 (least liquid), for the five SIR regions, the mainland and the municipalities.
2. **The forecasting layer** (`ml_v4.py`, `model_a.ipynb`, four `model_b_*.ipynb`). **Model A** forecasts the index four quarters ahead from liquidity alone. Each **Model B** adds one variable (mortgage rate, unemployment, foreign investment or credit standards) and is judged against Model A and against a no-change reference.

**Study window: 2015Q1–2026Q2**, the only period in which all five regions have data. Nothing before 2015Q1 is scored or saved; the source files are still read from their start, because the four-quarter transactions of 2015 need 2014.

## Folder layout

```
lri_v4.py                       index module: rules, reading the source files, scoring, checks
build_index_v4.ipynb            builds the index (regional, municipal, real-time) and its checks and figures
ml_v4.py                        forecasting module: modelling table, rounds, models, errors, verdict, tests
model_a.ipynb                   Model A: liquidity alone
model_b_rate.ipynb              Model B: new-loan mortgage rate
model_b_unemployment.ipynb      Model B: regional unemployment (+ a municipal variable from IEFP)
model_b_foreign_investment.ipynb  Model B: foreign direct investment in real estate
model_b_credit_standards.ipynb  Model B: banks' credit standards for housing loans
data/                           source files of the index (read only)
data/macro/                     source files of the Model B variables (read only)
outputs/index_v4/               everything written by build_index_v4.ipynb
outputs/ml/                     everything written by model_a.ipynb and the Model B notebooks
```

## How to run

Open the notebooks from this folder (the repo root) and **Restart & Run All** in this order:

1. `build_index_v4.ipynb` (2–3 minutes the first time, seconds afterwards: the panels are reused until the source files change)
2. `model_a.ipynb`
3. the four `model_b_*.ipynb`, in any order

Each Model B first rebuilds Model A and stops unless it reproduces `outputs/ml/model_a_forecasts.csv`, so Model A must be run before them. Section 27 of `build_index_v4.ipynb` (the figure of the four hypotheses) needs all four Model B results; if one is missing the section is skipped, and running the notebook again afterwards draws it.

**Requirements:** Python 3.12.8 and the packages in `requirements.txt` (`pip install -r requirements.txt`), pinned to the versions of the saved runs: pandas, numpy, scikit-learn, scipy, matplotlib, openpyxl, and pypdf (only for Part III of `model_b_unemployment.ipynb`). Gradient-boosting results can move slightly across package versions; every Model B notebook prints the versions it ran with.

**Inputs are checked.** Every source file is checked against its SHA-256 before it is used (`INPUT_HASHES` in `lri_v4.py`; `SOURCE_FILES` and similar dictionaries at the top of each Model B notebook). If a file is replaced on purpose, update its hash and rerun; the panels are rebuilt automatically.

## Data

### `data/` — the index

| File | Source | Used for |
|---|---|---|
| `Regiões_oferta.xlsx`, `Regiões_venda.xlsx` | SIR, regional listings and sales | absorption time, % repriced, revision rate, discount; SIR sales |
| `municipios/oferta/*`, `municipios/venda/*` (12 workbooks) | SIR, municipal listings and sales, by region | the municipal components |
| `transactions_long.csv` | INE, housing transactions | turnover |
| `completions_long.csv` | INE, completed dwellings | rolls the dwelling stock forward after 2022 (stock of 2022 + cumulative completions) |
| `Alojamentos familiares clássicos 10-01.csv`, `… 22-11.csv` | INE, dwelling stock by municipality (2001–2010, 2011–2022), exports kept unchanged | denominator of turnover, summed to SIR's regions |
### `data/macro/` — the Model B variables

| File | Source | Read by |
|---|---|---|
| `taa_novos_contratos_habitacao_2015_2026_trimestral.csv` | BPstat 12748362, rate on new housing-loan contracts excluding renegotiations, quarterly mean | `model_b_rate` (main series) |
| `taa_credito_habitacao_2009_2026_trimestral.csv` | BPstat 12533735, the same rate on new operations including renegotiations | `model_b_rate` (robustness) |
| `euribor.csv` | ECB, 6-month Euribor, monthly | `model_b_rate` (robustness) |
| `taxa_desemprego_regioes_2009_2026_trimestral.csv` | INE Labour Force Survey, unemployment rate by SIR region (NUTS 2024 regions weighted by active population) and `Portugal` | `model_b_unemployment` |
| `desemprego/<month>-<yy>.pdf` | IEFP, "Desemprego registado por concelhos", monthly | `model_b_unemployment` Part III |
| `desemprego/Populacao_15-64_municipios_2001-2025.xlsx` | INE via PORDATA, resident population aged 15–64 by municipality | `model_b_unemployment` Part III |
| `Foreign demand  BPstat 2008-26.csv` | BPstat 12565842, direct investment in Portugal through real estate, quarterly, EUR million | `model_b_foreign_investment` |
| `Transações (N.º) de alojamentos familiares por Localização geográfica (NUTS - 2024).csv` | INE 0012785, transactions by NUTS 2024 region and buyer's tax domicile (from 2019) | `model_b_foreign_investment` Part III |
| `ECB_Data_Portal_20261118183325.csv` | ECB Bank Lending Survey, Portugal: credit standards for house-purchase loans, net percentage | `model_b_credit_standards` |
| `BLS_PT_housing_terms_factors 03-26.csv` | ECB Bank Lending Survey, Portugal: terms, conditions and factors for house-purchase loans | `model_b_credit_standards` Part III |

## The index

### Components

| Level | Components (sign: + means higher = less liquid) | Minimum to score |
|---|---|---|
| Region (5 SIR regions) | absorption time (+), % repriced (+), revision rate (−), discount (−), turnover (−) | 4 of 5 |
| Municipality | the same without turnover (INE does not publish transactions by municipality) | 3 of 4 |
| Mainland | transaction-weighted mean of the regional values | |

Equal weights; blanks are never filled. A principal-component check in section 2 of `build_index_v4.ipynb` shows one strong common factor and supports equal weights.

### The ruler and the two versions

Every component value is placed on a **ruler**, a set of reference values, with the mid-ECDF: score = (#ruler < x + #ruler ≤ x) / (2·#ruler), from 0 to 1. The index is the mean of the component scores. Because all units share one ruler, levels can be compared across regions and municipalities.

| Version | In code and files | Ruler | Values | Uses later data? | Use it for |
|---|---|---|---|---|---|
| **Full-window index** | `v4_all` | all units of the level, 2015Q1–2026Q2 | 2015Q1–2026Q2 | yes | description: episodes, levels over time, comparing units |
| **Real-time index** | `v4_past` | all units of the level, 2015Q1 up to t | from 2017Q4 (the ruler needs 12 quarters); never revised | no | forecasting, scenarios, anything that must not use later data |

The two versions rank units almost identically within a quarter, but the real-time index is lower in the early years (its ruler then holds only the illiquid 2015–2017 period), so it should not be used to compare levels across years.

**Flag:** index above 0.5, the middle of the ruler. **Breadth:** share of a region's municipalities above 0.5.

### Municipal sets

- **All mainland municipalities** on one national ruler (`lri_muni_v4_all` / `_past`): 215 municipalities. Centro, Norte and Alentejo are thin markets with few scored quarters.
- **The dense set**: the 43 municipalities of SIR AM Lisboa, AM Porto and Algarve, where SIR coverage is nearly complete, on their own pooled ruler (`lri_muni_dense_v4_all` / `_past`). This is the main set for the municipal forecasts.

### `build_index_v4.ipynb`

| Part | Sections |
|---|---|
| I · Regional index (full-window) | 1 data assembly · 2 checks before scoring (coverage breaks, redundancy, PCA weights) · 3 scoring · 4 regional index · 5 mainland aggregate · 6 component scores by year · 7 validation against known episodes · 8 limitations · 9 consistency checks |
| II · Municipal extension (full-window) | 10 data, coverage and scoring · 11 municipal index and the dense set · 12 breadth and consistency with the regional index · limitations |
| III · Real-time index | 13 regional · 14 mainland · 15 municipal and breadth · 16 checks · 17 how to use it · 18 save |
| IV · Supplementary checks | 19 persistence (autocorrelation) · 20 leave one component out · 21 lead–lag with the SIR sale price · 22 save |
| V · Figures for the thesis annex | 23 index by period · 24 mean level against the 2022–23 change, by region · 25 change in the mainland component scores 2022–23 · 26 waterfall of the mainland real-time components 2022–23 · 27 the four hypotheses against Model A · 28 save |

### Outputs: `outputs/index_v4/`

| File | Content |
|---|---|
| `panel_regional_v4.csv`, `panel_municipal_v4.csv` | the panels built from `data/`, study window only (raw components, SIR sales and listings, INE transactions, stock, turnover). The forecasting notebooks start from these |
| `panels_built_from.txt` | fingerprint of the source files the panels were built from (the panels are rebuilt when it changes) |
| `lri_regional_v4_all.csv`, `lri_regional_v4_past.csv` | regional index: component scores, `n_components`, index, flag, `sir_old_borders` |
| `lri_municipal_v4_all.csv`, `lri_municipal_v4_past.csv` | municipal index on the national ruler, with `region` (5 regions) and `sir_region` (SIR's 6); the dense set's own-ruler index in the extra column `lri_muni_dense_v4_*`; in `_all` also `sales`, `listings`, `scored_quarters` |
| `lri_national_v4.csv` | mainland index, full-window and real-time side by side |
| `checks_v4.xlsx` | the tables shown in the notebook, one sheet each (no code reads it) |
| `checks/` | the tables of Parts IV and V as CSV: `index_acf`, `index_leave_one_out`, `index_leadlag`, `price_vs_components`, `sir_price_regional`, and one `fig_*.csv` with the numbers behind each Part V figure |
| `figures/` | `fig2_regional_v4_all`, `fig4_pca_weights`, `fig7_v4_all_vs_v4_past`, `fig8_municipal_v4_all_by_region`, `fig_mainland_v4_all`, `fig_acf_v4`, `fig_leadlag_price_v4`, `fig_index_by_period`, `fig_regional_vulnerability`, `fig_component_change_2023`, `fig_waterfall_2022_2023`, `fig_hypotheses_vs_model_a` (PNG, 300 dpi) |

## The forecasting layer

Every forecast uses the **real-time index**, so no model sees data from after its forecast date.

### What is forecast and how it is judged

| | |
|---|---|
| Target | the index of each region four quarters ahead (t+4), scored on the ruler known at t. Fitted on the logit of the target, clipped to [0.01, 0.99]; errors on the 0–1 scale |
| Simple reference | no change: the index at t+4 equals the index at t |
| Model A inputs | 10: for each of the five components, its score at t and its change since t−4, on the ruler of t |
| Models | ridge regression (α = 1, inputs standardised on the training rows) and gradient boosting (depth 2, 200 trees, learning rate 0.05, subsample 0.8, min. 5 per leaf, seed 42); no tuning |
| Rounds | one per target year 2022, 2023, 2024, 2025 (judged) and 2026 (final round, not judged). Each round trains from scratch only on answers known before its first forecast date; a round needs at least 40 training rows |
| Error | RMSE per round and averaged over the four judged rounds |
| Success rule | average RMSE at least **10% below** the comparison **and** lower in at least **3 of 4** rounds; judged separately for ridge and gradient boosting |
| Significance | Diebold–Mariano with the Harvey–Leybourne–Newbold correction (`dm_test`), on the squared-error difference averaged over units at each forecast date (16 dates), one-sided, 5%. Reported next to the success rule, not part of it. The rate and unemployment notebooks also report the Clark–West test |

### Model B

Each Model B adds one variable to Model A's 10 inputs, in two columns:

| Column | Definition | Known at t? |
|---|---|---|
| `fwd_<var>` | change of the variable during the forecast year, t → t+4 | no: this makes it a **conditional forecast** ("given how the variable actually moved over the next year…"), which is what the scenarios need |
| `chg_<var>` | change of the variable in the year before, t−4 → t | yes |

| Variable | Quarterly value | Change | Expected sign of `fwd` |
|---|---|---|---|
| Mortgage rate (`rate`) | mean of the three months | difference, percentage points | + |
| Unemployment (`unemployment`) | regional rate | difference, percentage points | + |
| Foreign investment (`foreign_investment`) | sum of the last four quarters | difference of logs × 100 | − |
| Credit standards (`credit_standards`) | net percentage, assigned to the quarter before the survey round | none: `chg` = mean of the balances of t−3..t, `fwd` = mean of t+1..t+4 | + |

The rate, foreign investment and credit standards are national: the same value enters every region. Unemployment varies by region.

Each Model B is compared with **Model A** (does the variable add anything to liquidity alone?) and with the **simple reference** (is the model useful at all?), on exactly the rows both share. **Scenarios:** with the models of the final round, `fwd_<var>` is set to 0 and to ±1 and ±2 standard deviations of its training values, with `chg_<var>` at its observed value; shocks outside the training range are marked.

**Robustness rows** (reported, never used to choose): `chg_<var>` only (a genuine forecast); `chg` one quarter earlier (publication lag); ridge α = 10; and the variable's own rows (for example the rate on new operations and the 6-month Euribor in `model_b_rate`, national unemployment in `model_b_unemployment`).

### Municipal extension

Model A and every Model B are also run by municipality, as an extension; the regional result is the main one. Units: the dense set (main) and all mainland municipalities (robustness). Model A uses **8** inputs (four components, no turnover); rounds, models, settings and success rule are the same; the significance test averages over municipalities at each forecast date. A national variable enters every municipality with the same value; regional unemployment enters each municipality with its region's value (AM Porto: Norte).

### Notebooks

| Notebook | Parts and sections |
|---|---|
| `model_a.ipynb` | **I regional:** 1 inputs · 2 modelling table · 3 results and verdict (with `dm_test`) · 4 forecasts by region (4b error by round and region) · 5 final round · 6 what the models rely on · 7 robustness (7b ridge on the change in the index) · 8 save. **II municipal:** 9 table · 10 verdict · 11 by SIR region · 12 what the models rely on · 13 robustness · 14 save |
| `model_b_<variable>.ipynb` (all four) | **I regional:** 0 configuration (variable, hypothesis, expected sign, source files and hashes) · 1 rules · 2 Model A reproduced · 3 the variable · 4 Model B · 5 verdict · 6 what changed (errors, coefficients, training-range table) · 7 scenarios · 8 robustness and save. **II municipal:** 9 municipal Model A reproduced · 10 the variable by municipality · 11 municipal Model B · 12 verdict · 13 what changed · 14 scenarios, robustness and save |
| `model_b_rate.ipynb` | adds the 6-month Euribor and the rate on new operations as robustness rows, and the Clark–West test |
| `model_b_unemployment.ipynb` | adds 8b (sensitivity to the Alentejo value of 2020Q2) and **Part III, municipal Model B with a local variable**: registered unemployed (IEFP, read from the monthly PDFs) as a share of the population aged 15–64, by municipality (15 IEFP files · 16 population and names · 17 the local variable · 18 Model B and verdict · 19 local against regional · 20 what changed · 21 errors and gains by municipality · 22 scenarios, robustness and save) |
| `model_b_foreign_investment.ipynb` | adds **Part III, regional foreign demand (descriptive, not judged)**: INE transactions by buyer's domicile, 2019–2026 (15 data · 16 FDI as a measure of foreign demand · 17 regional exposure) and 18 figures for the thesis |
| `model_b_credit_standards.ipynb` | adds **Part III, price or availability of credit (descriptive, not judged)**: Bank Lending Survey terms and conditions by tightening episode (15 data · 16 price and non-price terms) and 17 figures for the thesis |

### Outputs: `outputs/ml/`

| Files | Written by | Content |
|---|---|---|
| `model_a_table.csv`, `model_a_forecasts.csv`, `model_a_errors.csv`, `model_a_robustness.csv` | `model_a` | modelling table; every forecast (**the file every Model B is compared with**); error per round; robustness table |
| `model_a_errors_by_region*.csv/.xlsx`, `model_a_change_target_*.csv` | `model_a` | errors by region; ridge on the change in the index (7b) |
| `model_a_muni_*.csv` | `model_a` | the municipal Model A (table, forecasts, errors, robustness) |
| `fig_model_a_*.png` | `model_a` | errors, by region, errors by region, municipal errors |
| `macro_<var>.csv` | each Model B | the transformed variable (`fwd_<var>`, `chg_<var>` by period and region) |
| `model_b_<var>_{forecasts,errors,verdict,scenarios,robustness,training_range}.csv` | each Model B | regional results |
| `model_b_<var>_muni_*.csv` | each Model B | municipal results |
| `fig_model_b_<var>_errors.png`, `fig_model_b_<var>_muni_errors.png` | each Model B | errors by round |
| `model_b_rate_series_comparison.csv` | `model_b_rate` | the three rate series compared |
| `model_b_unemployment_significance.csv`, `_alentejo_sensitivity.csv` | `model_b_unemployment` | significance tests; section 8b |
| `macro_unemployment_local_muni.csv`, `model_b_unemployment_local_*`, `fig_model_b_unemployment_local_*.png` (6) | `model_b_unemployment` | Part III (local variable) |
| `foreign_buyers_*.csv`, `fig_foreign_buyers_*.png` | `model_b_foreign_investment` | Part III (foreign demand) |
| `bls_*.csv`, `bls_fig_terms.png` | `model_b_credit_standards` | Part III (Bank Lending Survey) |
| `model_b_<var>_coefficients.csv`, `fig_model_b_<var>_{training_range,coefficients,scenarios}.png` | `model_b_foreign_investment`, `model_b_credit_standards` | figures for the thesis |

## Modules

**`lri_v4.py`** — the index. Constants: `INPUT_HASHES`, `STUDY_WINDOW`, `SIGNS_REG`, `SIGNS_MUNI`, `MUNI_SIR_REGIONS`, `FLAG_THRESHOLD`. Reading: `check_inputs`, `load_sir`, `load_sir_muni`, `load_ine`, `load_stock`, `build_panels`, `regional_panel`, `municipal_panel`. Scoring: `mid_ecdf`, `build_v4_all`, `build_v4_past`, `score_on_ruler` (scores any quarter on the ruler known at a chosen date), `build_v4`. Aggregation and checks: `national`, `flag`, `breadth`, `aggregate_to_region`, `pca_weight_check`, `episodes`, `all_vs_past`.

**`ml_v4.py`** — the forecasting machinery shared by every model. Settings: `HORIZON`, `ROUND_YEARS`, `FINAL_YEAR`, `MIN_TRAIN`, `RIDGE_ALPHA`, `GB`, `SUCCESS_MARGIN`, `SUCCESS_ROUNDS`, `INPUTS_A`, `INPUTS_A_MUNI`. Functions: `build_table`, `build_table_muni`, `round_plan`, `run_rounds`, `fit_ridge`, `fit_gb`, `errors`, `verdict`, `dm_test`.

## Main results

Regional, average RMSE of the four judged rounds; ridge against Model A (positive = more accurate). Numbers in `outputs/index_v4/checks/fig_hypotheses_vs_model_a.csv` and the `*_verdict.csv` files.

| Model | Ridge vs Model A | Rounds better | p-value | Passes? |
|---|---|---|---|---|
| Model A vs simple reference | −8.4% | 2 of 4 | 0.68 | no |
| H1 Mortgage rate | −91.0% | 1 of 4 | 0.92 | no |
| H2 Unemployment | +9.1% | 4 of 4 | 0.0004 | no (just short of the 10% margin) |
| H3 Foreign investment | −71.5% | 0 of 4 | 0.98 | no |
| H4 Credit standards | −14.7% | 1 of 4 | 0.98 | no |

## Cautions

- **SIR old borders.** Until 2019Q4 SIR's Centro and Alentejo used the old borders (Lezíria do Tejo in Alentejo). Flagged in `sir_old_borders`; a Model A robustness row leaves those rows out.
- **Dwelling stock** is INE's stock by municipality summed to SIR's regions with Lezíria in Centro, so turnover uses the same map as the transactions.
- **Norte 2019Q1–Q3:** SIR sales ÷ INE transactions falls below the 0.98–1.02 band in consistency check 3 (section 9); reported, not corrected; it does not enter the index directly.
- **Structural differences:** part of Alentejo's and Centro's lower liquidity is structural (smaller markets, slower absorption); models with unit fixed effects would remove it.
- **Comparable levels assumed:** a common ruler assumes SIR measures mean the same across units; thin markets are noisier.
- **Publication lag:** every series is treated as known at the end of its quarter.
- **Few episodes:** 2015–2026 holds one cycle (Covid 2020–21, the rate rise 2022–23), and the significance test has only 16 forecast dates, so modest real gains may not be significant.

## How to cite

```bibtex
@mastersthesis{santos_fernandes_2026,
  author = {Santos, António and Fernandes, Estêvão},
  title  = {A Machine Learning-Based Real Estate Liquidity Risk Index for Portugal},
  school = {NOVA School of Business and Economics},
  type   = {Master's thesis, Master's in Business Analytics},
  year   = {2026},
  month  = {dec}
}
```

## License

The code is released under the MIT License (see `LICENSE`), © 2026 António Santos and Estêvão Fernandes.
