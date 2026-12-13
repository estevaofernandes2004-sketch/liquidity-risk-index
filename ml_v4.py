"""
ML layer on the v4 index - shared functions for Model A and every Model B.

  1  Rules        horizon, rounds, model settings, success criterion
  2  Table        one row per region and forecast date: inputs, simple reference, target
  3  Rounds       which rows train and which rows test in each round
  4  Models       ridge and gradient boosting, fitted on the same rows
  5  Errors       RMSE per round, average, verdict
  6  Significance Diebold-Mariano test with the Harvey-Leybourne-Newbold correction
  7  Municipal    modelling table for the municipal extension

What is forecast. At each forecast date t, liquidity at t+h: the raw components of t+h scored with the
ruler known at t (all region-quarters from 2015Q1 to t), by the v4 rule. Inputs and target are on the
same ruler, so the forecast change is a change in liquidity and not a change of scale.

Model A uses only the liquidity inputs. A Model B is the same call with one extra column:
    run_rounds(table, inputs=INPUTS_A + ["my_variable"])
The baseline (lri_v4.py and its outputs) is only read, never changed.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

import lri_v4 as V

# =====================================================================================================
# 1 · RULES
# =====================================================================================================
HORIZON = 4                                   # quarters ahead (2 and 8 only as robustness)
ROUND_YEARS = [2022, 2023, 2024, 2025]        # rounds on which the models are judged
FINAL_YEAR = 2026                             # final round: the quarters of 2026 with data
MIN_TRAIN = 40                                # a round with fewer training rows is not run
CLIP = (0.01, 0.99)                           # target clipped before the logit
RIDGE_ALPHA = 1.0                             # on inputs standardised with the training rows
GB = dict(max_depth=2, n_estimators=200, learning_rate=0.05, subsample=0.8, min_samples_leaf=5, random_state=42)
SUCCESS_MARGIN = 0.10                         # average RMSE at least 10% below the reference ...
SUCCESS_ROUNDS = 3                            # ... and lower than the reference in at least 3 of the 4 rounds
K = list(V.SIGNS_REG)                         # the five components
INPUTS_A = [f"lvl_{c}" for c in K] + [f"chg_{c}" for c in K]      # 10 liquidity inputs


# =====================================================================================================
# 2 · TABLE
# =====================================================================================================
def build_table(panel, horizon=HORIZON, lag=4):
    """Modelling table, one row per region and forecast date t (from the first quarter with a 12-quarter ruler).
      lvl_<c>          score of component c at t, on the ruler of t (equal to v4_past)
      chg_<c>          that score minus the score of t-lag, both on the ruler of t
      ref              the index at t on the ruler of t (v4_past): the simple reference "no change"
      target           the index of t+horizon on the ruler of t (NaN when t+horizon is after the data)
      target_v4_past   the index of t+horizon on its own ruler (the saved v4_past), for robustness
      old_borders      1 when the row uses a Centro or Alentejo quarter before 2020Q1 (inputs or target)
    Blanks are never filled."""
    RP = V.regional_panel(panel)
    periods = sorted(RP.period.unique())
    first = pd.Period(V.STUDY_WINDOW[0], "Q") + V.BURN_IN - 1
    border = pd.Period(V.SIR_BORDER_CHANGE, "Q")
    rows = []
    for t in [q for q in periods if q >= first]:
        sc = V.score_on_ruler(RP, t, ["region"], V.SIGNS_REG, V.MIN_REG).set_index(["region", "period"])
        own = None
        if t + horizon in periods:      # the same quarter on its own ruler
            own = V.score_on_ruler(RP, t + horizon, ["region"], V.SIGNS_REG, V.MIN_REG).set_index(["region", "period"])
        for r in V.REGIONS:
            now = sc.loc[(r, t)]
            past = sc.loc[(r, t - lag)] if (r, t - lag) in sc.index else None
            fut = sc.loc[(r, t + horizon)] if (r, t + horizon) in sc.index else None
            row = {"region": r, "period": t, "target_period": t + horizon}
            for c in K:
                row[f"lvl_{c}"] = now[c]
                row[f"chg_{c}"] = now[c] - past[c] if past is not None else np.nan
            row["ref"] = now["lri"]
            row["target"] = fut["lri"] if fut is not None else np.nan
            row["target_v4_past"] = own.loc[(r, t + horizon), "lri"] if own is not None else np.nan
            row["old_borders"] = int(r in V.SIR_OLD_BORDER_REGIONS and (t - lag) < border)
            rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================================================
# 3 · ROUNDS
# =====================================================================================================
def split_round(table, year, horizon=HORIZON):
    """Round for `year`: test = rows whose target quarter is in that year; training = rows whose target
    quarter is earlier than the first forecast date of the round, so every training answer was already
    known when the first forecast of the round was made."""
    test = table[table.target_period.dt.year == year]
    if test.empty:
        return table.iloc[0:0], test
    first_forecast = pd.Period(f"{year}Q1", "Q") - horizon
    return table[table.target_period < first_forecast], test


def round_plan(table, inputs=INPUTS_A, target="target", horizon=HORIZON):
    """Rows available per round (complete rows only), before any model is fitted."""
    d = table.dropna(subset=[*inputs, "ref", target])
    out = []
    for y in [*ROUND_YEARS, FINAL_YEAR]:
        tr, te = split_round(d, y, horizon)
        out.append({"round": y, "forecasts made": f"{te.period.min()}–{te.period.max()}" if len(te) else "",
                    "training forecast dates": f"{tr.period.min()}–{tr.period.max()}" if len(tr) else "",
                    "training rows": len(tr), "test rows": len(te), "run": len(tr) >= MIN_TRAIN and len(te) > 0})
    return pd.DataFrame(out).set_index("round")


# =====================================================================================================
# 4 · MODELS
# =====================================================================================================
def _logit(y):
    y = np.clip(np.asarray(y, float), *CLIP)
    return np.log(y / (1 - y))


def _expit(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def fit_ridge(train, inputs, target="target", alpha=RIDGE_ALPHA):
    """Ridge on the logit of the target; inputs standardised with the training rows only.
    Returns a function that forecasts on the 0-1 scale, and the standardised coefficients."""
    X = train[inputs].astype(float)
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1.0)
    m = Ridge(alpha=alpha).fit(((X - mu) / sd).values, _logit(train[target]))
    predict = lambda d: _expit(m.predict(((d[inputs].astype(float) - mu) / sd).values))
    return predict, pd.Series(m.coef_, index=inputs)


def fit_gb(train, inputs, target="target", **over):
    """Gradient boosting on the logit of the target, fixed settings (GB); `over` only for the sensitivity."""
    m = GradientBoostingRegressor(**{**GB, **over}).fit(train[inputs].astype(float).values, _logit(train[target]))
    predict = lambda d: _expit(m.predict(d[inputs].astype(float).values))
    return predict, pd.Series(m.feature_importances_, index=inputs)


def run_rounds(table, inputs=INPUTS_A, target="target", horizon=HORIZON, ridge_alpha=RIDGE_ALPHA, gb_over=None, ids=("region",)):
    """Fit ridge and gradient boosting in every round, each from scratch, on the same complete rows.
    Returns (forecasts, weights): forecasts has one row per test row with the realised value `y`, the
    simple reference `ref` and the two forecasts; weights has the ridge coefficients (standardised
    inputs) and the gradient-boosting importances per round. `ids`: the columns that identify a unit
    (regional default; municipal extension: sir_region, municipality, region)."""
    d = table.dropna(subset=[*inputs, "ref", target]).copy()
    fc, wt = [], []
    for y in [*ROUND_YEARS, FINAL_YEAR]:
        tr, te = split_round(d, y, horizon)
        if len(tr) < MIN_TRAIN or te.empty:
            continue
        p_r, coef = fit_ridge(tr, inputs, target, ridge_alpha)
        p_g, imp = fit_gb(tr, inputs, target, **(gb_over or {}))
        out = te[[*ids, "period", "target_period", "ref"]].copy()
        out.insert(0, "round", y)
        out["y"], out["ridge"], out["gb"], out["n_train"] = te[target].values, p_r(te), p_g(te), len(tr)
        fc.append(out)
        wt.append(pd.DataFrame({"round": y, "input": inputs, "ridge_coef": coef.values, "gb_importance": imp.values}))
    return pd.concat(fc, ignore_index=True), pd.concat(wt, ignore_index=True)


# =====================================================================================================
# 5 · ERRORS
# =====================================================================================================
MODELS = ["ref", "ridge", "gb"]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def errors(fc, models=MODELS):
    """RMSE on the 0-1 scale per round, plus the average over the judged rounds (ROUND_YEARS)."""
    e = pd.DataFrame({m: fc.groupby("round")[["y", m]].apply(lambda g: rmse(g["y"], g[m])) for m in models})
    e["test rows"] = fc.groupby("round").size()
    e["training rows"] = fc.groupby("round").n_train.first()
    judged = e.loc[[y for y in ROUND_YEARS if y in e.index], models]
    e.loc["average (judged rounds)"] = {**judged.mean().to_dict(), "test rows": np.nan, "training rows": np.nan}
    return e


def verdict(err, model, against="ref"):
    """The success criterion fixed in advance, for one model against one comparison."""
    judged = err.loc[[y for y in ROUND_YEARS if y in err.index]]
    gain = 1 - judged[model].mean() / judged[against].mean()
    wins = int((judged[model] < judged[against]).sum())
    return {"model": model, "against": against, "average RMSE": judged[model].mean(), "comparison RMSE": judged[against].mean(),
            "improvement": gain, "rounds better": f"{wins} of {len(judged)}",
            "passes": bool(gain >= SUCCESS_MARGIN and wins >= min(SUCCESS_ROUNDS, len(judged)) and len(judged) == len(ROUND_YEARS))}


# =====================================================================================================
# 6 · SIGNIFICANCE
# =====================================================================================================
def dm_test(fc, model, against, horizon=HORIZON, years=ROUND_YEARS, level=0.05):
    """Diebold-Mariano test, one-sided, with the small-sample correction of Harvey, Leybourne and Newbold (1997).
    fc holds the realised value `y` and the two forecasts, on the same rows. Loss = squared error on the 0-1 scale.
    The loss difference (model minus comparison) is averaged over the regions at each forecast date, which gives one
    value per date; its long-run variance uses a Newey-West window of horizon - 1 quarters. H1: the model has a lower
    expected squared error. p-value from Student t with n - 1 degrees of freedom. Judged rounds only."""
    from scipy import stats
    d = fc[fc["round"].isin(years)]
    s = ((d["y"] - d[model]) ** 2 - (d["y"] - d[against]) ** 2).groupby(d["period"]).mean().sort_index()
    n, h = len(s), horizon
    u = (s - s.mean()).to_numpy()
    lrv = float(np.mean(u ** 2))
    for k in range(1, h):                                   # Bartlett weights 1 - k/h for lags 1..h-1
        lrv += 2 * (1 - k / h) * float(np.mean(u[k:] * u[:-k]))
    if lrv <= 0:                                            # can happen in small samples: fall back to the variance
        lrv = float(np.mean(u ** 2))
    dm = s.mean() / np.sqrt(lrv / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = float(stats.t.cdf(hln, df=n - 1))
    return {"model": model, "against": against, "forecast dates": n, "mean loss difference": float(s.mean()),
            "statistic": float(hln), "p-value (one-sided)": p, "significant at 5%": bool(p < level)}


# =====================================================================================================
# 7 · MUNICIPAL EXTENSION
# =====================================================================================================
K_MUNI = list(V.SIGNS_MUNI)                                                   # the four municipal components
INPUTS_A_MUNI = [f"lvl_{c}" for c in K_MUNI] + [f"chg_{c}" for c in K_MUNI]  # 8 liquidity inputs
MUNI_SETS = {"dense": V.MUNI_SIR_REGIONS,     # 43 municipalities of SIR AM Lisboa, AM Porto, Algarve, own pooled ruler
             "all": None}                     # all mainland municipalities, national municipal ruler
MUNI_IDS = ["sir_region", "municipality", "region"]


def build_table_muni(qm, which="dense", horizon=HORIZON, lag=4):
    """Municipal modelling table, one row per municipality and forecast date t (from the first quarter with a
    12-quarter ruler). Same definitions as build_table, on the municipal rule (four components, at least 3 of 4)
    and on the ruler of the chosen set (`which`: "dense" or "all"):
      lvl_<c>, chg_<c>   score at t and its change since t-lag, both on the ruler of t
      ref                the municipal index at t on the ruler of t (v4_past)
      target             the municipal index at t+horizon on the ruler of t
    `region` is the municipality's region in the regional index (AM Porto -> Norte), used to add regional variables.
    Blanks are never filled."""
    MP = V.municipal_panel(qm, sir_regions=MUNI_SETS[which])
    if "region" not in MP:
        MP["region"] = MP.sir_region.map(V.SIR_TO_V3)
    units = MP[V.U_MUNI + ["region"]].drop_duplicates(V.U_MUNI).set_index(V.U_MUNI)["region"]
    periods = sorted(MP.period.unique())
    first = pd.Period(V.STUDY_WINDOW[0], "Q") + V.BURN_IN - 1
    out = []
    for t in [q for q in periods if q >= first]:
        sc = V.score_on_ruler(MP, t, V.U_MUNI, V.SIGNS_MUNI, V.MIN_MUNI).set_index(V.U_MUNI)
        now = sc[sc.period == t]
        past = sc[sc.period == t - lag].reindex(now.index)
        fut = sc[sc.period == t + horizon].reindex(now.index)
        d = pd.DataFrame(index=now.index)
        for c in K_MUNI:
            d[f"lvl_{c}"] = now[c]
            d[f"chg_{c}"] = now[c] - past[c]
        d["ref"] = now["lri"]
        d["target"] = fut["lri"]
        d = d.reset_index()
        d.insert(2, "region", d.set_index(V.U_MUNI).index.map(units))
        d.insert(3, "period", t)
        d.insert(4, "target_period", t + horizon)
        out.append(d)
    return pd.DataFrame(pd.concat(out, ignore_index=True))
