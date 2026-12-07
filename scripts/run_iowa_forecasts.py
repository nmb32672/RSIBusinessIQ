#!/usr/bin/env python3
"""Weekly demand backtests for Iowa liquor sales, 2021-2024."""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict, Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

BASE = Path("/Users/Way/Downloads/Data/iowa-liquor-sales")
OUT = BASE / "forecast_out"
CACHE = OUT / "weekly_cache.pkl"
YEARS = [2021, 2022, 2023, 2024]
PY_START = time.time()


def log(msg):
    print(f"[{time.time() - PY_START:7.1f}s] {msg}", flush=True)


def files_for(year):
    return sorted(glob.glob(str(BASE / f"iowa_liquor_sales_{year}_*" / f"*_{year}_*_part_*.csv")))


def iso_weeks_2021_2024():
    weeks = []
    d = date(2021, 1, 4)  # Monday, 2021-W01
    while True:
        y, w, _ = d.isocalendar()
        if y > 2024:
            break
        if y >= 2021:
            weeks.append((y, w))
        d += timedelta(days=7)
    # unique preserve order
    out, seen = [], set()
    for yw in weeks:
        if yw not in seen:
            seen.add(yw)
            out.append(yw)
    return out


def wape(actual, pred):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    den = np.sum(np.abs(a))
    if den <= 0:
        return None
    return float(np.sum(np.abs(p - a)) / den * 100.0)


def mae(actual, pred):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    if a.size == 0:
        return None
    return float(np.mean(np.abs(p - a)))


def tsb_forecast(y, h=1, alpha=0.1, beta=0.1):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return np.zeros(h)
    z = 0.0
    p = 0.0
    started = False
    for val in y:
        if not started:
            if val > 0:
                z, p, started = val, 1.0, True
            continue
        if val > 0:
            z = alpha * val + (1 - alpha) * z
            p = beta * 1.0 + (1 - beta) * p
        else:
            p = (1 - beta) * p
    if not started:
        return np.zeros(h)
    return np.full(h, max(0.0, p * z))


def seasonal_naive_value(y, t, season=52):
    if t >= season:
        return max(0.0, float(y[t - season]))
    return max(0.0, float(np.mean(y[:t]))) if t else 0.0


def ma4_value(y, t):
    if t <= 0:
        return 0.0
    sl = y[max(0, t - 4) : t]
    return float(np.mean(sl)) if sl.size else 0.0


def holt_winters_forecast(y, h, season=52):
    y = np.asarray(y, dtype=float)
    if y.size < season * 2:
        # fallback: mean of last 4
        mu = float(np.mean(y[-4:])) if y.size else 0.0
        return np.full(h, max(0.0, mu))
    try:
        fit = ExponentialSmoothing(
            y,
            trend="add",
            seasonal="add",
            seasonal_periods=season,
            initialization_method="estimated",
        ).fit(optimized=True, remove_bias=True)
        fc = np.asarray(fit.forecast(h), dtype=float)
        return np.maximum(fc, 0.0)
    except Exception:
        mu = float(np.mean(y[-4:])) if y.size else 0.0
        return np.full(h, max(0.0, mu))


def features_at(y, t, wow, n_wow=53):
    """Features to predict y[t] using history y[:t]."""
    lag1 = y[t - 1] if t >= 1 else 0.0
    lag2 = y[t - 2] if t >= 2 else lag1
    lag4 = y[t - 4] if t >= 4 else lag1
    lag13 = y[t - 13] if t >= 13 else lag1
    lag52 = y[t - 52] if t >= 52 else lag1
    rm4 = float(np.mean(y[max(0, t - 4) : t])) if t else 0.0
    rm13 = float(np.mean(y[max(0, t - 13) : t])) if t else 0.0
    w = int(wow[t]) if t < len(wow) else 1
    ang = 2 * math.pi * w / 52.0
    return np.array(
        [lag1, lag2, lag4, lag13, lag52, rm4, rm13, math.sin(ang), math.cos(ang), math.log1p(lag1), math.log1p(rm4)],
        dtype=float,
    )


FEAT_NAMES = [
    "lag1",
    "lag2",
    "lag4",
    "lag13",
    "lag52",
    "rm4",
    "rm13",
    "sinw",
    "cosw",
    "log_lag1",
    "log_rm4",
]


def build_panel(series_map, weeks, train_n, min_train_obs=8):
    """series_map: id -> np.array length T. Returns X, y, ids, times, wow, ymat, id_list."""
    T = len(weeks)
    wow = np.array([w for _, w in weeks], dtype=int)
    ids = sorted(series_map)
    X_rows, y_rows, id_rows, t_rows = [], [], [], []
    ymat = np.zeros((len(ids), T), dtype=float)
    for i, sid in enumerate(ids):
        y = series_map[sid]
        if y.shape[0] != T:
            raise ValueError("length mismatch")
        ymat[i] = y
        nz = np.count_nonzero(y[:train_n])
        if nz < min_train_obs:
            continue
        for t in range(1, train_n):
            X_rows.append(features_at(y, t, wow))
            y_rows.append(y[t])
            id_rows.append(i)
            t_rows.append(t)
    if not X_rows:
        return None
    return {
        "X": np.vstack(X_rows),
        "y": np.asarray(y_rows, dtype=float),
        "id_idx": np.asarray(id_rows, dtype=int),
        "t": np.asarray(t_rows, dtype=int),
        "ids": ids,
        "ymat": ymat,
        "wow": wow,
        "T": T,
        "train_n": train_n,
    }


def fit_ridge_lgb(panel, lgb_quantile=None):
    X, y = panel["X"], panel["y"]
    ridge = Ridge(alpha=1.0)
    ridge.fit(X, y)
    if lgb_quantile is None:
        model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.2,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            verbosity=-1,
            n_jobs=4,
        )
    else:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=lgb_quantile,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            verbosity=-1,
            n_jobs=4,
        )
    model.fit(X, np.clip(y, 0, None))
    return ridge, model


def predict_one(model, y, t, wow, clip=True):
    x = features_at(y, t, wow).reshape(1, -1)
    p = float(model.predict(x)[0])
    return max(0.0, p) if clip else p


def rolling_one_step(series_map, weeks, train_n, ridge, lgbm, ids_keep=None):
    """Return dict model -> {id: (actual[test], pred[test])}."""
    T = len(weeks)
    wow = np.array([w for _, w in weeks], dtype=int)
    test_idx = list(range(train_n, T))
    out = {m: {} for m in ["seasonal_naive", "moving_avg_4wk", "croston_tsb", "ridge", "lightgbm"]}
    ids = ids_keep if ids_keep is not None else list(series_map)
    for sid in ids:
        y = series_map[sid]
        a = y[train_n:]
        sn, ma, tsb, rd, lg = [], [], [], [], []
        for t in test_idx:
            sn.append(seasonal_naive_value(y, t))
            ma.append(ma4_value(y, t))
            tsb.append(float(tsb_forecast(y[:t], h=1)[0]))
            rd.append(predict_one(ridge, y, t, wow))
            lg.append(predict_one(lgbm, y, t, wow))
        out["seasonal_naive"][sid] = (a, np.array(sn))
        out["moving_avg_4wk"][sid] = (a, np.array(ma))
        out["croston_tsb"][sid] = (a, np.array(tsb))
        out["ridge"][sid] = (a, np.array(rd))
        out["lightgbm"][sid] = (a, np.array(lg))
    return out, test_idx


def recursive_from_origin(series_map, weeks, origin, h, ridge, lgbm, hw_ids=None):
    """Forecast h steps from origin using only y[:origin] (no future leakage)."""
    wow = np.array([w for _, w in weeks], dtype=int)
    hw_ids = set(hw_ids or [])
    result = {}
    for sid, y in series_map.items():
        actual = y[origin : origin + h]
        hist = y[:origin].astype(float).copy()
        tsb_path = tsb_forecast(hist, h=h)
        hw_path = holt_winters_forecast(hist, h) if sid in hw_ids else None
        sn, ma, rd, lg = [], [], [], []
        work_r = hist.copy()
        work_l = hist.copy()
        work_ma = hist.copy()
        for k in range(h):
            t = origin + k
            if t >= 52:
                sn.append(max(0.0, float(y[t - 52])))
            else:
                sn.append(float(np.mean(hist[-4:])) if hist.size else 0.0)
            ma.append(float(np.mean(work_ma[-4:])) if work_ma.size else 0.0)
            work_ma = np.append(work_ma, ma[-1])
            rd.append(predict_one(ridge, work_r, t, wow))
            work_r = np.append(work_r, rd[-1])
            lg.append(predict_one(lgbm, work_l, t, wow))
            work_l = np.append(work_l, lg[-1])
        pred = {
            "seasonal_naive": np.array(sn, dtype=float),
            "moving_avg_4wk": np.array(ma, dtype=float),
            "croston_tsb": np.asarray(tsb_path, dtype=float),
            "ridge": np.array(rd, dtype=float),
            "lightgbm": np.array(lg, dtype=float),
        }
        if hw_path is not None:
            pred["holt_winters"] = np.asarray(hw_path, dtype=float)
        result[sid] = {"actual": actual, "pred": pred}
    return result


def pooled_wape(pred_map):
    """pred_map id -> (actual, pred)."""
    a = np.concatenate([v[0] for v in pred_map.values()]) if pred_map else np.array([])
    p = np.concatenate([v[1] for v in pred_map.values()]) if pred_map else np.array([])
    return wape(a, p), mae(a, p), int(a.size)


def load_or_build():
    if CACHE.exists():
        log(f"Loading cache {CACHE}")
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    log("Building weekly panels from CSVs 2021-2024")
    weeks = iso_weeks_2021_2024()
    wix = {yw: i for i, yw in enumerate(weeks)}
    train_n = sum(1 for y, w in weeks if y <= 2023)
    log(f"Weeks={len(weeks)} train_n={train_n} first={weeks[0]} last={weeks[-1]}")

    item_b = np.zeros(0)  # placeholder
    item_week = defaultdict(float)
    cat_week = defaultdict(float)
    store_week = defaultdict(float)
    state_week = defaultdict(float)
    si_week = defaultdict(float)
    item_desc = {}
    item_cat = {}
    item_tot_train = Counter()
    store_name = {}
    cat_names = set()

    for year in YEARS:
        seen = set()
        paths = files_for(year)
        log(f"Year {year} files={len(paths)}")
        for path in paths:
            n_keep = n_dup = 0
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                r = csv.reader(f)
                hdr = next(r)
                i = {n: k for k, n in enumerate(hdr)}
                for row in r:
                    inv = row[i["invoice_id"]]
                    if inv in seen:
                        n_dup += 1
                        continue
                    seen.add(inv)
                    n_keep += 1
                    ds = row[i["ordered_on"]]
                    try:
                        dt = date.fromisoformat(ds)
                    except Exception:
                        continue
                    yy, ww, _ = dt.isocalendar()
                    if (yy, ww) not in wix:
                        continue
                    wi = wix[(yy, ww)]
                    try:
                        b = float(row[i["sales_bottles"]] or 0)
                    except Exception:
                        b = 0.0
                    it = row[i["item_no"]]
                    st = row[i["store_no"]]
                    cat = row[i["category_name"]].strip() or "(missing)"
                    item_week[(it, wi)] += b
                    cat_week[(cat, wi)] += b
                    store_week[(st, wi)] += b
                    state_week[wi] += b
                    si_week[(st, it, wi)] += b
                    item_desc[it] = row[i["im_desc"]]
                    item_cat[it] = cat
                    store_name[st] = row[i["store_name"]]
                    cat_names.add(cat)
                    if yy <= 2023:
                        item_tot_train[it] += b
            log(f"  {os.path.basename(path)} keep={n_keep} dup={n_dup}")
        del seen

    T = len(weeks)

    def densify(keys, getter):
        m = {}
        for k in keys:
            y = np.zeros(T, dtype=float)
            getter(k, y)
            np.maximum(y, 0, out=y)
            m[k] = y
        return m

    items = sorted(item_desc)
    cats = sorted(cat_names)
    stores = sorted(store_name)

    item_series = {}
    for it in items:
        y = np.zeros(T, dtype=float)
        # gather
        item_series[it] = y
    for (it, wi), v in item_week.items():
        item_series[it][wi] += v
    for y in item_series.values():
        np.maximum(y, 0, out=y)

    cat_series = {c: np.zeros(T, dtype=float) for c in cats}
    for (c, wi), v in cat_week.items():
        cat_series[c][wi] += v
    for y in cat_series.values():
        np.maximum(y, 0, out=y)

    store_series = {s: np.zeros(T, dtype=float) for s in stores}
    for (s, wi), v in store_week.items():
        store_series[s][wi] += v
    for y in store_series.values():
        np.maximum(y, 0, out=y)

    state = np.zeros(T, dtype=float)
    for wi, v in state_week.items():
        state[wi] += v
    np.maximum(state, 0, out=state)

    # A-items: 80% of train bottles
    tot = sum(v for v in item_tot_train.values() if v > 0)
    acc = 0.0
    a_items = []
    for it, v in item_tot_train.most_common():
        if v <= 0:
            continue
        a_items.append(it)
        acc += v
        if acc >= 0.8 * tot:
            break
    a_set = set(a_items)
    log(f"A-items={len(a_items)} of {len(items)} covering 80% train bottles")

    # store-item pairs for A-items with >=26 positive train weeks
    pair_weeks = defaultdict(set)
    pair_vol = Counter()
    for (st, it, wi), v in si_week.items():
        if it not in a_set or v <= 0:
            continue
        if wi < train_n:
            pair_weeks[(st, it)].add(wi)
            pair_vol[(st, it)] += v
    pairs = [p for p, ws in pair_weeks.items() if len(ws) >= 26]
    pairs.sort(key=lambda p: -pair_vol[p])
    if len(pairs) > 25000:
        pairs = pairs[:25000]
    log(f"Store-item A pairs with >=26 train weeks: {len(pairs)}")

    si_series = {}
    for st, it in pairs:
        y = np.zeros(T, dtype=float)
        si_series[(st, it)] = y
    for (st, it, wi), v in si_week.items():
        key = (st, it)
        if key in si_series:
            si_series[key][wi] += v
    for y in si_series.values():
        np.maximum(y, 0, out=y)

    data = {
        "weeks": weeks,
        "train_n": train_n,
        "item_series": item_series,
        "cat_series": cat_series,
        "store_series": store_series,
        "state": state,
        "si_series": si_series,
        "item_desc": item_desc,
        "item_cat": item_cat,
        "store_name": store_name,
        "a_items": a_items,
        "item_tot_train": dict(item_tot_train),
    }
    OUT.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(data, f, protocol=4)
    log(f"Wrote cache {CACHE} bytes={CACHE.stat().st_size}")
    return data


def score_rolling(name, rolling, models):
    rows = []
    for m in models:
        wp, ma, n = pooled_wape(rolling[m])
        rows.append({"forecast": name, "model": m, "horizon": "Next week (updated each week in 2024)", "wape": wp, "mae": ma, "n": n})
    return rows


def path_totals(rec_result, h, models):
    """Sum of first h steps across series."""
    out = {}
    for m in models:
        acts, preds = [], []
        for sid, pack in rec_result.items():
            if m not in pack["pred"]:
                continue
            a = pack["actual"][:h]
            p = pack["pred"][m][:h]
            if a.size != h:
                continue
            acts.append(a)
            preds.append(p)
        if not acts:
            out[m] = (None, None, 0)
            continue
        A = np.concatenate(acts)
        P = np.concatenate(preds)
        out[m] = (wape(A, P), mae(A, P), int(A.size))
    return out


def fmt_num(x):
    if x is None:
        return "—"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:,.1f}"


def fmt_pct(x):
    if x is None:
        return "—"
    return f"{x:.1f}%"


def main():
    OUT.mkdir(exist_ok=True)
    data = load_or_build()
    weeks = data["weeks"]
    train_n = data["train_n"]
    T = len(weeks)
    log(f"Panel T={T} train_n={train_n} items={len(data['item_series'])} cats={len(data['cat_series'])} stores={len(data['store_series'])} si={len(data['si_series'])}")

    state_map = {"IOWA": data["state"]}

    # Fit pooled models
    log("Fitting item-level Ridge + LightGBM")
    item_panel = build_panel(data["item_series"], weeks, train_n, min_train_obs=8)
    item_ridge, item_lgb = fit_ridge_lgb(item_panel)
    _, item_lgb_p90 = fit_ridge_lgb(item_panel, lgb_quantile=0.9)
    log("Fitting category-level models")
    cat_panel = build_panel(data["cat_series"], weeks, train_n, min_train_obs=8)
    cat_ridge, cat_lgb = fit_ridge_lgb(cat_panel)
    log("Fitting store-level models")
    store_panel = build_panel(data["store_series"], weeks, train_n, min_train_obs=8)
    store_ridge, store_lgb = fit_ridge_lgb(store_panel)
    log("Fitting state-level models")
    state_panel = build_panel(state_map, weeks, train_n, min_train_obs=8)
    state_ridge, state_lgb = fit_ridge_lgb(state_panel)
    log("Fitting store-item models")
    si_panel = build_panel(data["si_series"], weeks, train_n, min_train_obs=8)
    si_ridge, si_lgb = fit_ridge_lgb(si_panel)

    models_core = ["seasonal_naive", "moving_avg_4wk", "croston_tsb", "ridge", "lightgbm"]

    log("Rolling 1-week backtest: state")
    state_roll, test_idx = rolling_one_step(state_map, weeks, train_n, state_ridge, state_lgb)
    log("Rolling 1-week backtest: category")
    cat_roll, _ = rolling_one_step(data["cat_series"], weeks, train_n, cat_ridge, cat_lgb)
    log("Rolling 1-week backtest: item")
    item_roll, _ = rolling_one_step(data["item_series"], weeks, train_n, item_ridge, item_lgb)
    log("Rolling 1-week backtest: store")
    store_roll, _ = rolling_one_step(data["store_series"], weeks, train_n, store_ridge, store_lgb)
    log("Rolling 1-week backtest: store-item A")
    si_roll, _ = rolling_one_step(data["si_series"], weeks, train_n, si_ridge, si_lgb)

    scores = []
    scores += score_rolling("All Iowa bottles", state_roll, models_core)
    scores += score_rolling("Bottles by category", cat_roll, models_core)
    scores += score_rolling("Bottles by item (every product)", item_roll, models_core)
    scores += score_rolling("Bottles by store (store total)", store_roll, models_core)
    scores += score_rolling("Bottles by store and A-item", si_roll, models_core)

    # P90 coverage on items, 1-week
    log("Item P90 coverage")
    wow = np.array([w for _, w in weeks], dtype=int)
    p90_hits = p90_n = 0
    p90_actual = []
    p90_pred = []
    for sid, y in data["item_series"].items():
        for t in range(train_n, T):
            p = predict_one(item_lgb_p90, y, t, wow)
            a = y[t]
            p90_actual.append(a)
            p90_pred.append(p)
            p90_n += 1
            if a <= p:
                p90_hits += 1
    p90_rate = 100.0 * p90_hits / p90_n if p90_n else None
    p90_wape = wape(p90_actual, p90_pred)

    # Recursive from end of 2023
    origin = train_n
    h52 = T - train_n
    log(f"Recursive forecasts from end of 2023, h={h52}")
    # Holt-Winters only on state + categories (not 9k items)
    log("  state recursive + Holt-Winters")
    state_rec = recursive_from_origin(state_map, weeks, origin, h52, state_ridge, state_lgb, hw_ids={"IOWA"})
    log("  category recursive + Holt-Winters")
    cat_rec = recursive_from_origin(data["cat_series"], weeks, origin, h52, cat_ridge, cat_lgb, hw_ids=set(data["cat_series"]))
    log("  item recursive (no HW)")
    item_rec = recursive_from_origin(data["item_series"], weeks, origin, h52, item_ridge, item_lgb, hw_ids=set())
    log("  store recursive (no HW)")
    store_rec = recursive_from_origin(data["store_series"], weeks, origin, h52, store_ridge, store_lgb, hw_ids=set())

    def add_horizon_scores(label, rec, hs, extra_models=None):
        ms = models_core[:]
        if extra_models:
            ms = ms + extra_models
        names = {4: "Next 4 weeks (from end of 2023)", 13: "Next 13 weeks (from end of 2023)", 52: "Next 52 weeks / all of 2024 (from end of 2023)"}
        for h in hs:
            # use min(h, available)
            hh = min(h, h52)
            tot = path_totals(rec, hh, [m for m in ms if any(m in rec[s]["pred"] for s in rec)])
            horizon_name = names.get(h, f"Next {h} weeks")
            if h == 52:
                horizon_name = names[52]
            for m, (wp, ma, n) in tot.items():
                scores.append({"forecast": label, "model": m, "horizon": horizon_name, "wape": wp, "mae": ma, "n": n})

    add_horizon_scores("All Iowa bottles", state_rec, [4, 13, 52], extra_models=["holt_winters"])
    add_horizon_scores("Bottles by category", cat_rec, [4, 13, 52], extra_models=["holt_winters"])
    add_horizon_scores("Bottles by item (every product)", item_rec, [4, 13, 52])
    add_horizon_scores("Bottles by store (store total)", store_rec, [4])  # 1-week was rolling; 4-week from origin

    # Bottom-up hierarchy: sum item lightgbm vs category actual (1-week rolling)
    log("Hierarchical bottom-up item LightGBM -> category")
    cat_from_items_a = defaultdict(list)
    cat_from_items_p = defaultdict(list)
    # test weeks aligned
    for it, (a, p) in item_roll["lightgbm"].items():
        cat = data["item_cat"].get(it, "(missing)")
        cat_from_items_a[cat].append(a)
        cat_from_items_p[cat].append(p)
    bu_a, bu_p = [], []
    for cat in cat_from_items_a:
        aa = np.sum(np.vstack(cat_from_items_a[cat]), axis=0)
        pp = np.sum(np.vstack(cat_from_items_p[cat]), axis=0)
        bu_a.append(aa)
        bu_p.append(pp)
    bu_wape = wape(np.concatenate(bu_a), np.concatenate(bu_p)) if bu_a else None
    scores.append(
        {
            "forecast": "Bottles by category",
            "model": "lightgbm_items_summed",
            "horizon": "Next week (updated each week in 2024)",
            "wape": bu_wape,
            "mae": mae(np.concatenate(bu_a), np.concatenate(bu_p)) if bu_a else None,
            "n": int(np.concatenate(bu_a).size) if bu_a else 0,
        }
    )

    # ---- Tables for display ----
    test_weeks = [weeks[t] for t in test_idx]
    week_labels = [f"{y}-W{w:02d}" for y, w in test_weeks]

    def state_week_table():
        rows = []
        a = state_roll["lightgbm"]["IOWA"][0]
        for i, lab in enumerate(week_labels):
            row = {"week": lab, "actual": round(float(a[i]))}
            for m in models_core + ["holt_winters"]:
                if m in state_roll:
                    row[m] = round(float(state_roll[m]["IOWA"][1][i]))
                elif m == "holt_winters" and "IOWA" in state_rec:
                    # HW is from origin, aligned to test weeks
                    row[m] = round(float(state_rec["IOWA"]["pred"]["holt_winters"][i]))
            rows.append(row)
        return rows

    state_rows = state_week_table()

    # Category 2024 totals: actual vs each model rolling 1-week summed
    cat_tot_rows = []
    for cat in sorted(data["cat_series"], key=lambda c: -float(np.sum(cat_roll["lightgbm"][c][0]))):
        actual = float(np.sum(cat_roll["lightgbm"][cat][0]))
        row = {"category": cat, "actual": round(actual)}
        for m in models_core:
            pred = float(np.sum(cat_roll[m][cat][1]))
            row[m] = round(pred)
            row[m + "_err"] = round(pred - actual)
        cat_tot_rows.append(row)

    # Top 15 items by 2024 actual bottles, week-by-week would be huge; show 2024 total + a few weeks
    item_2024 = []
    for it, (a, _) in item_roll["lightgbm"].items():
        item_2024.append((float(np.sum(a)), it))
    item_2024.sort(reverse=True)
    top_items = [it for _, it in item_2024[:15]]

    item_tot_rows = []
    for it in top_items:
        actual = float(np.sum(item_roll["lightgbm"][it][0]))
        row = {
            "item": it,
            "name": data["item_desc"].get(it, it),
            "actual": round(actual),
        }
        for m in models_core:
            pred = float(np.sum(item_roll[m][it][1]))
            row[m] = round(pred)
        item_tot_rows.append(row)

    # Week-by-week for top 8 items: actual vs best two models later; store all models
    item_week_detail = []
    for it in top_items[:8]:
        a = item_roll["lightgbm"][it][0]
        for i, lab in enumerate(week_labels):
            row = {
                "item": it,
                "name": data["item_desc"].get(it, it),
                "week": lab,
                "actual": round(float(a[i])),
            }
            for m in models_core:
                row[m] = round(float(item_roll[m][it][1][i]))
            item_week_detail.append(row)

    # Holiday weeks 2024: W48 Thanksgiving, W52 Christmas
    holiday_targets = {(2024, 48): "Thanksgiving week 2024 (W48)", (2024, 52): "Christmas week 2024 (W52)"}
    holiday_rows = []
    for yw, label in holiday_targets.items():
        if yw not in weeks:
            continue
        t = weeks.index(yw)
        ti = t - train_n
        if ti < 0:
            continue
        # state
        hrow = {"holiday": label, "grain": "All Iowa", "name": "All stores combined", "actual": round(float(state_roll["lightgbm"]["IOWA"][0][ti]))}
        for m in models_core:
            hrow[m] = round(float(state_roll[m]["IOWA"][1][ti]))
        hrow["holt_winters"] = round(float(state_rec["IOWA"]["pred"]["holt_winters"][ti]))
        holiday_rows.append(hrow)
        # top 5 categories
        top_cats = sorted(data["cat_series"], key=lambda c: -float(cat_roll["lightgbm"][c][0][ti]))[:5]
        for cat in top_cats:
            r = {"holiday": label, "grain": "Category", "name": cat, "actual": round(float(cat_roll["lightgbm"][cat][0][ti]))}
            for m in models_core:
                r[m] = round(float(cat_roll[m][cat][1][ti]))
            if "holt_winters" in cat_rec[cat]["pred"]:
                r["holt_winters"] = round(float(cat_rec[cat]["pred"]["holt_winters"][ti]))
            holiday_rows.append(r)
        for it in top_items[:5]:
            r = {
                "holiday": label,
                "grain": "Item",
                "name": data["item_desc"].get(it, it),
                "actual": round(float(item_roll["lightgbm"][it][0][ti])),
            }
            for m in models_core:
                r[m] = round(float(item_roll[m][it][1][ti]))
            holiday_rows.append(r)

    # Stores: 2024 totals top 12
    store_2024 = sorted(
        ((float(np.sum(store_roll["lightgbm"][s][0])), s) for s in store_roll["lightgbm"]),
        reverse=True,
    )[:12]
    store_tot_rows = []
    for actual_sum, s in store_2024:
        row = {"store": s, "name": data["store_name"].get(s, s), "actual": round(actual_sum)}
        for m in models_core:
            row[m] = round(float(np.sum(store_roll[m][s][1])))
        store_tot_rows.append(row)

    # Store-item sample: top 12 pairs by 2024 actual
    si_2024 = sorted(
        ((float(np.sum(a)), key) for key, (a, _) in si_roll["lightgbm"].items()),
        reverse=True,
    )[:12]
    si_tot_rows = []
    for actual_sum, (st, it) in si_2024:
        row = {
            "store": data["store_name"].get(st, st),
            "item": data["item_desc"].get(it, it),
            "actual": round(actual_sum),
        }
        for m in models_core:
            row[m] = round(float(np.sum(si_roll[m][(st, it)][1])))
        si_tot_rows.append(row)

    # 4/13/52 week Iowa totals from origin
    def origin_sum_table():
        rows = []
        pack = state_rec["IOWA"]
        for h, lab in [(4, "First 4 weeks of 2024"), (13, "First 13 weeks of 2024"), (52, "All of 2024")]:
            hh = min(h, h52)
            actual = float(np.sum(pack["actual"][:hh]))
            row = {"period": lab, "actual": round(actual)}
            for m, p in pack["pred"].items():
                row[m] = round(float(np.sum(p[:hh])))
            rows.append(row)
        return rows

    iowa_horizon_rows = origin_sum_table()

    # Ranking: average WAPE across comparable 1-week pooled forecasts (the five grains)
    rank_focus = [s for s in scores if s["horizon"].startswith("Next week") and s["model"] in models_core]
    by_model = defaultdict(list)
    for s in rank_focus:
        if s["wape"] is not None:
            by_model[s["model"]].append(s["wape"])
    overall = []
    for m, vals in by_model.items():
        overall.append({"model": m, "avg_wape": float(np.mean(vals)), "n_tests": len(vals)})
    overall.sort(key=lambda r: r["avg_wape"])

    # Best model per forecast+horizon
    best = []
    groups = defaultdict(list)
    for s in scores:
        if s["wape"] is None:
            continue
        groups[(s["forecast"], s["horizon"])].append(s)
    for k, lst in groups.items():
        lst.sort(key=lambda r: r["wape"])
        winner = lst[0]
        best.append({**winner, "field": k[0], "horizon": k[1], "all": lst})

    pretty_model = {
        "seasonal_naive": "Last year's same week",
        "moving_avg_4wk": "Average of last 4 weeks",
        "croston_tsb": "Croston/TSB (slow-seller method)",
        "ridge": "Ridge regression",
        "lightgbm": "LightGBM (gradient boosting)",
        "holt_winters": "Holt-Winters (seasonal smoothing)",
        "lightgbm_items_summed": "LightGBM items added up to category",
    }

    payload = {
        "meta": {
            "train": "2021-2023 weekly bottles",
            "test": "2024 weekly bottles",
            "excluded": "2020 (COVID) and incomplete Sep-Dec 2025",
            "n_items": len(data["item_series"]),
            "n_categories": len(data["cat_series"]),
            "n_stores": len(data["store_series"]),
            "n_store_item_pairs": len(data["si_series"]),
            "n_a_items": len(data["a_items"]),
            "p90_coverage_pct": p90_rate,
            "p90_wape": p90_wape,
            "test_weeks": week_labels,
        },
        "scores": scores,
        "overall_rank": overall,
        "pretty_model": pretty_model,
        "state_weeks": state_rows,
        "iowa_horizons": iowa_horizon_rows,
        "category_2024_totals": cat_tot_rows[:20],
        "category_all": cat_tot_rows,
        "item_2024_totals": item_tot_rows,
        "item_week_detail": item_week_detail,
        "holiday_rows": holiday_rows,
        "store_2024_totals": store_tot_rows,
        "store_item_2024_totals": si_tot_rows,
        "best": [
            {
                "forecast": b["forecast"],
                "horizon": b["horizon"],
                "model": b["model"],
                "wape": b["wape"],
            }
            for b in best
        ],
    }

    OUT.mkdir(exist_ok=True)
    with open(OUT / "results.json", "w") as f:
        json.dump(payload, f)
    # CSVs
    def write_csv(name, rows, fieldnames=None):
        if not rows:
            return
        fn = fieldnames or list(rows[0].keys())
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    write_csv("state_week_forecast_vs_actual.csv", state_rows)
    write_csv("iowa_horizon_totals.csv", iowa_horizon_rows)
    write_csv("category_2024_totals_forecast_vs_actual.csv", cat_tot_rows)
    write_csv("top_items_2024_totals_forecast_vs_actual.csv", item_tot_rows)
    write_csv("top_items_weekly_forecast_vs_actual.csv", item_week_detail)
    write_csv("holiday_weeks_forecast_vs_actual.csv", holiday_rows)
    write_csv("top_stores_2024_totals_forecast_vs_actual.csv", store_tot_rows)
    write_csv("store_item_2024_totals_forecast_vs_actual.csv", si_tot_rows)
    write_csv("model_scores.csv", scores)

    # full item 2024 totals
    all_item_rows = []
    for _, it in item_2024:
        actual = float(np.sum(item_roll["lightgbm"][it][0]))
        row = {"item": it, "name": data["item_desc"].get(it, it), "actual": round(actual)}
        for m in models_core:
            row[m] = round(float(np.sum(item_roll[m][it][1])))
        all_item_rows.append(row)
    write_csv("all_items_2024_totals_forecast_vs_actual.csv", all_item_rows)

    log(f"Wrote results to {OUT}")
    print("OVERALL_RANK", json.dumps(overall, indent=2))
    print("BEST", json.dumps(payload["best"], indent=2))
    print("IOWA_HORIZONS", json.dumps(iowa_horizon_rows, indent=2))
    print("P90", p90_rate, p90_wape)


if __name__ == "__main__":
    main()
