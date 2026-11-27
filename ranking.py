"""
Rank pitchers by pitch quality (default: splitters) using a shrunk whiff rate.

Why shrinkage: a pitcher with 100 swings and one with 600 swings are not equally
trustworthy. Each pitcher's observed whiff rate is pulled toward a prior in
proportion to how few swings they have:

    estimate = (swings * actual + k * prior) / (swings + k)

Two priors are tested:
    "type average"  - the league whiff rate for that pitch type
    "stuff grade"   - the XGBoost model's out-of-fold prediction from pitch shape

The backtest uses 2024-25 to predict 2026 across ALL pitch types (so there is
enough data to judge), picks the best prior and k by Spearman rank correlation,
then applies it to all seasons to rank the chosen pitch.

Needs build_whiff_model.py in the same folder (it reuses its functions).

Usage:
    python rank_splitters.py
    python rank_splitters.py --pitch FS --min-swings 150
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

from new_model import (
    OTHER, SEED, TEST_SEASONS, TRAIN_SEASONS, XGB_PARAMS,
    build_swing_frame, demean_within_type, load_seasons, out_of_fold,
    pick_features, unit_table,
)

K_GRID = [0, 25, 50, 100, 200, 400, 800, 1600]


def shrink(swings, actual, prior, k):
    return (swings * actual + k * prior) / (swings + k)


def spearman(a, b):
    return pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method="spearman")


def backtest(train, test, feats, best_n, min_swings, min_past_swings):
    """Pick the prior and k that best predict next-season whiff rate."""
    print("\nBacktest: building out-of-fold stuff grades for 2024-25...")
    train = train.copy()
    train["stuff"] = out_of_fold(train, feats, best_n)

    past = (unit_table(train, "stuff")
            .rename(columns={"stuff": "past_stuff", "actual": "past_actual", "swings": "past_swings"})
            .drop(columns="name"))
    past = past[past["past_swings"] >= min_past_swings]
    fut = unit_table(test, "whiff").drop(columns="stuff")
    fut = fut[fut["swings"] >= min_swings]
    df = fut.merge(past, on=["pitcher", "pitch_type"], how="inner")

    league = train.groupby("pitch_type", observed=True)["whiff"].mean()
    df["type_avg"] = df["pitch_type"].map(league).astype(float)
    print(f"{len(df)} pitcher-pitches with >= {min_past_swings} swings in 2024-25 "
          f"and >= {min_swings} in 2026")

    # --- grid over prior and k -------------------------------------------------
    rows = []
    for prior_name, col in [("type average", "type_avg"), ("stuff grade", "past_stuff")]:
        for k in K_GRID:
            t = df.assign(est=shrink(df["past_swings"], df["past_actual"], df[col], k))
            t = demean_within_type(t, ["est", "actual"])
            rows.append((prior_name, k, spearman(t["est_dm"], t["actual_dm"])))
    res = pd.DataFrame(rows, columns=["prior", "k", "rho"])
    table = res.pivot(index="k", columns="prior", values="rho")

    print("\n--- Spearman rank correlation with 2026 whiff rate (within pitch type) ---")
    print("k = how many swings' worth of weight the prior gets (k = 0 is the raw whiff rate)\n")
    print(table.round(3).to_string())

    best = res.dropna().sort_values("rho", ascending=False).iloc[0]
    raw_rho = float(res[(res["k"] == 0)]["rho"].iloc[0])
    if int(best["k"]) == max(K_GRID):
        print("\nNote: the best k is at the top of the grid, so the ranking is leaning almost "
              "entirely on the prior. Consider adding larger values to K_GRID.")
    print(f"\nRaw whiff rate:   rho = {raw_rho:.3f}")
    print(f"Best estimator:   prior = {best['prior']}, k = {int(best['k'])}, rho = {best['rho']:.3f}")

    # --- splitter-only sanity check (small sample, so only a sanity check) -------
    best_col = "type_avg" if best["prior"] == "type average" else "past_stuff"
    df["best_est"] = shrink(df["past_swings"], df["past_actual"], df[best_col], int(best["k"]))
    for pt in ["FS"]:
        g = df[df["pitch_type"] == pt]
        if len(g) >= 12:
            print(f"\n{pt} only (n = {len(g)}): raw rho = {spearman(g['past_actual'], g['actual']):+.3f}, "
                  f"best estimator rho = {spearman(g['best_est'], g['actual']):+.3f}")
            top = g.nlargest(10, "best_est")["actual"].mean() * 100
            raw_top = g.nlargest(10, "past_actual")["actual"].mean() * 100
            print(f"  2026 whiff% of the 10 highest-ranked: best estimator {top:.1f}%, "
                  f"raw whiff rate {raw_top:.1f}%, all {pt} {g['actual'].mean() * 100:.1f}%")
    return best["prior"], int(best["k"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--pitch", default="FS", help="pitch type to rank (default FS = splitter)")
    ap.add_argument("--min-swings", type=int, default=100,
                    help="minimum swings: 2026 for the backtest, all seasons for the final ranking")
    ap.add_argument("--min-past-swings", type=int, default=30,
                    help="minimum 2024-25 swings to enter the backtest")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    # 1. Build swings -------------------------------------------------------------
    print("Building swings...")
    train = build_swing_frame(load_seasons(data_dir, TRAIN_SEASONS), True)
    test = build_swing_frame(load_seasons(data_dir, TEST_SEASONS), True)
    feats = pick_features(train, True)

    # 2. Number of trees from a pitcher-grouped early-stopping fit ------------------
    tr_idx, va_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
                          .split(train, groups=train["pitcher"]))
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    m = xgb.XGBClassifier(**XGB_PARAMS, early_stopping_rounds=50)
    m.fit(tr[feats], tr["whiff"], eval_set=[(va[feats], va["whiff"])], verbose=False)
    best_n = int(m.best_iteration) + 1
    print(f"Trees from early stopping: {best_n}")

    # 3. Backtest picks the prior and k ---------------------------------------------
    prior_name, k = backtest(train, test, feats, best_n, args.min_swings, args.min_past_swings)

    # 4. Final ranking on all seasons ------------------------------------------------
    print("\nBuilding final stuff grades on all seasons (out-of-fold)...")
    all_df = pd.concat([train, test], ignore_index=True)
    all_df["stuff"] = out_of_fold(all_df, feats, best_n)

    units = unit_table(all_df, "stuff")
    units = units[(units["pitch_type"] == args.pitch) & (units["swings"] >= args.min_swings)].copy()
    league = all_df.loc[all_df["pitch_type"] == args.pitch, "whiff"].mean()
    prior = units["stuff"] if prior_name == "stuff grade" else league
    units["estimate"] = shrink(units["swings"], units["actual"], prior, k)

    out = units.sort_values("estimate", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    for c in ["actual", "stuff", "estimate"]:
        out[c] = (out[c].astype(float) * 100).round(1)
    out["vs_avg"] = (out["estimate"] - league * 100).round(1)
    out = out.rename(columns={"actual": "actual_whiff%", "stuff": "stuff%", "estimate": "estimate%"})
    cols = ["rank", "name", "swings", "actual_whiff%", "stuff%", "estimate%", "vs_avg"]
    out[cols].to_csv(out_dir / f"{args.pitch}_rankings.csv", index=False)

    print(f"\n=== {args.pitch} rankings, 2024-26 combined "
          f"(prior = {prior_name}, k = {k}, league whiff% = {league * 100:.1f}) ===")
    print(out[cols].head(25).to_string(index=False))
    print(f"\n{len(out)} pitchers ranked. Saved to {out_dir}/{args.pitch}_rankings.csv")
    print("estimate% = whiff rate per swing after shrinking toward the prior; "
          "vs_avg = percentage points above the league average for this pitch.")


if __name__ == "__main__":
    main()