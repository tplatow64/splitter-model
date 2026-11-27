"""
Whiff-rate "stuff" model, all pitch types.

Trains an XGBoost classifier on every swing from 2024-25 to predict whether the
swing misses (swinging strike), using only the pitch's characteristics (no
location, no count). Pitch type and batter/pitcher handedness matchup are
included as context. The model's average predicted whiff probability for a
pitcher's pitch type is their "stuff" grade for that pitch.

Evaluated on 2026 with a year-over-year test: does the 2024-25 stuff grade
predict 2026 whiff rate better than 2024-25 actual whiff rate does?

Reads the parquet files created by the fetch script:
    data/statcast_2024.parquet, data/statcast_2025.parquet, data/statcast_2026.parquet

Usage:
    python build_whiff_model.py
    python build_whiff_model.py --min-swings 75 --no-release-pos
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
TRAIN_SEASONS = [2024, 2025]
TEST_SEASONS = [2026]
FASTBALL_TYPES = ["FF", "SI"]        # each pitcher's fastball baseline
SEED = 42

PITCH_TYPES = ["FF", "SI", "FC", "SL", "ST", "SV", "CU", "KC", "CS",
               "CH", "FS", "FO", "KN", "EP", "SC"]
OTHER = "OTH"                         # anything not listed above

# Outcomes. Bunts are excluded from swings. Edit WHIFF_DESCS if you want a
# different definition (e.g. drop "foul_tip").
WHIFF_DESCS = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
SWING_DESCS = WHIFF_DESCS | {"foul"}   # plus anything starting with hit_into_play

READ_COLS = [
    "pitcher", "player_name", "game_type", "pitch_type", "p_throws", "stand",
    "description", "release_speed", "release_spin_rate", "spin_axis",
    "pfx_x", "pfx_z", "release_pos_x", "release_pos_z", "release_extension",
    "arm_angle",
]

BASE_FEATURES = [
    "release_speed", "release_spin_rate", "spin_axis", "ivb", "hb",
    "release_x", "release_pos_z", "release_extension",
    "velo_diff", "ivb_diff", "hb_diff", "same_hand", "pitch_type",
]

XGB_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=50,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    enable_categorical=True,
    random_state=SEED,
    n_jobs=-1,
)


# ----------------------------------------------------------------------------
# Loading and feature building
# ----------------------------------------------------------------------------
def load_seasons(data_dir: Path, seasons: list[int]) -> pd.DataFrame:
    frames = []
    for year in seasons:
        path = data_dir / f"statcast_{year}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the fetch script first.")
        file_cols = set(pq.ParquetFile(path).schema.names)
        df = pd.read_parquet(path, columns=[c for c in READ_COLS if c in file_cols])
        df["season"] = year
        frames.append(df)
        print(f"Loaded {len(df):>9,} rows from {path.name}")
    return pd.concat(frames, ignore_index=True)


def build_swing_frame(raw: pd.DataFrame, use_release_pos: bool) -> pd.DataFrame:
    """One row per swing, with stuff features and a whiff target."""
    df = raw[raw["game_type"] == "R"].copy() if "game_type" in raw.columns else raw.copy()
    df = df.dropna(subset=["pitch_type", "release_speed", "pfx_x", "pfx_z", "p_throws"])

    # Mirror everything horizontal so lefties and righties are comparable.
    # Raw pfx_x / release_pos_x are negative on the arm side for RHP, positive for LHP.
    right = df["p_throws"] == "R"
    df["ivb"] = df["pfx_z"] * 12
    df["hb"] = np.where(right, -df["pfx_x"], df["pfx_x"]) * 12
    df["release_x"] = np.where(right, -df["release_pos_x"], df["release_pos_x"])
    df["spin_axis"] = np.where(right, df["spin_axis"], 360 - df["spin_axis"])

    # Pitcher's fastball profile per season (baseline for the "gap" features)
    fb = (
        df[df["pitch_type"].isin(FASTBALL_TYPES)]
        .groupby(["pitcher", "season"])
        .agg(fb_velo=("release_speed", "mean"), fb_ivb=("ivb", "mean"),
             fb_hb=("hb", "mean"), fb_n=("release_speed", "size"))
        .reset_index()
    )
    fb = fb[fb["fb_n"] >= 50].drop(columns="fb_n")
    n_before = df["pitcher"].nunique()
    df = df.merge(fb, on=["pitcher", "season"], how="inner")
    print(f"  Dropped {n_before - df['pitcher'].nunique()} pitcher(s) with no fastball baseline")
    df["velo_diff"] = df["fb_velo"] - df["release_speed"]
    df["ivb_diff"] = df["fb_ivb"] - df["ivb"]
    df["hb_diff"] = df["fb_hb"] - df["hb"]

    # Context: same-handed matchups whiff differently
    df["same_hand"] = (df["stand"] == df["p_throws"]).astype(int)

    # Pitch type as a fixed categorical so train and test agree
    pt = df["pitch_type"].where(df["pitch_type"].isin(PITCH_TYPES), OTHER)
    df["pitch_type"] = pd.Categorical(pt, categories=PITCH_TYPES + [OTHER])

    # Outcomes
    desc = df["description"].fillna("")
    is_swing = desc.isin(SWING_DESCS) | desc.str.startswith("hit_into_play")
    df = df[is_swing].copy()
    df["whiff"] = df["description"].isin(WHIFF_DESCS).astype(int)

    if not use_release_pos:
        df = df.drop(columns=["release_x", "release_pos_z"])
    return df.reset_index(drop=True)


def pick_features(df: pd.DataFrame, use_release_pos: bool) -> list[str]:
    feats = [f for f in BASE_FEATURES if f in df.columns]
    if "arm_angle" in df.columns and df["arm_angle"].notna().mean() > 0.8:
        feats.append("arm_angle")
    else:
        print("arm_angle missing or mostly null; leaving it out.")
    if not use_release_pos:
        print("Release point features removed (--no-release-pos).")
    return feats


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def unit_table(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """One row per pitcher x pitch type: mean predicted vs actual whiff rate."""
    t = (
        df.groupby(["pitcher", "pitch_type"], observed=True)
        .agg(name=("player_name", "first"), stuff=(pred_col, "mean"),
             actual=("whiff", "mean"), swings=("whiff", "size"))
        .reset_index()
    )
    return t[t["pitch_type"] != OTHER]


def demean_within_type(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Subtract each pitch type's average. Without this, correlations mostly
    just reflect that sliders whiff more than sinkers."""
    t = t.copy()
    for c in cols:
        t[c + "_dm"] = t[c] - t.groupby("pitch_type", observed=True)[c].transform("mean")
    return t


def corr_ci(x, y, n_boot=1000, seed=0):
    """Correlation with a bootstrap 95% interval (resampling pitchers)."""
    x, y = np.asarray(x), np.asarray(y)
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return r, lo, hi


def fmt(r, lo, hi):
    return f"r = {r:+.3f}  (95% CI {lo:+.2f} to {hi:+.2f})"


def out_of_fold(train, feats, n_estimators, n_splits=5):
    """Predictions for training swings from models that never saw that pitcher."""
    params = {**XGB_PARAMS, "n_estimators": n_estimators}
    oof = np.zeros(len(train))
    for tr_idx, va_idx in GroupKFold(n_splits=n_splits).split(train, groups=train["pitcher"]):
        m = xgb.XGBClassifier(**params)
        m.fit(train.iloc[tr_idx][feats], train.iloc[tr_idx]["whiff"], verbose=False)
        oof[va_idx] = m.predict_proba(train.iloc[va_idx][feats])[:, 1]
    return oof


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--min-swings", type=int, default=100,
                    help="minimum swings per pitcher/pitch type for evaluation")
    ap.add_argument("--no-release-pos", action="store_true",
                    help="drop release_x / release_pos_z (guards against the model "
                         "recognizing individual pitchers)")
    args = ap.parse_args()
    use_rel = not args.no_release_pos

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    # 1. Load and build ------------------------------------------------------
    print("Building training swings...")
    train = build_swing_frame(load_seasons(data_dir, TRAIN_SEASONS), use_rel)
    print("Building test swings...")
    test = build_swing_frame(load_seasons(data_dir, TEST_SEASONS), use_rel)
    feats = pick_features(train, use_rel)
    print(f"\nTrain swings: {len(train):,} ({train['pitcher'].nunique()} pitchers)")
    print(f"Test swings:  {len(test):,} ({test['pitcher'].nunique()} pitchers)")
    print(f"Whiff rate  train: {train['whiff'].mean():.3f}   test: {test['whiff'].mean():.3f}")
    print("Features:", feats)

    # 2. Pitcher-grouped validation split for early stopping -------------------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(gss.split(train, groups=train["pitcher"]))
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]

    model = xgb.XGBClassifier(**XGB_PARAMS, early_stopping_rounds=50)
    model.fit(tr[feats], tr["whiff"], eval_set=[(va[feats], va["whiff"])], verbose=100)
    best_n = int(model.best_iteration) + 1
    print(f"\nBest iteration: {best_n}")

    # 3. Swing-level evaluation on 2026 ----------------------------------------
    test["stuff"] = model.predict_proba(test[feats])[:, 1]
    type_rate = train.groupby("pitch_type", observed=True)["whiff"].mean()
    p_global = np.full(len(test), train["whiff"].mean())
    p_type = test["pitch_type"].map(type_rate).astype(float).fillna(train["whiff"].mean()).values
    print("\n--- Swing-level (2026) ---")
    print(f"{'':28s}{'log loss':>10s}{'AUC':>8s}")
    print(f"{'League-average whiff rate':28s}{log_loss(test['whiff'], p_global):>10.4f}{0.5:>8.3f}")
    print(f"{'Pitch-type average only':28s}{log_loss(test['whiff'], p_type):>10.4f}"
          f"{roc_auc_score(test['whiff'], p_type):>8.3f}")
    print(f"{'Model':28s}{log_loss(test['whiff'], test['stuff']):>10.4f}"
          f"{roc_auc_score(test['whiff'], test['stuff']):>8.3f}")
    print("(The model should beat 'pitch-type average only'; if not, shape adds nothing.)")

    # 4. Pitcher x pitch-type evaluation on 2026 ---------------------------------
    board = unit_table(test, "stuff")
    board = board[board["swings"] >= args.min_swings]
    board = demean_within_type(board, ["stuff", "actual"])
    print(f"\n--- 2026 grade vs 2026 results, within pitch type "
          f"(swings >= {args.min_swings}, {len(board)} pitcher-pitches) ---")
    if len(board) >= 10:
        print("All pitch types pooled:", fmt(*corr_ci(board["stuff_dm"], board["actual_dm"])))
        for pt, g in board.groupby("pitch_type", observed=True):
            if len(g) >= 15:
                print(f"  {pt:>3s} (n={len(g):>3d}): r = {g['stuff'].corr(g['actual']):+.3f}")

    # 5. The key test: does the old stuff grade beat old results? ----------------
    train["stuff"] = out_of_fold(train, feats, best_n)
    past = unit_table(train, "stuff").rename(
        columns={"stuff": "past_stuff", "actual": "past_actual", "swings": "past_swings"})
    past = past[past["past_swings"] >= args.min_swings].drop(columns="name")
    both = board[["pitcher", "pitch_type", "name", "actual", "swings"]].merge(
        past, on=["pitcher", "pitch_type"], how="inner")
    both = demean_within_type(both, ["actual", "past_stuff", "past_actual"])
    print(f"\n--- Predicting 2026 whiff rate from 2024-25 (n = {len(both)} pitcher-pitches) ---")
    if len(both) >= 10:
        z = lambda s: (s - s.mean()) / s.std()
        both["blend_dm"] = z(both["past_stuff_dm"]) + z(both["past_actual_dm"])
        y = both["actual_dm"]
        print("2024-25 stuff grade   ->", fmt(*corr_ci(both["past_stuff_dm"], y)))
        print("2024-25 actual whiff  ->", fmt(*corr_ci(both["past_actual_dm"], y)))
        print("Blend of the two      ->", fmt(*corr_ci(both["blend_dm"], y)))
        fs = both[both["pitch_type"] == "FS"]
        if len(fs) >= 10:
            print(f"\nSplitters only (n = {len(fs)}):")
            print(f"  stuff grade  -> r = {fs['past_stuff'].corr(fs['actual']):+.3f}")
            print(f"  actual whiff -> r = {fs['past_actual'].corr(fs['actual']):+.3f}")
        print("\nIf stuff beats actual, the model captures quality that results hide. "
              "If the blend beats both, the two carry different information.")
    else:
        print("Not enough overlapping pitcher-pitches; try a lower --min-swings.")

    # 6. Outputs -----------------------------------------------------------------
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("\n--- Feature importance (gain) ---")
    print(imp.round(2).to_string())

    out = board.rename(columns={"stuff_dm": "stuff_vs_type_avg", "actual_dm": "actual_vs_type_avg"})
    out = out.sort_values("stuff_vs_type_avg", ascending=False)
    out.to_csv(out_dir / "whiff_leaderboard_2026.csv", index=False)
    model.save_model(out_dir / "whiff_stuff_model.json")

    spl = out[out["pitch_type"] == "FS"]
    if len(spl):
        print("\nTop 15 splitters by stuff grade (2026), whiff % per swing:")
        show = spl.head(15)[["name", "swings", "stuff", "actual"]].copy()
        show[["stuff", "actual"]] = (show[["stuff", "actual"]].astype(float) * 100).round(1)
        print(show.rename(columns={"stuff": "stuff%", "actual": "actual%"}).to_string(index=False))
    print(f"\nSaved leaderboard and model to {out_dir}/")


if __name__ == "__main__":
    main()