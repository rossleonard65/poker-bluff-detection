"""
Pipeline 1 XGBoost experiment
-----------------------------

Design:
  - Split once per seed into train_base / val_base / universal full test.
  - For each config, filter train_base and val_base using the same target-domain rules.
  - Match training size across configs within each seed.
  - Train and tune on target-domain train/val.
  - Evaluate on:
      1. target-domain test subset
      2. full universal test set
  - Include leakage guards using preserved original row IDs.
  - Compute harsh and lenient EV metrics.
  - Save row-level test predictions, clean EV curves, average EV curves, and feature importance summaries.
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================

script_dir = Path(__file__).resolve().parent
DATA_PATH = script_dir.parent.parent.parent / "data" / "modelling" / "dynamic_labelled_data_MC1500.parquet"
RESULTS_ROOT = script_dir.parent.parent.parent / "models" / "new_labels" / "clean_version"

# =============================================================================
# CONFIG
# =============================================================================

MINIMUM_HAND_COUNT = 100
TEST_FRACTION = 0.15
VAL_FRACTION_OF_DEV = 0.15 / 0.85
SEEDS = list(range(42, 52))

TARGET = "new_is_bluff"
RANDOM_SAMPLE_WITHIN_CONFIG = True
SAVE_MODELS = False

MIN_POT_ODDS_VALUES = [0.00, 0.05, 0.10, 0.15, 0.20]
MARGINAL_VALUES = [0.00, 0.05, 0.10, 0.12, 0.15, 0.20]

EV_SWEEP_START = 0.50
EV_SWEEP_STOP = 0.95
EV_SWEEP_STEP = 0.01
EV_MIN_SAMPLES = 100

# =============================================================================
# COLUMN GROUPS
# =============================================================================

METADATA_COLS = [
    "source", "source_file", "hand", "table", "stakes",
    "time", "day", "month", "year",
    "hero_id", "villain_id",
    "hero_seat_number", "villain_seat_number",
]
LEAKAGE_COLS = [
    "villain_action_showdown", "hero_action_showdown",
    "pot_at_showdown", "pot_showdown_bb",
    "bet_type",
    "hero_total_hands_won_pct", "villain_total_hands_won_pct",
    "hero_won_sd_pct", "villain_won_sd_pct",
]
RAW_STRING_COLS = [
    "cards_flop", "cards_turn", "cards_river",
    "villain_action_preflop", "villain_action_flop",
    "villain_action_turn", "villain_action_river",
    "hero_action_preflop", "hero_action_flop",
    "hero_action_turn", "hero_action_river",
    "villain_action_preflop_%pot", "villain_action_flop_%pot",
    "villain_action_turn_%pot", "villain_action_river_%pot",
    "hero_action_preflop_%pot", "hero_action_flop_%pot",
    "hero_action_turn_%pot", "hero_action_river_%pot",
    "full_action_preflop", "full_action_flop",
    "full_action_turn", "full_action_river",
    "full_action_preflop_%pot", "full_action_flop_%pot",
    "full_action_turn_%pot", "full_action_river_%pot",
]
REDUNDANT_COLS = [
    "river_bet_amount",
    "pot_at_preflop", "pot_at_flop", "pot_at_turn", "pot_at_river",
    "rule_name", "flop_rule_name", "turn_rule_name",
    "bet_bucket", "player_count",
    "first_action_preflop", "first_action_flop", "first_action_turn",
    "aggressor_preflop", "aggressor_flop", "aggressor_turn", "aggressor_river",
]
DUPLICATED_COLUMNS = ["emhs_rule_id", "flop_emhs_rule_id", "turn_emhs_rule_id"]
UNIMPORTANT_FEATURES = [
    "hero_ante", "villain_ante",
    "hero_is_river_aggressor", "villain_is_river_aggressor",
]
LABEL_RELATED = ["hs", "threshold", "new_is_bluff", "n_streets", "range_size"]
CORRELATED_FEATURES_TO_DROP = [
    "stake_level", "active_player_count_preflop", "flop_flush_possible",
    "villain_avg_bet_%pot",
    "dominant_suit_count_flop", "dominant_suit_count_turn", "dominant_suit_count_river",
    "broadway_count_river", "broadway_count_turn", "river_is_broadway",
]
FLAWED_COLUMNS_BEEN_REPLACED = ["river_bet_bb", "bet_bucket"]

ALL_EXCLUDE = (
    METADATA_COLS + LEAKAGE_COLS + RAW_STRING_COLS + REDUNDANT_COLS
    + DUPLICATED_COLUMNS + UNIMPORTANT_FEATURES + LABEL_RELATED
    + FLAWED_COLUMNS_BEEN_REPLACED
    + ["old_is_bluff", "is_bluff", "__orig_row_id"] + CORRELATED_FEATURES_TO_DROP
)

# =============================================================================
# DATA LOADING / SPLITTING / FILTERING
# =============================================================================

def load_and_filter(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)

    if "__orig_row_id" in df.columns:
        raise ValueError("Input data already contains reserved column '__orig_row_id'.")
    df["__orig_row_id"] = np.arange(len(df))

    df = df[
        (df["hero_total_hands"] >= MINIMUM_HAND_COUNT) &
        (df["villain_total_hands"] >= MINIMUM_HAND_COUNT) &
        (df[TARGET].notna())
    ].reset_index(drop=True)

    print(f"Loaded {len(df):,} rows after hand-count and label filters")
    return df


def save_row_ids(path: Path, df: pd.DataFrame):
    np.save(path, df["__orig_row_id"].values.astype(np.int64))


def split_for_seed(df: pd.DataFrame, seed: int):
    idx_all = np.arange(len(df))

    idx_dev, idx_test = train_test_split(
        idx_all,
        test_size=TEST_FRACTION,
        stratify=df[TARGET].values,
        random_state=seed,
    )

    df_dev = df.iloc[idx_dev].reset_index(drop=True)
    df_test = df.iloc[idx_test].reset_index(drop=True)

    idx_dev_all = np.arange(len(df_dev))
    idx_train_base, idx_val_base = train_test_split(
        idx_dev_all,
        test_size=VAL_FRACTION_OF_DEV,
        stratify=df_dev[TARGET].values,
        random_state=seed,
    )

    df_train_base = df_dev.iloc[idx_train_base].reset_index(drop=True)
    df_val_base = df_dev.iloc[idx_val_base].reset_index(drop=True)

    return df_train_base, df_val_base, df_test, idx_dev, idx_test, idx_train_base, idx_val_base


def apply_pot_odds_filter(df: pd.DataFrame, min_pot_odds: float) -> pd.DataFrame:
    if min_pot_odds > 0.0:
        df = df[df["threshold"] >= min_pot_odds]
    return df.reset_index(drop=True)


def apply_marginal_filter(df: pd.DataFrame, marginal: float) -> pd.DataFrame:
    if marginal <= 0.0:
        return df.reset_index(drop=True)
    hardcoded_certain = (df["hs"] <= 0.30) | (df["hs"] >= 0.60)
    marginal_ok = (df["hs"] - df["threshold"]).abs() >= marginal
    return df[hardcoded_certain | marginal_ok].reset_index(drop=True)


def apply_config_filters(df: pd.DataFrame, min_pot_odds: float, marginal: float) -> pd.DataFrame:
    df = apply_pot_odds_filter(df, min_pot_odds)
    df = apply_marginal_filter(df, marginal)
    return df.reset_index(drop=True)


def select_features(df: pd.DataFrame):
    cols_to_drop = [c for c in ALL_EXCLUDE if c in df.columns] + [TARGET]
    X = df.drop(columns=cols_to_drop)
    y = df[TARGET]
    return X, y


def sample_fixed_n(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n > len(df):
        raise ValueError(f"Cannot sample {n:,} rows from dataframe of length {len(df):,}")
    if RANDOM_SAMPLE_WITHIN_CONFIG:
        return df.sample(n=n, random_state=seed).reset_index(drop=True)
    return df.iloc[:n].reset_index(drop=True)


def assert_no_leakage(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test_full: pd.DataFrame, context: str) -> None:
    required = "__orig_row_id"
    for name, df in [("train", df_train), ("val", df_val), ("test_full", df_test_full)]:
        if required not in df.columns:
            raise ValueError(f"{context}: {name} dataframe is missing {required}")

    train_ids = set(df_train[required].values)
    val_ids = set(df_val[required].values)
    test_ids = set(df_test_full[required].values)

    train_val_overlap = train_ids & val_ids
    train_test_overlap = train_ids & test_ids
    val_test_overlap = val_ids & test_ids

    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED in {context}: "
            f"train-val={len(train_val_overlap):,}, "
            f"train-test={len(train_test_overlap):,}, "
            f"val-test={len(val_test_overlap):,}"
        )

# =============================================================================
# MODEL TRAINING
# =============================================================================

def train_model(X_train, y_train, X_val, y_val, seed: int):
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def find_optimal_threshold(y_val, y_prob) -> float:
    thresholds = np.arange(0.30, 0.80, 0.01)
    f1s = [
        f1_score(y_val, (y_prob >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    return float(thresholds[np.argmax(f1s)])

# =============================================================================
# EV METRICS
# =============================================================================

def _ev_harsh(call: np.ndarray, y: np.ndarray, bet: np.ndarray, pot: np.ndarray) -> np.ndarray:
    ev = np.zeros(len(y))
    ev[call & (y == 1)] = pot[call & (y == 1)] + bet[call & (y == 1)]
    ev[call & (y == 0)] = -bet[call & (y == 0)]
    ev[~call & (y == 1)] = -pot[~call & (y == 1)] - bet[~call & (y == 1)]
    return ev


def _ev_lenient(call: np.ndarray, y: np.ndarray, bet: np.ndarray, pot: np.ndarray) -> np.ndarray:
    ev = np.zeros(len(y))
    ev[call & (y == 1)] = pot[call & (y == 1)] + bet[call & (y == 1)]
    ev[call & (y == 0)] = -bet[call & (y == 0)]
    return ev


def compute_ev_metrics(probs: np.ndarray, y: np.ndarray, bet: np.ndarray, pot: np.ndarray) -> dict:
    n = len(y)

    call_default = probs >= 0.5
    harsh_default = _ev_harsh(call_default, y, bet, pot)
    lenient_default = _ev_lenient(call_default, y, bet, pot)

    sweep_t, sweep_cov, sweep_h, sweep_l = [], [], [], []

    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue

        y_c = y[mask]
        bet_c = bet[mask]
        pot_c = pot[mask]
        p_c = probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)

        ev_h = _ev_harsh(call_c, y_c, bet_c, pot_c)
        ev_l = _ev_lenient(call_c, y_c, bet_c, pot_c)

        sweep_t.append(float(t))
        sweep_cov.append(float(mask.mean() * 100))
        sweep_h.append(float((ev_h.sum() / n_c) * 100))
        sweep_l.append(float((ev_l.sum() / n_c) * 100))

    def best(vals):
        if not vals:
            return -1e18, 0.5
        idx = int(np.argmax(vals))
        return vals[idx], sweep_t[idx]

    def breakeven(vals):
        prev = None
        for t, cov, val in zip(sweep_t, sweep_cov, vals):
            if prev is not None and prev < 0 <= val:
                return round(t, 3), round(cov, 2)
            prev = val
        return None, None

    best_h, best_h_t = best(sweep_h)
    best_l, best_l_t = best(sweep_l)

    h_be_t, h_be_cov = breakeven(sweep_h)
    l_be_t, l_be_cov = breakeven(sweep_l)

    return {
        "harsh_bb100_default": round((harsh_default.sum() / n) * 100, 4),
        "lenient_bb100_default": round((lenient_default.sum() / n) * 100, 4),
        "harsh_bb100_best": round(best_h, 4),
        "lenient_bb100_best": round(best_l, 4),
        "harsh_best_threshold": round(best_h_t, 3),
        "lenient_best_threshold": round(best_l_t, 3),
        "harsh_breakeven_threshold": h_be_t,
        "lenient_breakeven_threshold": l_be_t,
        "harsh_breakeven_coverage": h_be_cov,
        "lenient_breakeven_coverage": l_be_cov,
        "harsh_bb100_peak_conf": round(sweep_h[-1], 4) if sweep_h else None,
        "lenient_bb100_peak_conf": round(sweep_l[-1], 4) if sweep_l else None,
    }

# =============================================================================
# METRICS / PLOTS
# =============================================================================

def _metric_prefix(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def compute_metrics_from_probs(y_prob, y_test, opt_threshold, bet, pot) -> dict:
    y_test = np.asarray(y_test).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    y_pred_opt = (y_prob >= opt_threshold).astype(int)

    auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else np.nan

    report_default = classification_report(
        y_test,
        y_pred,
        target_names=["Value", "Bluff"],
        output_dict=True,
        zero_division=0,
    )
    report_tuned = classification_report(
        y_test,
        y_pred_opt,
        target_names=["Value", "Bluff"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "auc": round(float(auc), 4) if pd.notna(auc) else np.nan,
        "f1_default": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "f1_tuned": round(f1_score(y_test, y_pred_opt, zero_division=0), 4),
        "opt_threshold": round(opt_threshold, 3),
        "n_test": len(y_test),
        "bluff_pct_test": round(float((y_test == 1).mean()), 4),
        "precision_bluff_default": round(report_default["Bluff"]["precision"], 4),
        "recall_bluff_default": round(report_default["Bluff"]["recall"], 4),
        "precision_bluff_tuned": round(report_tuned["Bluff"]["precision"], 4),
        "recall_bluff_tuned": round(report_tuned["Bluff"]["recall"], 4),
    }
    metrics.update(
        compute_ev_metrics(
            probs=y_prob,
            y=y_test,
            bet=np.asarray(bet, dtype=float),
            pot=np.asarray(pot, dtype=float),
        )
    )
    return metrics


def compute_ev_curve_frame(probs, y_test, river_bet_bb, river_pot_bb, policy_name: str) -> pd.DataFrame:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y_test).astype(int)
    bet = np.asarray(river_bet_bb, dtype=float)
    pot = np.asarray(river_pot_bb, dtype=float)

    rows = []
    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue

        y_c = y[mask]
        bet_c = bet[mask]
        pot_c = pot[mask]
        p_c = probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)

        ev_h = _ev_harsh(call_c, y_c, bet_c, pot_c)
        ev_l = _ev_lenient(call_c, y_c, bet_c, pot_c)

        rows.append({
            "policy": policy_name,
            "threshold": round(float(t), 3),
            "coverage_pct": float(mask.mean() * 100),
            "n_retained": int(n_c),
            "harsh_bb100": float((ev_h.sum() / n_c) * 100),
            "lenient_bb100": float((ev_l.sum() / n_c) * 100),
        })

    return pd.DataFrame(rows)


def save_ev_curves_from_probs(
    probs,
    y_test,
    river_bet_bb,
    river_pot_bb,
    save_dir: Path,
    split_name: str,
    filename_prefix: str,
):
    """
    Save three clean model-only EV curves:
      - harsh only
      - lenient only
      - harsh + lenient combined
    """
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y_test).astype(int)
    bet = np.asarray(river_bet_bb, dtype=float)
    pot = np.asarray(river_pot_bb, dtype=float)

    coverages = []
    harsh_bb100s = []
    lenient_bb100s = []
    thrs = []

    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue

        y_c = y[mask]
        bet_c = bet[mask]
        pot_c = pot[mask]
        p_c = probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)

        ev_h = _ev_harsh(call_c, y_c, bet_c, pot_c)
        ev_l = _ev_lenient(call_c, y_c, bet_c, pot_c)

        coverages.append(mask.mean() * 100)
        harsh_bb100s.append((ev_h.sum() / n_c) * 100)
        lenient_bb100s.append((ev_l.sum() / n_c) * 100)
        thrs.append(t)

    if not coverages:
        return

    coverages = np.array(coverages)
    harsh_bb100s = np.array(harsh_bb100s)
    lenient_bb100s = np.array(lenient_bb100s)
    thrs = np.array(thrs)

    order = np.argsort(coverages)
    coverages = coverages[order]
    harsh_bb100s = harsh_bb100s[order]
    lenient_bb100s = lenient_bb100s[order]
    thrs = thrs[order]

    def plot_single(series, label, filename, color):
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(
            coverages,
            series,
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=label,
            color=color,
        )
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

        for i in range(0, len(thrs), 3):
            ax.text(
                coverages[i],
                series[i],
                f"{thrs[i]:.2f}",
                fontsize=7,
                ha="center",
                va="bottom",
                color=color,
                alpha=0.8,
            )

        ax.set_xlabel("Coverage (% of test hands retained by confidence filter)")
        ax.set_ylabel("BB / 100")
        ax.set_title(f"{label}\n{split_name}")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
        plt.tight_layout()
        plt.savefig(save_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    plot_single(
        harsh_bb100s,
        "Harsh EV (fold-bluff penalised)",
        f"{filename_prefix}_ev_vs_coverage_harsh.png",
        "tab:red",
    )
    plot_single(
        lenient_bb100s,
        "Lenient EV (folds neutral)",
        f"{filename_prefix}_ev_vs_coverage_lenient.png",
        "tab:blue",
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        coverages,
        harsh_bb100s,
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="Harsh EV (fold-bluff penalised)",
        color="tab:red",
    )
    ax.plot(
        coverages,
        lenient_bb100s,
        marker="s",
        markersize=4,
        linewidth=1.8,
        label="Lenient EV (folds neutral)",
        color="tab:blue",
    )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    for i in range(0, len(thrs), 3):
        ax.text(
            coverages[i],
            harsh_bb100s[i],
            f"{thrs[i]:.2f}",
            fontsize=7,
            ha="center",
            va="bottom",
            color="tab:red",
            alpha=0.8,
        )

    ax.set_xlabel("Coverage (% of test hands retained by confidence filter)")
    ax.set_ylabel("BB / 100")
    ax.set_title(f"EV vs. Coverage\n{split_name}")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(save_dir / f"{filename_prefix}_ev_vs_coverage_combined.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_average_ev_curve(summary_curve_df: pd.DataFrame, save_path: Path, title: str):
    if summary_curve_df.empty:
        return

    df_policy = summary_curve_df[summary_curve_df["policy"] == "model"].copy()
    if df_policy.empty:
        return
    df_policy = df_policy.sort_values("coverage_pct_mean")

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        df_policy["coverage_pct_mean"],
        df_policy["harsh_bb100_mean"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="Harsh EV mean",
        color="tab:red",
    )
    ax.plot(
        df_policy["coverage_pct_mean"],
        df_policy["lenient_bb100_mean"],
        marker="s",
        markersize=4,
        linewidth=1.8,
        linestyle="--",
        label="Lenient EV mean",
        color="tab:blue",
    )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Mean coverage (% retained by confidence filter)")
    ax.set_ylabel("Mean BB / 100 across seeds")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_test_predictions(save_path: Path, df_test_meta: pd.DataFrame, y_true, y_prob, opt_threshold: float, domain: str):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    useful_cols = [
        "__orig_row_id",
        "threshold",
        "hs",
        "pot_river_bb",
        "river_effective_bet_amount_bb",
    ]

    out = pd.DataFrame(index=np.arange(len(y_true)))
    for col in useful_cols:
        if col in df_test_meta.columns:
            out[col] = df_test_meta[col].values

    out["domain"] = domain
    out["true_label"] = y_true
    out["model_prob_bluff"] = y_prob
    out["model_pred_default_0.5"] = (y_prob >= 0.5).astype(int)
    out["model_pred_tuned"] = (y_prob >= opt_threshold).astype(int)
    out["correct_default"] = (out["model_pred_default_0.5"].values == y_true).astype(int)
    out["correct_tuned"] = (out["model_pred_tuned"].values == y_true).astype(int)
    out["confidence_margin"] = np.abs(y_prob - 0.5)
    out.to_csv(save_path, index=False)


def save_feature_importance_csv(model, X_train: pd.DataFrame, save_dir: Path, seed: int, config: str) -> pd.DataFrame:
    booster = model.get_booster()
    feature_names = X_train.columns.tolist()
    rows = []
    for importance_type in ["weight", "gain"]:
        raw = booster.get_score(importance_type=importance_type)
        for feature in feature_names:
            rows.append({
                "seed": seed,
                "config": config,
                "importance_type": importance_type,
                "feature": feature,
                "score": float(raw.get(feature, 0.0)),
            })
    df_imp = pd.DataFrame(rows)
    df_imp.to_csv(save_dir / "feature_importance.csv", index=False)
    return df_imp

# =============================================================================
# SUMMARY HELPERS
# =============================================================================

def build_grid() -> list[dict]:
    return [
        {"name": f"pot_{pot:.2f}__marg_{marg:.2f}", "min_pot_odds": pot, "marginal": marg}
        for pot in MIN_POT_ODDS_VALUES
        for marg in MARGINAL_VALUES
    ]


def flatten_summary_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = ["_".join([str(x) for x in col if str(x) != ""]).strip("_") for col in out.columns]
    return out.reset_index()


def add_mean_std_columns(summary: pd.DataFrame, metric_names: list[str]) -> pd.DataFrame:
    pretty = pd.DataFrame(index=summary.index)
    for metric in metric_names:
        mean_col = (metric, "mean")
        std_col = (metric, "std")
        if mean_col in summary.columns and std_col in summary.columns:
            pretty[f"{metric}_mean_std"] = summary.apply(
                lambda r: f"{r[mean_col]:.4f} ± {r[std_col]:.4f}" if pd.notna(r[std_col]) else f"{r[mean_col]:.4f} ± NA",
                axis=1,
            )
    return pretty.reset_index()

# =============================================================================
# MAIN
# =============================================================================

def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("Loading data")
    print("=" * 80)
    df_full = load_and_filter(DATA_PATH)
    configs = build_grid()

    all_results = []
    all_ev_curves = []
    all_feature_importances = []

    all_df_columns = df_full.columns.tolist()
    with open(RESULTS_ROOT / "all_df_columns.json", "w", encoding="utf-8") as f:
        json.dump(all_df_columns, f, indent=4)
    with open(RESULTS_ROOT / "model_features.json", "w", encoding="utf-8") as f:
        json.dump([c for c in all_df_columns if c not in ALL_EXCLUDE], f, indent=4)
    with open(RESULTS_ROOT / "removed_features.json", "w", encoding="utf-8") as f:
        json.dump([c for c in ALL_EXCLUDE if c in all_df_columns], f, indent=4)

    for seed in SEEDS:
        print("\n" + "=" * 80)
        print(f"Seed {seed}")
        print("=" * 80)

        seed_root = RESULTS_ROOT / f"seed_{seed}"
        split_dir = seed_root / "split_indices"
        split_dir.mkdir(parents=True, exist_ok=True)

        (
            df_train_base,
            df_val_base,
            df_test_full,
            idx_dev,
            idx_test,
            idx_train_base,
            idx_val_base,
        ) = split_for_seed(df_full, seed)

        
        split_dir = seed_root / "split_indices"
        split_dir.mkdir(parents=True, exist_ok=True)

        save_row_ids(split_dir / "train_base_orig_row_ids.npy", df_train_base)
        save_row_ids(split_dir / "val_base_orig_row_ids.npy", df_val_base)
        save_row_ids(split_dir / "test_full_orig_row_ids.npy", df_test_full)
        
        
        print(f"Train base: {len(df_train_base):,}")
        print(f"Val base:   {len(df_val_base):,}")
        print(f"Full test:  {len(df_test_full):,} | bluff rate: {df_test_full[TARGET].mean():.1%}")

        assert_no_leakage(df_train_base, df_val_base, df_test_full, context=f"seed {seed} base split")

        candidate_train_pools = {}
        candidate_val_pools = {}
        candidate_test_target_pools = {}
        train_sizes = []

        for cfg in configs:
            name = cfg["name"]
            pot = cfg["min_pot_odds"]
            marg = cfg["marginal"]

            df_train_cfg = apply_config_filters(df_train_base, pot, marg)
            df_val_cfg = apply_config_filters(df_val_base, pot, marg)
            df_test_target_cfg = apply_config_filters(df_test_full, pot, marg)

            if len(df_train_cfg) < 500:
                raise ValueError(f"Config {name} has too few training rows: {len(df_train_cfg):,}")
            if len(df_val_cfg) < 100:
                raise ValueError(f"Config {name} has too few validation rows: {len(df_val_cfg):,}")
            if len(df_test_target_cfg) < EV_MIN_SAMPLES:
                raise ValueError(f"Config {name} has too few target-domain test rows: {len(df_test_target_cfg):,}")

            candidate_train_pools[name] = df_train_cfg
            candidate_val_pools[name] = df_val_cfg
            candidate_test_target_pools[name] = df_test_target_cfg
            train_sizes.append(len(df_train_cfg))

        shared_n = min(train_sizes)
        print(f"Matched training size for all configs in seed {seed}: {shared_n:,}")

        X_test_full_raw, y_test_full = select_features(df_test_full)
        bet_test_full = df_test_full["river_effective_bet_amount_bb"].values
        pot_test_full = df_test_full["pot_river_bb"].values

        for cfg_idx, cfg in enumerate(configs, 1):
            name = cfg["name"]
            pot = cfg["min_pot_odds"]
            marg = cfg["marginal"]
            out_dir = seed_root / name
            out_dir.mkdir(parents=True, exist_ok=True)

            print(f"[{cfg_idx:>2}/{len(configs)}] {name}")

            df_train = sample_fixed_n(candidate_train_pools[name], shared_n, seed)
            df_val = candidate_val_pools[name]
            df_test_target = candidate_test_target_pools[name]

            save_row_ids(out_dir / "train_orig_row_ids.npy", df_train)
            save_row_ids(out_dir / "val_orig_row_ids.npy", df_val)
            save_row_ids(out_dir / "test_target_orig_row_ids.npy", df_test_target)
            save_row_ids(out_dir / "test_full_orig_row_ids.npy", df_test_full)

            assert_no_leakage(df_train, df_val, df_test_full, context=f"seed {seed}, config {name}")

            X_train, y_train = select_features(df_train)
            X_val, y_val = select_features(df_val)
            X_test_target_raw, y_test_target = select_features(df_test_target)

            train_cols = X_train.columns.tolist()
            X_val = X_val.reindex(columns=train_cols, fill_value=0)
            X_test_target = X_test_target_raw.reindex(columns=train_cols, fill_value=0)
            X_test_full = X_test_full_raw.reindex(columns=train_cols, fill_value=0)

            model = train_model(X_train, y_train.values, X_val, y_val.values, seed)
            y_prob_val = model.predict_proba(X_val)[:, 1]
            opt_threshold = find_optimal_threshold(y_val.values, y_prob_val)

            target_bet = df_test_target["river_effective_bet_amount_bb"].values
            target_pot = df_test_target["pot_river_bb"].values
            target_model_probs = model.predict_proba(X_test_target)[:, 1]
            full_model_probs = model.predict_proba(X_test_full)[:, 1]

            target_metrics = compute_metrics_from_probs(
                target_model_probs,
                y_test_target.values,
                opt_threshold,
                target_bet,
                target_pot,
            )
            full_metrics = compute_metrics_from_probs(
                full_model_probs,
                y_test_full.values,
                opt_threshold,
                bet_test_full,
                pot_test_full,
            )

            metrics = {
                "seed": seed,
                "config": name,
                "min_pot_odds": pot,
                "marginal": marg,
                "n_train": len(df_train),
                "n_train_pool_before_matching": len(candidate_train_pools[name]),
                "n_val": len(df_val),
                "n_test_target": len(df_test_target),
                "n_test_full": len(df_test_full),
                "train_bluff_pct": round(float(y_train.mean()), 4),
                "val_bluff_pct": round(float(y_val.mean()), 4),
                "target_test_bluff_pct": round(float(y_test_target.mean()), 4),
                "full_test_bluff_pct": round(float(y_test_full.mean()), 4),
                "best_iteration": int(model.best_iteration),
                "opt_threshold_from_target_val": round(opt_threshold, 3),
            }
            metrics.update(_metric_prefix(target_metrics, "target_model"))
            metrics.update(_metric_prefix(full_metrics, "full_model"))

            save_test_predictions(
                out_dir / "test_predictions_target.csv",
                df_test_target.reset_index(drop=True),
                y_test_target.values,
                target_model_probs,
                opt_threshold,
                "target",
            )
            save_test_predictions(
                out_dir / "test_predictions_full.csv",
                df_test_full.reset_index(drop=True),
                y_test_full.values,
                full_model_probs,
                opt_threshold,
                "full",
            )

            df_imp = save_feature_importance_csv(model, X_train, out_dir, seed, name)
            all_feature_importances.append(df_imp)

            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=4)

            with open(out_dir / "split_summary.txt", "w", encoding="utf-8") as f:
                f.write(f"Config                         : {name}\n")
                f.write(f"Seed                           : {seed}\n")
                f.write(f"Min pot odds                   : {pot:.2f}\n")
                f.write(f"Marginal window                : {marg:.2f}\n\n")
                f.write("Experimental design\n")
                f.write("  Train set                    : filtered target-domain train_base, matched size\n")
                f.write("  Validation set               : filtered target-domain val_base\n")
                f.write("  Primary test                 : filtered target-domain subset of universal full test\n")
                f.write("  Secondary test               : complete universal full test\n\n")
                f.write("Counts\n")
                f.write(f"  Train pool before matching   : {len(candidate_train_pools[name]):,}\n")
                f.write(f"  Train after matching         : {len(df_train):,}\n")
                f.write(f"  Validation target-domain     : {len(df_val):,}\n")
                f.write(f"  Test target-domain           : {len(df_test_target):,}\n")
                f.write(f"  Test full                    : {len(df_test_full):,}\n\n")
                f.write("Metrics\n")
                for k, v in metrics.items():
                    f.write(f"{k:<44}: {v}\n")

            target_curve = pd.concat([
                compute_ev_curve_frame(target_model_probs, y_test_target.values, target_bet, target_pot, "model"),
            ], ignore_index=True)
            target_curve["seed"] = seed
            target_curve["config"] = name
            target_curve["domain"] = "target"
            target_curve.to_csv(out_dir / "ev_curve_target.csv", index=False)
            all_ev_curves.append(target_curve)

            full_curve = pd.concat([
                compute_ev_curve_frame(full_model_probs, y_test_full.values, bet_test_full, pot_test_full, "model"),
            ], ignore_index=True)
            full_curve["seed"] = seed
            full_curve["config"] = name
            full_curve["domain"] = "full"
            full_curve.to_csv(out_dir / "ev_curve_full.csv", index=False)
            all_ev_curves.append(full_curve)

            save_ev_curves_from_probs(
                probs=target_model_probs,
                y_test=y_test_target.values,
                river_bet_bb=target_bet,
                river_pot_bb=target_pot,
                save_dir=out_dir,
                split_name=f"Target-domain — {name} — seed {seed}",
                filename_prefix="target",
            )
            save_ev_curves_from_probs(
                probs=full_model_probs,
                y_test=y_test_full.values,
                river_bet_bb=bet_test_full,
                river_pot_bb=pot_test_full,
                save_dir=out_dir,
                split_name=f"Full-domain — {name} — seed {seed}",
                filename_prefix="full",
            )

            if SAVE_MODELS:
                joblib.dump(model, out_dir / "model.joblib")

            all_results.append(metrics)

            print(
                f"    TARGET: AUC={metrics['target_model_auc']:.4f} "
                f"F1={metrics['target_model_f1_tuned']:.4f} "
                f"H={metrics['target_model_harsh_bb100_default']:+.2f} "
                f"L={metrics['target_model_lenient_bb100_default']:+.2f} "
                f"n={metrics['n_test_target']:,}"
            )
            print(
                f"    FULL:   AUC={metrics['full_model_auc']:.4f} "
                f"F1={metrics['full_model_f1_tuned']:.4f} "
                f"H={metrics['full_model_harsh_bb100_default']:+.2f} "
                f"L={metrics['full_model_lenient_bb100_default']:+.2f} "
                f"n={metrics['n_test_full']:,}"
            )

    df_results = pd.DataFrame(all_results)
    all_runs_path = RESULTS_ROOT / "all_runs.csv"
    df_results.to_csv(all_runs_path, index=False)
    print(f"\nAll runs saved to: {all_runs_path}")

    summary_metrics = [
        c for c in df_results.columns
        if c not in ["seed", "config", "min_pot_odds", "marginal"]
        and pd.api.types.is_numeric_dtype(df_results[c])
    ]
    summary = (
        df_results
        .groupby(["config", "min_pot_odds", "marginal"])[summary_metrics]
        .agg(["mean", "std"])
        .sort_values(("target_model_lenient_bb100_default", "mean"), ascending=False)
    )

    summary_path = RESULTS_ROOT / "summary_by_config.csv"
    flatten_summary_columns(summary).to_csv(summary_path, index=False)
    print(f"Summary saved to: {summary_path}")

    pretty_metrics = [
        "target_model_auc", "target_model_f1_tuned",
        "target_model_harsh_bb100_default", "target_model_lenient_bb100_default",
        "full_model_auc", "full_model_f1_tuned",
        "full_model_harsh_bb100_default", "full_model_lenient_bb100_default",
        "n_train", "n_val", "n_test_target", "n_test_full",
    ]
    pretty_path = RESULTS_ROOT / "summary_by_config_pretty.csv"
    add_mean_std_columns(summary, pretty_metrics).to_csv(pretty_path, index=False)
    print(f"Pretty summary saved to: {pretty_path}")

    if all_feature_importances:
        df_importance = pd.concat(all_feature_importances, ignore_index=True)
        df_importance.to_csv(RESULTS_ROOT / "feature_importance_all_models.csv", index=False)

        imp_summary = (
            df_importance
            .groupby(["config", "importance_type", "feature"])["score"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(["config", "importance_type", "mean"], ascending=[True, True, False])
        )
        imp_summary.to_csv(RESULTS_ROOT / "feature_importance_summary_by_config.csv", index=False)

        imp_overall = (
            df_importance
            .groupby(["importance_type", "feature"])["score"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(["importance_type", "mean"], ascending=[True, False])
        )
        imp_overall.to_csv(RESULTS_ROOT / "feature_importance_summary_overall.csv", index=False)
        print("Feature importance summaries saved.")

    if all_ev_curves:
        df_curves = pd.concat(all_ev_curves, ignore_index=True)
        df_curves.to_csv(RESULTS_ROOT / "ev_curves_all.csv", index=False)

        curve_summary = (
            df_curves
            .groupby(["config", "domain", "policy", "threshold"])
            .agg(
                coverage_pct_mean=("coverage_pct", "mean"),
                coverage_pct_std=("coverage_pct", "std"),
                harsh_bb100_mean=("harsh_bb100", "mean"),
                harsh_bb100_std=("harsh_bb100", "std"),
                lenient_bb100_mean=("lenient_bb100", "mean"),
                lenient_bb100_std=("lenient_bb100", "std"),
                n_retained_mean=("n_retained", "mean"),
                n_seeds=("seed", "nunique"),
            )
            .reset_index()
        )
        curve_summary.to_csv(RESULTS_ROOT / "ev_curve_summary_by_config.csv", index=False)

        avg_curve_dir = RESULTS_ROOT / "avg_ev_curves"
        avg_curve_dir.mkdir(exist_ok=True)

        for config, df_cfg in curve_summary.groupby("config"):
            safe_config = config.replace(".", "p")
            for domain, df_cd in df_cfg.groupby("domain"):
                save_average_ev_curve(
                    df_cd,
                    avg_curve_dir / f"avg_ev_curve__{safe_config}__{domain}.png",
                    f"Average EV Curve Across Seeds — {config} — {domain}",
                )

        print(f"EV curve summaries and average plots saved under: {RESULTS_ROOT}")

    print("\nTop configurations by target-domain lenient EV default threshold:")
    top = flatten_summary_columns(summary).head(10)
    display_cols = [
        "config", "min_pot_odds", "marginal",
        "target_model_auc_mean", "target_model_f1_tuned_mean",
        "target_model_harsh_bb100_default_mean", "target_model_lenient_bb100_default_mean",
        "full_model_auc_mean", "full_model_lenient_bb100_default_mean",
    ]
    print(top[[c for c in display_cols if c in top.columns]].to_string(index=False))
    print("\nDone.")


if __name__ == "__main__":
    main()
