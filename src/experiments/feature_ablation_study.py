import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

script_dir = Path(__file__).resolve().parent
DATA_PATH = script_dir.parent.parent.parent / "data" / "modelling" / "dynamic_labelled_data_MC1500.parquet"
RESULTS_ROOT = script_dir.parent.parent.parent / "models" / "new_labels" / "ablation_pipeline1_multiseed_V2"

MINIMUM_HAND_COUNT = 100
TARGET = "new_is_bluff"

# Use the selected configuration from the filtering sensitivity analysis.
SELECTED_MIN_POT_ODDS = 0.10
SELECTED_MARGINAL = 0.10

TEST_FRACTION = 0.15
VAL_FRACTION_OF_DEV = 0.15 / 0.85
SEEDS = list(range(42, 52))

EV_SWEEP_START = 0.50
EV_SWEEP_STOP = 0.95
EV_SWEEP_STEP = 0.01
EV_MIN_SAMPLES = 100

BET_COL = "river_effective_bet_amount_bb"
POT_COL = "pot_river_bb"
SAVE_PREDICTIONS = True

# =============================================================================
# FEATURE GROUPS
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
    "river_bet_amount_amount_bb",
]
FLAWED_COLUMNS_BEEN_REPLACED = ["river_bet_bb", "bet_bucket"]

BASE_EXCLUDE = (
    METADATA_COLS + LEAKAGE_COLS + RAW_STRING_COLS + REDUNDANT_COLS
    + DUPLICATED_COLUMNS + UNIMPORTANT_FEATURES + LABEL_RELATED
    + FLAWED_COLUMNS_BEEN_REPLACED
    + ["old_is_bluff", "is_bluff", "__orig_row_id"] + CORRELATED_FEATURES_TO_DROP
)

PLAYER_FEATURES = [
    "hero_VPIP", "hero_PFR", "hero_AF", "hero_wtsd_pct",
    "hero_limp_pct", "hero_bb_defend_pct", "hero_fold_to_steal",
    "hero_cbet_flop_pct", "hero_cbet_turn_pct", "hero_cbet_river_pct",
    "hero_fold_to_cbet_flop_pct", "hero_fold_to_cbet_turn_pct",
    "hero_3bet_pct", "hero_4bet_pct", "hero_steal_pct",
    "hero_check_raise_flop_pct", "hero_donk_bet_flop_pct",
    "hero_starting_stack_bb", "hero_total_hands",
    "villain_VPIP", "villain_PFR", "villain_AF", "villain_wtsd_pct",
    "villain_limp_pct", "villain_bb_defend_pct", "villain_fold_to_steal",
    "villain_cbet_flop_pct", "villain_cbet_turn_pct", "villain_cbet_river_pct",
    "villain_fold_to_cbet_flop_pct", "villain_fold_to_cbet_turn_pct",
    "villain_3bet_pct", "villain_4bet_pct", "villain_steal_pct",
    "villain_check_raise_flop_pct", "villain_donk_bet_flop_pct",
    "villain_starting_stack_bb", "villain_total_hands",
]

BOARD_FEATURES = [
    "river_board_strength", "turn_board_strength", "flop_board_strength",
    "flop_to_turn_change", "turn_to_river_change",
    "turn_flush_possible", "river_flush_possible", "flop_flush_draw",
    "flop_paired", "turn_paired", "river_paired", "board_trips",
    "flop_connectedness",
    "straight_possible_flop", "straight_possible_turn", "straight_possible_river",
    "broadway_count_flop", "river_card_rank",
    "river_completes_flush", "river_completes_straight",
]

ACTION_FEATURES = [
    "river_all_in", "villain_river_bet_%pot",
    "first_action_preflop_numeric", "first_action_flop_numeric", "first_action_turn_numeric",
    "check_raise_flop", "check_raise_turn",
    "villain_is_preflop_aggressor", "hero_is_preflop_aggressor",
    "villain_is_flop_aggressor", "hero_is_flop_aggressor",
    "villain_is_turn_aggressor", "hero_is_turn_aggressor",
    "villain_aggression_streak", "villain_total_streets_as_aggressor",
    "villain_flop_bet_%pot", "hero_flop_bet_%pot",
    "villain_turn_bet_%pot", "hero_turn_bet_%pot",
    "villain_bet_size_consistency", "hero_avg_bet_%pot",
]

VARIANTS = [
    (
        "xgb_full",
        "XGBoost — full feature set",
        [],
        "xgb",
    ),
    (
        "lr_full",
        "Logistic Regression — full feature set",
        [],
        "lr",
    ),
    (
        "xgb_no_player",
        "XGBoost — player profiling features removed",
        PLAYER_FEATURES,
        "xgb",
    ),
    (
        "xgb_no_board",
        "XGBoost — board texture features removed",
        BOARD_FEATURES,
        "xgb",
    ),
    (
        "xgb_no_action",
        "XGBoost — action/aggression features removed",
        ACTION_FEATURES,
        "xgb",
    ),
    (
        "xgb_no_board_no_action",
        "XGBoost — board and action features removed",
        BOARD_FEATURES + ACTION_FEATURES,
        "xgb",
    ),
    (
        "xgb_hand_only",
        "XGBoost — player, board, and action groups removed",
        PLAYER_FEATURES + BOARD_FEATURES + ACTION_FEATURES,
        "xgb",
    ),
]

# =============================================================================
# DATA HELPERS
# =============================================================================

def load_base_df(path: Path) -> pd.DataFrame:
    """Load data in the same row-ID style as Pipeline 1."""
    df = pd.read_parquet(path)
    if "__orig_row_id" in df.columns:
        raise ValueError("Input data already contains reserved column '__orig_row_id'.")
    df["__orig_row_id"] = np.arange(len(df), dtype=np.int64)
    df = df[
        (df["hero_total_hands"] >= MINIMUM_HAND_COUNT)
        & (df["villain_total_hands"] >= MINIMUM_HAND_COUNT)
        & (df[TARGET].notna())
    ].reset_index(drop=True)
    return df


def split_for_seed(df: pd.DataFrame, seed: int):
    idx_all = np.arange(len(df))
    idx_dev, idx_test = train_test_split(
        idx_all,
        test_size=TEST_FRACTION,
        stratify=df[TARGET].values,
        random_state=seed,
    )
    df_dev = df.iloc[idx_dev].reset_index(drop=True)
    df_test_full = df.iloc[idx_test].reset_index(drop=True)

    idx_dev_all = np.arange(len(df_dev))
    idx_train_base, idx_val_base = train_test_split(
        idx_dev_all,
        test_size=VAL_FRACTION_OF_DEV,
        stratify=df_dev[TARGET].values,
        random_state=seed,
    )
    df_train_base = df_dev.iloc[idx_train_base].reset_index(drop=True)
    df_val_base = df_dev.iloc[idx_val_base].reset_index(drop=True)
    return df_train_base, df_val_base, df_test_full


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


def apply_selected_filters(df: pd.DataFrame) -> pd.DataFrame:
    df = apply_pot_odds_filter(df, SELECTED_MIN_POT_ODDS)
    df = apply_marginal_filter(df, SELECTED_MARGINAL)
    return df.reset_index(drop=True)


def assert_no_leakage(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test_full: pd.DataFrame, context: str) -> None:
    train_ids = set(df_train["__orig_row_id"].values.tolist())
    val_ids = set(df_val["__orig_row_id"].values.tolist())
    test_ids = set(df_test_full["__orig_row_id"].values.tolist())

    overlaps = {
        "train-val": len(train_ids & val_ids),
        "train-test": len(train_ids & test_ids),
        "val-test": len(val_ids & test_ids),
    }
    bad = {k: v for k, v in overlaps.items() if v > 0}
    if bad:
        raise RuntimeError(f"LEAKAGE DETECTED in {context}: {bad}")


def select_features(df: pd.DataFrame, extra_exclude: list[str]):
    exclude = set(BASE_EXCLUDE + extra_exclude + [TARGET])
    cols = [c for c in df.columns if c not in exclude]
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    y = df[TARGET].astype(int).values
    return X, y


def align_feature_frames(X_train, X_val, X_target, X_full):
    cols = X_train.columns.tolist()
    return (
        X_train.reindex(columns=cols),
        X_val.reindex(columns=cols),
        X_target.reindex(columns=cols),
        X_full.reindex(columns=cols),
        cols,
    )

# =============================================================================
# METRICS / EV
# =============================================================================

def find_optimal_threshold(y_val, y_prob) -> float:
    thresholds = np.arange(0.30, 0.80, 0.01)
    f1s = [f1_score(y_val, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def _ev(call: np.ndarray, y: np.ndarray, bet: np.ndarray, pot: np.ndarray) -> np.ndarray:
    """Fold-neutral EV, reported simply as EV."""
    ev = np.zeros(len(y))
    ev[call & (y == 1)] = pot[call & (y == 1)] + bet[call & (y == 1)]
    ev[call & (y == 0)] = -bet[call & (y == 0)]
    return ev


def compute_ev_metrics(probs, y, bet, pot) -> dict:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y).astype(int)
    bet = np.asarray(bet, dtype=float)
    pot = np.asarray(pot, dtype=float)
    n = len(y)

    call_default = probs >= 0.5
    ev_default = _ev(call_default, y, bet, pot)

    sweep_t, sweep_cov, sweep_ev = [], [], []
    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue
        y_c, bet_c, pot_c, p_c = y[mask], bet[mask], pot[mask], probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)
        ev_val = (_ev(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100
        sweep_t.append(float(t))
        sweep_cov.append(float(mask.mean() * 100))
        sweep_ev.append(float(ev_val))

    if sweep_ev:
        best_idx = int(np.argmax(sweep_ev))
        best_ev = sweep_ev[best_idx]
        best_t = sweep_t[best_idx]
        best_cov = sweep_cov[best_idx]
        peak_conf_ev = sweep_ev[-1]
    else:
        best_ev = -1e18
        best_t = 0.5
        best_cov = None
        peak_conf_ev = None

    breakeven_t, breakeven_cov = None, None
    prev = None
    for t, cov, val in zip(sweep_t, sweep_cov, sweep_ev):
        if prev is not None and prev < 0 <= val:
            breakeven_t = round(t, 3)
            breakeven_cov = round(cov, 2)
            break
        prev = val

    return {
        "ev_bb100_default": round((ev_default.sum() / n) * 100, 4),
        "ev_bb100_best": round(best_ev, 4),
        "ev_best_threshold": round(best_t, 3),
        "ev_best_coverage": round(best_cov, 2) if best_cov is not None else None,
        "ev_breakeven_threshold": breakeven_t,
        "ev_breakeven_coverage": breakeven_cov,
        "ev_bb100_peak_conf": round(peak_conf_ev, 4) if peak_conf_ev is not None else None,
    }


def compute_standard_metrics(y_true, probs, opt_thr, bet, pot) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred_default = (probs >= 0.5).astype(int)
    pred_tuned = (probs >= opt_thr).astype(int)

    auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
    ap = average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
    report = classification_report(
        y_true,
        pred_tuned,
        target_names=["Value", "Bluff"],
        output_dict=True,
        zero_division=0,
    )
    out = {
        "auc": round(float(auc), 4) if pd.notna(auc) else np.nan,
        "avg_precision": round(float(ap), 4) if pd.notna(ap) else np.nan,
        "f1_default": round(f1_score(y_true, pred_default, zero_division=0), 4),
        "f1_tuned": round(f1_score(y_true, pred_tuned, zero_division=0), 4),
        "opt_threshold": round(float(opt_thr), 3),
        "precision_bluff_tuned": round(report["Bluff"]["precision"], 4),
        "recall_bluff_tuned": round(report["Bluff"]["recall"], 4),
        "n_test": len(y_true),
        "bluff_pct": round(float((y_true == 1).mean()), 4),
    }
    out.update(compute_ev_metrics(probs, y_true, bet, pot))
    return out


def prefix_dict(d: dict, prefix: str) -> dict:
    return {f"{prefix}_{k}": v for k, v in d.items()}

# =============================================================================
# OUTPUT HELPERS
# =============================================================================

def save_predictions(path: Path, df_test: pd.DataFrame, y_true, probs, opt_thr, domain: str):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    useful_cols = ["__orig_row_id", "hs", "threshold", POT_COL, BET_COL]
    out = pd.DataFrame(index=np.arange(len(y_true)))
    for col in useful_cols:
        if col in df_test.columns:
            out[col] = df_test[col].values
    out["domain"] = domain
    out["true_label"] = y_true
    out["model_prob_bluff"] = probs
    out["model_pred_default_0.5"] = (probs >= 0.5).astype(int)
    out["model_pred_tuned"] = (probs >= opt_thr).astype(int)
    out["correct_default"] = (out["model_pred_default_0.5"].values == y_true).astype(int)
    out["correct_tuned"] = (out["model_pred_tuned"].values == y_true).astype(int)
    out["confidence_margin"] = np.abs(probs - 0.5)
    out.to_csv(path, index=False)


def build_ev_curve_frame(probs, y, bet, pot, variant, domain, seed):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y).astype(int)
    bet = np.asarray(bet, dtype=float)
    pot = np.asarray(pot, dtype=float)
    rows = []
    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue
        y_c, bet_c, pot_c, p_c = y[mask], bet[mask], pot[mask], probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)
        rows.append({
            "seed": seed,
            "variant": variant,
            "domain": domain,
            "threshold": round(float(t), 3),
            "coverage_pct": float(mask.mean() * 100),
            "n_retained": int(n_c),
            "ev_bb100": float((_ev(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100),
        })
    return pd.DataFrame(rows)


def save_ev_curve(curve_df: pd.DataFrame, save_path: Path, title: str):
    if curve_df.empty:
        return
    df = curve_df.sort_values("coverage_pct")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        df["coverage_pct"],
        df["ev_bb100"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="EV",
    )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    for i in range(0, len(df), 3):
        ax.text(
            df["coverage_pct"].iloc[i],
            df["ev_bb100"].iloc[i],
            f"{df['threshold'].iloc[i]:.2f}",
            fontsize=7,
            ha="center",
            va="bottom",
            alpha=0.8,
        )
    ax.set_xlabel("Coverage (% of test hands retained by confidence filter)")
    ax.set_ylabel("EV (BB / 100)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_average_ev_curve(summary_curve_df: pd.DataFrame, save_path: Path, title: str):
    if summary_curve_df.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    df = summary_curve_df.sort_values("coverage_pct_mean")
    ax.plot(
        df["coverage_pct_mean"],
        df["ev_bb100_mean"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="Mean EV",
    )
    if "ev_bb100_std" in df.columns:
        lower = df["ev_bb100_mean"] - df["ev_bb100_std"].fillna(0)
        upper = df["ev_bb100_mean"] + df["ev_bb100_std"].fillna(0)
        ax.fill_between(df["coverage_pct_mean"], lower, upper, alpha=0.15)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Mean coverage (% of test hands retained by confidence filter)")
    ax.set_ylabel("Mean EV (BB / 100)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(model, feature_names, out_path: Path, seed: int, variant: str) -> pd.DataFrame:
    booster = model.get_booster()
    rows = []
    for importance_type in ["weight", "gain"]:
        raw = booster.get_score(importance_type=importance_type)
        for feature in feature_names:
            rows.append({
                "seed": seed,
                "variant": variant,
                "importance_type": importance_type,
                "feature": feature,
                "score": float(raw.get(feature, 0.0)),
            })
    df_imp = pd.DataFrame(rows)
    df_imp.to_csv(out_path, index=False)
    return df_imp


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
# MODEL TRAINING
# =============================================================================

def fit_predict_variant(
    variant_label: str,
    description: str,
    extra_exclude: list[str],
    model_type: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test_target: pd.DataFrame,
    df_test_full: pd.DataFrame,
    out_dir: Path,
    seed: int,
):
    print(f"\n[{variant_label}] {description}")

    X_train, y_train = select_features(df_train, extra_exclude)
    X_val, y_val = select_features(df_val, extra_exclude)
    X_target, y_target = select_features(df_test_target, extra_exclude)
    X_full, y_full = select_features(df_test_full, extra_exclude)
    X_train, X_val, X_target, X_full, feature_names = align_feature_frames(X_train, X_val, X_target, X_full)

    print(
        f"  Features: {len(feature_names):,} | Train: {len(y_train):,} | Val: {len(y_val):,} | "
        f"Target test: {len(y_target):,} | Full test: {len(y_full):,}"
    )

    if model_type == "xgb":
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        model = xgb.XGBClassifier(
            n_estimators=1000,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg / pos if pos > 0 else 1.0,
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_probs = model.predict_proba(X_val)[:, 1]
        target_probs = model.predict_proba(X_target)[:, 1]
        full_probs = model.predict_proba(X_full)[:, 1]
        best_iteration = int(model.best_iteration)
        df_imp = save_feature_importance(model, feature_names, out_dir / "feature_importance.csv", seed, variant_label)

    elif model_type == "lr":
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train.fillna(0))
        X_val_sc = scaler.transform(X_val.fillna(0))
        X_target_sc = scaler.transform(X_target.fillna(0))
        X_full_sc = scaler.transform(X_full.fillna(0))
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        model = LogisticRegression(
            max_iter=2000,
            class_weight={0: 1.0, 1: neg / pos if pos > 0 else 1.0},
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train_sc, y_train)
        val_probs = model.predict_proba(X_val_sc)[:, 1]
        target_probs = model.predict_proba(X_target_sc)[:, 1]
        full_probs = model.predict_proba(X_full_sc)[:, 1]
        best_iteration = -1
        df_imp = None
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    opt_thr = find_optimal_threshold(y_val, val_probs)

    target_bet = df_test_target[BET_COL].values
    target_pot = df_test_target[POT_COL].values
    full_bet = df_test_full[BET_COL].values
    full_pot = df_test_full[POT_COL].values

    target_metrics = compute_standard_metrics(y_target, target_probs, opt_thr, target_bet, target_pot)
    full_metrics = compute_standard_metrics(y_full, full_probs, opt_thr, full_bet, full_pot)

    if SAVE_PREDICTIONS:
        save_predictions(out_dir / "predictions_target.csv", df_test_target, y_target, target_probs, opt_thr, "target")
        save_predictions(out_dir / "predictions_full.csv", df_test_full, y_full, full_probs, opt_thr, "full")

    curve_target = build_ev_curve_frame(target_probs, y_target, target_bet, target_pot, variant_label, "target", seed)
    curve_full = build_ev_curve_frame(full_probs, y_full, full_bet, full_pot, variant_label, "full", seed)
    curve_target.to_csv(out_dir / "ev_curve_target.csv", index=False)
    curve_full.to_csv(out_dir / "ev_curve_full.csv", index=False)

    save_ev_curve(curve_target, out_dir / "ev_curve_target.png", f"EV vs Coverage — {variant_label} — target — seed {seed}")
    save_ev_curve(curve_full, out_dir / "ev_curve_full.png", f"EV vs Coverage — {variant_label} — full — seed {seed}")

    result = {
        "seed": seed,
        "variant": variant_label,
        "description": description,
        "model_type": model_type,
        "n_features": len(feature_names),
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test_target": len(y_target),
        "n_test_full": len(y_full),
        "train_bluff_pct": round(float((y_train == 1).mean()), 4),
        "val_bluff_pct": round(float((y_val == 1).mean()), 4),
        "target_bluff_pct": round(float((y_target == 1).mean()), 4),
        "full_bluff_pct": round(float((y_full == 1).mean()), 4),
        "best_iteration": best_iteration,
        "opt_threshold_from_val": round(float(opt_thr), 3),
    }
    result.update(prefix_dict(target_metrics, "target"))
    result.update(prefix_dict(full_metrics, "full"))

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print(
        f"  TARGET: AUC={result['target_auc']:.4f} F1={result['target_f1_tuned']:.4f} "
        f"EV={result['target_ev_bb100_default']:+.2f}"
    )
    print(
        f"  FULL:   AUC={result['full_auc']:.4f} F1={result['full_f1_tuned']:.4f} "
        f"EV={result['full_ev_bb100_default']:+.2f}"
    )

    curves = pd.concat([curve_target, curve_full], ignore_index=True)
    return result, curves, df_imp

# =============================================================================
# MAIN
# =============================================================================

def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    print("Pipeline 1-Compatible Multi-Seed Ablation Study")
    print("=" * 80)
    print(f"Data path   : {DATA_PATH}")
    print(f"Output root : {RESULTS_ROOT}")
    print(f"Seeds       : {SEEDS}")
    print(f"Selected filters: pot >= {SELECTED_MIN_POT_ODDS:.2f}, marginal >= {SELECTED_MARGINAL:.2f}")
    print("Training rows are NOT matched to other filter configs; all filtered training data is used.")

    df = load_base_df(DATA_PATH)
    print(f"Loaded {len(df):,} rows after base filters")

    with open(RESULTS_ROOT / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "data_path": str(DATA_PATH),
                "selected_min_pot_odds": SELECTED_MIN_POT_ODDS,
                "selected_marginal": SELECTED_MARGINAL,
                "seeds": SEEDS,
                "test_fraction": TEST_FRACTION,
                "val_fraction_of_dev": VAL_FRACTION_OF_DEV,
                "training_size_policy": "use_all_available_rows_after_selected_filter",
                "ev_metric_name": "ev_bb100",
                "ev_definition": "fold-neutral EV: call bluff = pot + bet, call value = -bet, folds = 0",
                "bet_col": BET_COL,
                "pot_col": POT_COL,
            },
            f,
            indent=4,
        )

    all_results = []
    all_curves = []
    all_importances = []

    for seed in SEEDS:
        print("\n" + "=" * 80)
        print(f"Seed {seed}")
        print("=" * 80)
        seed_root = RESULTS_ROOT / f"seed_{seed}"
        seed_root.mkdir(parents=True, exist_ok=True)

        df_train_base, df_val_base, df_test_full = split_for_seed(df, seed)
        assert_no_leakage(df_train_base, df_val_base, df_test_full, f"seed {seed} base split")

        df_train = apply_selected_filters(df_train_base)
        df_val = apply_selected_filters(df_val_base)
        df_test_target = apply_selected_filters(df_test_full)

        assert_no_leakage(df_train, df_val, df_test_full, f"seed {seed} filtered split")

        if len(df_train) < 500:
            raise ValueError(f"Seed {seed}: too few training rows after selected filters: {len(df_train):,}")
        if len(df_val) < 100:
            raise ValueError(f"Seed {seed}: too few validation rows after selected filters: {len(df_val):,}")
        if len(df_test_target) < EV_MIN_SAMPLES:
            raise ValueError(f"Seed {seed}: too few target-domain test rows after selected filters: {len(df_test_target):,}")

        print("Rows after selected filtering:")
        print(f"  Train        : {len(df_train):,} | bluff {(df_train[TARGET] == 1).mean():.1%}")
        print(f"  Val          : {len(df_val):,} | bluff {(df_val[TARGET] == 1).mean():.1%}")
        print(f"  Target test  : {len(df_test_target):,} | bluff {(df_test_target[TARGET] == 1).mean():.1%}")
        print(f"  Full test    : {len(df_test_full):,} | bluff {(df_test_full[TARGET] == 1).mean():.1%}")

        split_summary = {
            "seed": seed,
            "n_train_base": len(df_train_base),
            "n_val_base": len(df_val_base),
            "n_test_full": len(df_test_full),
            "n_train_filtered": len(df_train),
            "n_val_filtered": len(df_val),
            "n_test_target_filtered": len(df_test_target),
            "train_ids": df_train["__orig_row_id"].values.astype(int).tolist(),
            "val_ids": df_val["__orig_row_id"].values.astype(int).tolist(),
            "test_target_ids": df_test_target["__orig_row_id"].values.astype(int).tolist(),
            "test_full_ids": df_test_full["__orig_row_id"].values.astype(int).tolist(),
        }
        # Store large IDs in npy rather than JSON.
        np.save(seed_root / "train_orig_row_ids.npy", df_train["__orig_row_id"].values.astype(np.int64))
        np.save(seed_root / "val_orig_row_ids.npy", df_val["__orig_row_id"].values.astype(np.int64))
        np.save(seed_root / "test_target_orig_row_ids.npy", df_test_target["__orig_row_id"].values.astype(np.int64))
        np.save(seed_root / "test_full_orig_row_ids.npy", df_test_full["__orig_row_id"].values.astype(np.int64))
        split_summary.pop("train_ids")
        split_summary.pop("val_ids")
        split_summary.pop("test_target_ids")
        split_summary.pop("test_full_ids")
        with open(seed_root / "split_summary.json", "w", encoding="utf-8") as f:
            json.dump(split_summary, f, indent=4)

        for variant_label, description, extra_exclude, model_type in VARIANTS:
            out_dir = seed_root / variant_label
            out_dir.mkdir(parents=True, exist_ok=True)
            result, curves, imp = fit_predict_variant(
                variant_label=variant_label,
                description=description,
                extra_exclude=extra_exclude,
                model_type=model_type,
                df_train=df_train,
                df_val=df_val,
                df_test_target=df_test_target,
                df_test_full=df_test_full,
                out_dir=out_dir,
                seed=seed,
            )
            all_results.append(result)
            all_curves.append(curves)
            if imp is not None:
                all_importances.append(imp)

    # ------------------------------------------------------------------
    # Aggregate results
    # ------------------------------------------------------------------
    df_results = pd.DataFrame(all_results)
    all_runs_path = RESULTS_ROOT / "all_runs.csv"
    df_results.to_csv(all_runs_path, index=False)
    print(f"\nAll runs saved to: {all_runs_path}")

    summary_metrics = [
        c for c in df_results.columns
        if c not in ["seed", "variant", "description", "model_type"]
        and pd.api.types.is_numeric_dtype(df_results[c])
    ]
    summary = (
        df_results
        .groupby(["variant", "description", "model_type"])[summary_metrics]
        .agg(["mean", "std"])
        .sort_values(("full_ev_bb100_default", "mean"), ascending=False)
    )

    summary_path = RESULTS_ROOT / "summary_by_variant.csv"
    flatten_summary_columns(summary).to_csv(summary_path, index=False)
    print(f"Summary saved to: {summary_path}")

    pretty_metrics = [
        "target_auc", "target_f1_tuned", "target_ev_bb100_default", "target_ev_bb100_best", "target_ev_best_coverage",
        "full_auc", "full_f1_tuned", "full_ev_bb100_default", "full_ev_bb100_best", "full_ev_best_coverage",
        "n_features", "n_train", "n_val", "n_test_target", "n_test_full",
    ]
    pretty_path = RESULTS_ROOT / "summary_by_variant_pretty.csv"
    add_mean_std_columns(summary, pretty_metrics).to_csv(pretty_path, index=False)
    print(f"Pretty summary saved to: {pretty_path}")

    display_cols = [
        "variant", "model_type", "n_features_mean",
        "target_auc_mean", "target_f1_tuned_mean", "target_ev_bb100_default_mean",
        "full_auc_mean", "full_f1_tuned_mean", "full_ev_bb100_default_mean",
    ]
    printable = flatten_summary_columns(summary)
    display_cols = [c for c in display_cols if c in printable.columns]
    with open(RESULTS_ROOT / "summary_table.txt", "w", encoding="utf-8") as f:
        f.write("Pipeline 1 Multi-Seed Ablation Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(printable[display_cols].to_string(index=False))
        f.write("\n")
    print("\n" + "=" * 120)
    print("ABLATION SUMMARY — mean across seeds")
    print("=" * 120)
    print(printable[display_cols].to_string(index=False))

    # ------------------------------------------------------------------
    # Aggregate EV curves
    # ------------------------------------------------------------------
    if all_curves:
        df_curves = pd.concat(all_curves, ignore_index=True)
        df_curves.to_csv(RESULTS_ROOT / "ev_curves_all.csv", index=False)
        curve_summary = (
            df_curves
            .groupby(["variant", "domain", "threshold"])
            .agg(
                coverage_pct_mean=("coverage_pct", "mean"),
                coverage_pct_std=("coverage_pct", "std"),
                ev_bb100_mean=("ev_bb100", "mean"),
                ev_bb100_std=("ev_bb100", "std"),
                n_retained_mean=("n_retained", "mean"),
                n_seeds=("seed", "nunique"),
            )
            .reset_index()
        )
        curve_summary.to_csv(RESULTS_ROOT / "ev_curve_summary_by_variant.csv", index=False)

        avg_curve_dir = RESULTS_ROOT / "avg_ev_curves"
        avg_curve_dir.mkdir(exist_ok=True)
        for (variant, domain), df_vd in curve_summary.groupby(["variant", "domain"]):
            save_average_ev_curve(
                df_vd,
                avg_curve_dir / f"avg_ev_curve__{variant}__{domain}.png",
                f"Average EV Curve Across Seeds — {variant} — {domain}",
            )
        print(f"Average EV curves saved under: {avg_curve_dir}")

    # ------------------------------------------------------------------
    # Aggregate feature importances
    # ------------------------------------------------------------------
    if all_importances:
        df_imp = pd.concat(all_importances, ignore_index=True)
        df_imp.to_csv(RESULTS_ROOT / "feature_importance_all_models.csv", index=False)

        imp_summary = (
            df_imp
            .groupby(["variant", "importance_type", "feature"])["score"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(["variant", "importance_type", "mean"], ascending=[True, True, False])
        )
        imp_summary.to_csv(RESULTS_ROOT / "feature_importance_summary_by_variant.csv", index=False)

        imp_overall = (
            df_imp
            .groupby(["importance_type", "feature"])["score"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(["importance_type", "mean"], ascending=[True, False])
        )
        imp_overall.to_csv(RESULTS_ROOT / "feature_importance_summary_overall.csv", index=False)
        print("Feature importance summaries saved.")

    print("\nDone.")


if __name__ == "__main__":
    main()
