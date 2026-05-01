"""
deep_ablation.py
---------------------------------------
Deep ablation experiment aligned with XGBoost filtering.

This is the repository-ready version of the original Google Colab script.
It removes Colab-only drive mounting and hardcoded Google Drive paths, and instead
uses command-line arguments so the experiment can be reproduced from a clean repo.

Purpose
-------
Run one controlled deep-learning ablation using the exact same filering as the XGBoost baseline.

Variants
--------
  tabular_only
      MLP using all handcrafted tabular features. No CNN/GRU.
      
  tabular_no_board_action
      MLP using tabular features, but removing board and action features. No CNN/GRU.

  hybrid_full
      CNN + GRU + MLP. Handcrafted board/action features remain in the tabular branch.
      Tests whether learned board/action representations add signal on top of features.

  hybrid_ablated
      CNN + GRU + MLP. Handcrafted board/action features removed from tabular branch.
      Tests whether raw learned representations can replace handcrafted board/action features.


Required split files
--------------------
The XGBoost Pipeline 1 script should save these files in the chosen config folder:

  train_orig_row_ids.npy
  val_orig_row_ids.npy
  test_target_orig_row_ids.npy
  test_full_orig_row_ids.npy

Example usage
-------------
python src/experiments/deep_ablation.py \
  --variant hybrid_ablated \
  --data-path data/dynamic_labelled_data_MC1500.parquet \
  --xgb-config-dir data/splits/pot_0.10__marg_0.10 \
  --results-root outputs/deep_ablation_pipeline1_shared_splits \
  --xgb-seed 123 \
  --xgb-config pot_0.10__marg_0.10

"""

from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# CLI CONFIG
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deep ablation experiment using shared XGBoost Pipeline 1 splits."
    )

    parser.add_argument(
        "--variant",
        choices=["tabular_only", "hybrid_full", "hybrid_ablated"],
        required=True,
        help="Which model variant to run.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Path to labelled parquet dataset.",
    )
    parser.add_argument(
        "--xgb-config-dir",
        type=Path,
        required=True,
        help="Folder containing saved XGBoost split row ID .npy files.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("outputs/deep_ablation_pipeline1_shared_splits"),
        help="Directory where experiment outputs will be saved.",
    )
    parser.add_argument(
        "--xgb-seed",
        type=int,
        default=123,
        help="Seed used by the matching XGBoost split configuration.",
    )
    parser.add_argument(
        "--xgb-config",
        type=str,
        default="pot_0.10__marg_0.10",
        help="Human-readable XGBoost config name to store in output metadata.",
    )
    parser.add_argument(
        "--dataloader-workers",
        type=int,
        default=0,
        help="Number of PyTorch DataLoader workers. Use 0 for constrained RAM.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Training batch size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=250,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=25,
        help="Early stopping patience based on validation AUC.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Adam weight decay.",
    )
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="Disable positive-class weighting in BCEWithLogitsLoss.",
    )

    return parser.parse_args()


# =============================================================================
# DEFAULT CONSTANTS
# =============================================================================

MINIMUM_HAND_COUNT = 100
TARGET = "new_is_bluff"

EV_SWEEP_START = 0.50
EV_SWEEP_STOP = 0.95
EV_SWEEP_STEP = 0.01
EV_MIN_SAMPLES = 100

RANK_MAP = {
    "2": 0,
    "3": 1,
    "4": 2,
    "5": 3,
    "6": 4,
    "7": 5,
    "8": 6,
    "9": 7,
    "T": 8,
    "J": 9,
    "Q": 10,
    "K": 11,
    "A": 12,
}
SUIT_MAP = {"s": 0, "h": 1, "d": 2, "c": 3}
STREETS = ["preflop", "flop", "turn", "river"]
ACTION_VOCAB = {
    "check": 0,
    "checks": 0,
    "call": 1,
    "calls": 1,
    "bet": 2,
    "raise": 3,
    "all": 4,
    "fold": 5,
    "folds": 5,
}
ACTION_DIM = 6
ACTION_FEATURE_DIM = ACTION_DIM + 2 + 3
MAX_SEQ_LEN = 48

CARD_BUILD_CHUNK = 50_000
SEQ_BUILD_CHUNK = 20_000

# These globals are set inside main() from CLI args.
VARIANT_TO_RUN: str
DATA_PATH: Path
XGB_CONFIG_DIR: Path
RESULTS_ROOT: Path
XGB_SEED: int
XGB_CONFIG: str
RANDOM_SEED: int
DATALOADER_WORKERS: int
BATCH_SIZE: int
EPOCHS: int
LEARNING_RATE: float
EARLY_STOPPING_PATIENCE: int
WEIGHT_DECAY: float
USE_POS_WEIGHT: bool

# =============================================================================
# COLUMN GROUPS
# =============================================================================

METADATA_COLS = [
    "source",
    "source_file",
    "hand",
    "table",
    "stakes",
    "time",
    "day",
    "month",
    "year",
    "hero_id",
    "villain_id",
    "hero_seat_number",
    "villain_seat_number",
]

LEAKAGE_COLS = [
    "villain_action_showdown",
    "hero_action_showdown",
    "pot_at_showdown",
    "pot_showdown_bb",
    "bet_type",
    "hero_total_hands_won_pct",
    "villain_total_hands_won_pct",
    "hero_won_sd_pct",
    "villain_won_sd_pct",
]

RAW_STRING_COLS = [
    "cards_flop",
    "cards_turn",
    "cards_river",
    "villain_action_preflop",
    "villain_action_flop",
    "villain_action_turn",
    "villain_action_river",
    "hero_action_preflop",
    "hero_action_flop",
    "hero_action_turn",
    "hero_action_river",
    "villain_action_preflop_%pot",
    "villain_action_flop_%pot",
    "villain_action_turn_%pot",
    "villain_action_river_%pot",
    "hero_action_preflop_%pot",
    "hero_action_flop_%pot",
    "hero_action_turn_%pot",
    "hero_action_river_%pot",
    "full_action_preflop",
    "full_action_flop",
    "full_action_turn",
    "full_action_river",
    "full_action_preflop_%pot",
    "full_action_flop_%pot",
    "full_action_turn_%pot",
    "full_action_river_%pot",
]

REDUNDANT_COLS = [
    "hero_starting_stack",
    "villain_starting_stack",
    "pot_at_preflop",
    "pot_at_flop",
    "pot_at_turn",
    "pot_at_river",
    "river_bet_amount",
    "rule_name",
    "flop_rule_name",
    "turn_rule_name",
    "bet_bucket",
    "player_count",
    "first_action_preflop",
    "first_action_flop",
    "first_action_turn",
    "aggressor_preflop",
    "aggressor_flop",
    "aggressor_turn",
    "aggressor_river",
]

DUPLICATED_COLUMNS = ["emhs_rule_id", "flop_emhs_rule_id", "turn_emhs_rule_id"]
UNIMPORTANT_FEATURES = [
    "hero_ante",
    "villain_ante",
    "hero_is_river_aggressor",
    "villain_is_river_aggressor",
]
LABEL_RELATED = ["hs", "threshold", "new_is_bluff", "n_streets", "range_size"]
CORRELATED_FEATURES_TO_DROP = [
    "stake_level",
    "active_player_count_preflop",
    "flop_flush_possible",
    "villain_avg_bet_%pot",
    "dominant_suit_count_flop",
    "dominant_suit_count_turn",
    "dominant_suit_count_river",
    "broadway_count_river",
    "broadway_count_turn",
    "river_is_broadway",
    "river_bet_amount_amount_bb",
]
FLAWED_COLUMNS_BEEN_REPLACED = ["river_bet_bb", "bet_bucket"]

BOARD_FEATURES = [
    "river_board_strength",
    "turn_board_strength",
    "flop_board_strength",
    "flop_to_turn_change",
    "turn_to_river_change",
    "turn_flush_possible",
    "river_flush_possible",
    "flop_flush_draw",
    "flop_paired",
    "turn_paired",
    "river_paired",
    "board_trips",
    "flop_connectedness",
    "straight_possible_flop",
    "straight_possible_turn",
    "straight_possible_river",
    "broadway_count_flop",
    "river_card_rank",
    "river_completes_flush",
    "river_completes_straight",
]

ACTION_FEATURES = [
    "river_all_in",
    "river_bet_bb",
    "villain_river_bet_%pot",
    "first_action_preflop_numeric",
    "first_action_flop_numeric",
    "first_action_turn_numeric",
    "check_raise_flop",
    "check_raise_turn",
    "villain_is_preflop_aggressor",
    "hero_is_preflop_aggressor",
    "villain_is_flop_aggressor",
    "hero_is_flop_aggressor",
    "villain_is_turn_aggressor",
    "hero_is_turn_aggressor",
    "villain_aggression_streak",
    "villain_total_streets_as_aggressor",
    "villain_flop_bet_%pot",
    "hero_flop_bet_%pot",
    "villain_turn_bet_%pot",
    "hero_turn_bet_%pot",
    "villain_bet_size_consistency",
    "hero_avg_bet_%pot",
]

BASE_EXCLUDE = (
    ["old_is_bluff", "is_bluff", "__orig_row_id"]
    + METADATA_COLS
    + LEAKAGE_COLS
    + RAW_STRING_COLS
    + REDUNDANT_COLS
    + DUPLICATED_COLUMNS
    + UNIMPORTANT_FEATURES
    + LABEL_RELATED
    + CORRELATED_FEATURES_TO_DROP
    + FLAWED_COLUMNS_BEEN_REPLACED
)


def get_tabular_exclude(variant: str) -> list[str]:
    if variant  in {"tabular_no_board_action", "hybrid_ablated"}:
        return BASE_EXCLUDE + BOARD_FEATURES + ACTION_FEATURES
    return BASE_EXCLUDE


def needs_cnn_gru(variant: str) -> bool:
    return variant in {"hybrid_full", "hybrid_ablated"}


# =============================================================================
# DATA / SPLITS
# =============================================================================


def load_base_df(path: Path) -> pd.DataFrame:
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


def load_row_ids(config_dir: Path) -> dict[str, np.ndarray]:
    required = {
        "train": "train_orig_row_ids.npy",
        "val": "val_orig_row_ids.npy",
        "test_target": "test_target_orig_row_ids.npy",
        "test_full": "test_full_orig_row_ids.npy",
    }
    out = {}
    for key, fname in required.items():
        path = config_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Expected XGBoost Pipeline 1 row-ID split files in --xgb-config-dir."
            )
        out[key] = np.load(str(path)).astype(np.int64)
    return out


def subset_by_orig_ids(df: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
    tmp = pd.DataFrame({"__orig_row_id": ids})
    merged = tmp.merge(df, on="__orig_row_id", how="left", validate="one_to_one")
    if merged[TARGET].isna().any():
        missing = merged.loc[merged[TARGET].isna(), "__orig_row_id"].head().tolist()
        raise RuntimeError(f"Some saved row IDs were not found in df_full. Examples: {missing}")
    return merged.reset_index(drop=True)


def assert_disjoint_by_orig_id(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test_full: pd.DataFrame) -> None:
    tr = set(df_train["__orig_row_id"].values)
    va = set(df_val["__orig_row_id"].values)
    te = set(df_test_full["__orig_row_id"].values)
    overlaps = {
        "train_val": len(tr & va),
        "train_test": len(tr & te),
        "val_test": len(va & te),
    }
    bad = {k: v for k, v in overlaps.items() if v > 0}
    if bad:
        raise RuntimeError(f"LEAKAGE DETECTED via __orig_row_id: {bad}")


def select_tabular_features(df: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, np.ndarray]:
    exclude = get_tabular_exclude(variant)
    drop_cols = [c for c in exclude if c in df.columns] + [TARGET]
    X = df.drop(columns=drop_cols).replace([np.inf, -np.inf], np.nan)
    y = df[TARGET].values.astype(np.float32)
    return X, y


# =============================================================================
# CARD TENSORS
# =============================================================================


def _parse_card_col(col: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col = col.astype(str).str.strip()
    ranks = np.full(len(col), -1, dtype=np.int32)
    suits = np.full(len(col), -1, dtype=np.int32)
    valid = np.zeros(len(col), dtype=bool)
    for i, val in enumerate(col):
        if len(val) >= 2 and val[0] in RANK_MAP and val[1] in SUIT_MAP:
            ranks[i] = RANK_MAP[val[0]]
            suits[i] = SUIT_MAP[val[1]]
            valid[i] = True
    return ranks, suits, valid


def _cards_to_channel(ranks: np.ndarray, suits: np.ndarray, valid: np.ndarray, n: int) -> np.ndarray:
    ch = np.zeros((n, 4, 13), dtype=np.float32)
    idx = np.where(valid)[0]
    ch[idx, suits[idx].astype(int), ranks[idx].astype(int)] = 1.0
    return ch


def build_or_load_card_tensors(df: pd.DataFrame, cache_tag: str) -> np.ndarray:
    cache = RESULTS_ROOT / f"card_tensors_3x4x13_{cache_tag}_f16.npy"
    tmp = RESULTS_ROOT / f"_tmp_cards_{cache_tag}.npy"
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    n = len(df)
    shape = (n, 3, 4, 13)

    if tmp.exists():
        tmp.unlink()

    if cache.exists():
        probe = np.load(str(cache), mmap_mode="r")
        if probe.shape == shape:
            print(f"  Card tensor cache loaded shape={probe.shape}")
            return probe
        del probe
        cache.unlink()

    print(f"  Building card tensors for {n:,} rows...")
    mm = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float16, shape=shape)
    flop_str = df["cards_flop"].astype(str).str.strip()
    turn_ser = df["cards_turn"]
    river_ser = df["cards_river"]

    for start in tqdm(range(0, n, CARD_BUILD_CHUNK), desc="Card chunks"):
        end = min(start + CARD_BUILD_CHUNK, n)
        m = end - start
        sl = slice(start, end)

        c0_r, c0_s, c0_v = _parse_card_col(flop_str.iloc[sl].str[0:2])
        c1_r, c1_s, c1_v = _parse_card_col(flop_str.iloc[sl].str[2:4])
        c2_r, c2_s, c2_v = _parse_card_col(flop_str.iloc[sl].str[4:6])

        flop = np.clip(
            _cards_to_channel(c0_r, c0_s, c0_v, m)
            + _cards_to_channel(c1_r, c1_s, c1_v, m)
            + _cards_to_channel(c2_r, c2_s, c2_v, m),
            0,
            1,
        )
        t_r, t_s, t_v = _parse_card_col(turn_ser.iloc[sl])
        r_r, r_s, r_v = _parse_card_col(river_ser.iloc[sl])
        turn = _cards_to_channel(t_r, t_s, t_v, m)
        river = _cards_to_channel(r_r, r_s, r_v, m)
        mm[start:end] = np.stack([flop, turn, river], axis=1).astype(np.float16)
        del flop, turn, river
        gc.collect()

    del mm
    tmp.rename(cache)
    return np.load(str(cache), mmap_mode="r")


# =============================================================================
# ACTION SEQUENCES
# =============================================================================


def _parse_entry(entry_str: object) -> tuple[str | None, int, float]:
    tokens = str(entry_str).strip().lower().split()
    if not tokens:
        return None, 0, 0.0
    at = ACTION_VOCAB.get(tokens[1] if len(tokens) > 1 else "", 0)
    amt = 0.0
    if len(tokens) > 2:
        try:
            amt = float(tokens[-1])
        except ValueError:
            pass
    return tokens[0], at, amt


def _parse_pct(s: object) -> float:
    try:
        return float(str(s).strip().split()[-1])
    except (ValueError, IndexError):
        return 0.0


def _is_all_in(s: object) -> bool:
    return "all" in str(s).strip().lower().split()


def _enc(at: int, bet_bb: float, bet_pct: float, is_hero: bool, is_villain: bool) -> np.ndarray:
    v = np.zeros(ACTION_FEATURE_DIM, dtype=np.float32)
    v[at] = 1.0
    v[ACTION_DIM] = bet_bb
    v[ACTION_DIM + 1] = bet_pct
    v[ACTION_DIM + 2] = float(is_hero)
    v[ACTION_DIM + 3] = float(is_villain)
    v[ACTION_DIM + 4] = float(not is_hero and not is_villain)
    return v


def _build_street(acts: object, pcts: object, hero: str, villain: str, bb: float) -> list[np.ndarray]:
    acts = list(acts) if acts is not None else []
    pcts = list(pcts) if pcts is not None else []
    out = []
    for i, e in enumerate(acts):
        pt, at, amt = _parse_entry(e)
        if pt is None:
            continue
        out.append(_enc(at, amt / bb, _parse_pct(pcts[i]) if i < len(pcts) else 0.0, pt == hero, pt == villain))
    return out


def _build_river(acts: object, pcts: object, hero: str, villain: str, bb: float) -> list[np.ndarray]:
    acts = list(acts) if acts is not None else []
    pcts = list(pcts) if pcts is not None else []
    if not acts:
        return []

    v_bet = h_bet = None
    v_ai = h_ai = False

    for e in acts:
        pt, _, amt = _parse_entry(e)
        if pt is None:
            continue
        if pt == villain and amt > 0:
            v_bet = amt
            v_ai = _is_all_in(e)
        elif pt == hero and amt > 0:
            h_bet = amt
            h_ai = _is_all_in(e)

    eff_v = min(v_bet, h_bet) if v_ai and h_ai and v_bet and h_bet else v_bet
    out = []

    for i, e in enumerate(acts):
        pt, at, amt = _parse_entry(e)
        if pt is None:
            continue
        is_h = pt == hero
        is_v = pt == villain
        if is_v and v_ai and h_ai and eff_v is not None:
            op = _parse_pct(pcts[i]) if i < len(pcts) else 0.0
            ep = (eff_v / (amt / op)) if op > 0 and amt > 0 else op
            out.append(_enc(at, eff_v / bb, ep, is_h, is_v))
        else:
            out.append(_enc(at, amt / bb, _parse_pct(pcts[i]) if i < len(pcts) else 0.0, is_h, is_v))
    return out


def _row_to_seq(row: pd.Series) -> tuple[np.ndarray, int]:
    bb = float(row.get("stakes", 1.0)) or 1.0
    h = f"p{int(row['hero_position'])}"
    vil = f"p{int(row['villain_position'])}"
    seq = []

    for st in STREETS:
        if st == "river":
            seq.extend(_build_river(row["full_action_river"], row["full_action_river_%pot"], h, vil, bb))
        else:
            seq.extend(_build_street(row[f"full_action_{st}"], row[f"full_action_{st}_%pot"], h, vil, bb))

    seq = seq[:MAX_SEQ_LEN]
    pad = np.zeros((MAX_SEQ_LEN, ACTION_FEATURE_DIM), dtype=np.float32)
    if seq:
        pad[: len(seq)] = np.stack(seq, axis=0)
    return pad, len(seq)


def build_or_load_sequences(df: pd.DataFrame, cache_tag: str) -> tuple[np.ndarray, np.ndarray]:
    sc = RESULTS_ROOT / f"seqs_{cache_tag}_s{MAX_SEQ_LEN}_d{ACTION_FEATURE_DIM}.npy"
    lc = RESULTS_ROOT / f"lens_{cache_tag}_s{MAX_SEQ_LEN}_d{ACTION_FEATURE_DIM}.npy"
    tmp = RESULTS_ROOT / f"_tmp_seqs_{cache_tag}.npy"
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    n = len(df)
    expected = (n, MAX_SEQ_LEN, ACTION_FEATURE_DIM)

    if sc.exists() and lc.exists():
        probe = np.load(str(sc), mmap_mode="r")
        if probe.shape == expected:
            lens = np.load(str(lc))
            print(f"  Sequence cache loaded shape={probe.shape}")
            return probe, lens
        del probe
        sc.unlink()
        lc.unlink()

    if tmp.exists():
        tmp.unlink()

    print(f"  Building sequences for {n:,} rows...")
    mm = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float32, shape=expected)
    lens_list = []

    for start in tqdm(range(0, n, SEQ_BUILD_CHUNK), desc="Seq chunks"):
        end = min(start + SEQ_BUILD_CHUNK, n)
        chunk_seqs = []
        chunk_lens = []
        for _, row in df.iloc[start:end].iterrows():
            s, length = _row_to_seq(row)
            chunk_seqs.append(s)
            chunk_lens.append(length)
        mm[start:end] = np.stack(chunk_seqs, axis=0)
        lens_list.extend(chunk_lens)
        del chunk_seqs
        gc.collect()

    del mm
    tmp.rename(sc)
    lens = np.array(lens_list, dtype=np.int64)
    np.save(str(lc), lens)
    return np.load(str(sc), mmap_mode="r"), lens


# =============================================================================
# DATASET
# =============================================================================


class PokerDataset(Dataset):
    def __init__(
        self,
        cards_base: np.ndarray | None,
        seqs_base: np.ndarray | None,
        base_pos_idx: np.ndarray,
        tabular: np.ndarray,
        lengths: np.ndarray | None,
        labels: np.ndarray,
        use_cnn_gru: bool,
    ) -> None:
        self.cards_base = cards_base
        self.seqs_base = seqs_base
        self.base_pos_idx = base_pos_idx.astype(np.int64)
        self.tab = tabular.astype(np.float32)
        self.lens = lengths.astype(np.int64) if lengths is not None else None
        self.y = labels.astype(np.float32)
        self.use_cnn_gru = use_cnn_gru

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        base_i = int(self.base_pos_idx[i])
        tab = torch.tensor(self.tab[i])
        label = torch.tensor(self.y[i])

        if self.use_cnn_gru:
            assert self.cards_base is not None
            assert self.seqs_base is not None
            assert self.lens is not None
            card = torch.tensor(np.array(self.cards_base[base_i], dtype=np.float32))
            seq = torch.tensor(np.array(self.seqs_base[base_i], dtype=np.float32))
            length = torch.tensor(int(self.lens[i]))
            return card, tab, seq, length, label

        return torch.zeros(1), tab, torch.zeros(1), torch.tensor(0), label


# =============================================================================
# MODELS
# =============================================================================


class CardCNNBranch(nn.Module):
    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(32 * 2 * 4, out_dim),
            nn.GELU(),
            nn.Dropout(0.4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionGRUBranch(nn.Module):
    def __init__(self, input_dim: int = ACTION_FEATURE_DIM, hidden_dim: int = 64, out_dim: int = 128) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(hidden_dim * 2, out_dim), nn.GELU(), nn.Dropout(0.4))

    def forward(self, seqs: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        lengths_cpu = lens.cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(seqs, lengths_cpu, batch_first=True, enforce_sorted=False)
        all_hidden, h_final = self.gru(packed)
        all_hidden_pad, _ = nn.utils.rnn.pad_packed_sequence(all_hidden, batch_first=True)
        mask = (
            torch.arange(all_hidden_pad.size(1), device=all_hidden_pad.device).unsqueeze(0)
            < lengths_cpu.unsqueeze(1).to(all_hidden_pad.device)
        )
        mask = mask.unsqueeze(2).float()
        mean_hidden = (all_hidden_pad * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.proj(torch.cat([mean_hidden, h_final.squeeze(0)], dim=1))


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridModel(nn.Module):
    def __init__(self, tabular_dim: int, cnn_out: int = 128, gru_out: int = 128, mlp_out: int = 128) -> None:
        super().__init__()
        self.cnn = CardCNNBranch(cnn_out)
        self.gru = ActionGRUBranch(out_dim=gru_out)
        self.mlp = TabularMLP(tabular_dim, mlp_out)
        fused = cnn_out + gru_out + mlp_out
        self.clf = nn.Sequential(
            nn.Linear(fused, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, cards: torch.Tensor, tab: torch.Tensor, seqs: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        return self.clf(torch.cat([self.cnn(cards), self.gru(seqs, lens), self.mlp(tab)], dim=1)).squeeze(1)


class TabularOnlyModel(nn.Module):
    def __init__(self, tabular_dim: int) -> None:
        super().__init__()
        self.mlp = TabularMLP(tabular_dim, out_dim=128)
        self.clf = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, cards: torch.Tensor, tab: torch.Tensor, seqs: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        return self.clf(self.mlp(tab)).squeeze(1)


def build_model(variant: str, tabular_dim: int) -> nn.Module:
    return TabularOnlyModel(tabular_dim) if variant == "tabular_only" else HybridModel(tabular_dim)


# =============================================================================
# EV / METRICS / PLOTS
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
    harsh_default = (_ev_harsh(call_default, y, bet, pot).sum() / n) * 100
    lenient_default = (_ev_lenient(call_default, y, bet, pot).sum() / n) * 100

    best_h, best_l = -1e18, -1e18
    best_h_t, best_l_t = 0.5, 0.5
    h_be_t = h_be_cov = l_be_t = l_be_cov = None
    sweep_h, sweep_l = [], []
    prev_h = prev_l = None

    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue
        y_c, bet_c, pot_c, p_c = y[mask], bet[mask], pot[mask], probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)
        h_val = (_ev_harsh(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100
        l_val = (_ev_lenient(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100
        cov = mask.mean() * 100
        sweep_h.append(h_val)
        sweep_l.append(l_val)

        if h_val > best_h:
            best_h, best_h_t = h_val, t
        if l_val > best_l:
            best_l, best_l_t = l_val, t
        if prev_h is not None and h_be_t is None and prev_h < 0 <= h_val:
            h_be_t, h_be_cov = round(t, 3), round(cov, 2)
        if prev_l is not None and l_be_t is None and prev_l < 0 <= l_val:
            l_be_t, l_be_cov = round(t, 3), round(cov, 2)

        prev_h, prev_l = h_val, l_val

    return {
        "harsh_bb100_default": round(harsh_default, 4),
        "lenient_bb100_default": round(lenient_default, 4),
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


def find_opt_threshold(val_labels: np.ndarray, val_probs: np.ndarray) -> float:
    prec, rec, thrs = precision_recall_curve(val_labels, val_probs)
    f1s = 2 * (prec * rec) / (prec + rec + 1e-9)
    return float(thrs[np.argmax(f1s[:-1])])


def compute_metrics_from_probs(
    probs: np.ndarray,
    labels: np.ndarray,
    opt_thr: float,
    bet: np.ndarray,
    pot: np.ndarray,
) -> dict:
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels).astype(int)
    pred_d = (probs >= 0.5).astype(int)
    pred_t = (probs >= opt_thr).astype(int)
    metrics = {
        "auc": round(float(roc_auc_score(labels, probs)), 4),
        "avg_precision": round(float(average_precision_score(labels, probs)), 4),
        "f1_default": round(float(f1_score(labels, pred_d, zero_division=0)), 4),
        "f1_tuned": round(float(f1_score(labels, pred_t, zero_division=0)), 4),
        "opt_threshold": round(float(opt_thr), 3),
        "n_test": int(len(labels)),
        "bluff_pct": round(float((labels == 1).mean()), 4),
    }
    metrics.update(compute_ev_metrics(probs, labels, np.asarray(bet, dtype=float), np.asarray(pot, dtype=float)))
    return metrics


def save_training_curve(train_losses: list[float], val_losses: list[float], val_aucs: list[float], save_dir: Path, variant: str) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, label="Train loss", color="tab:blue")
    ax1.plot(epochs, val_losses, label="Val loss", color="tab:orange")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss — {variant}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_aucs, color="tab:green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val AUC")
    ax2.set_title(f"Val AUC — {variant}")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "training_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_ev_curves_from_probs(
    probs: np.ndarray,
    y_test: np.ndarray,
    river_bet_bb: np.ndarray,
    river_pot_bb: np.ndarray,
    save_dir: Path,
    split_name: str,
    prefix: str,
) -> None:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y_test).astype(int)
    bet = np.asarray(river_bet_bb, dtype=float)
    pot = np.asarray(river_pot_bb, dtype=float)
    coverages, harsh, lenient, thrs = [], [], [], []

    for t in np.arange(EV_SWEEP_START, EV_SWEEP_STOP, EV_SWEEP_STEP):
        mask = (probs >= t) | (probs <= (1 - t))
        if mask.sum() < EV_MIN_SAMPLES:
            continue
        y_c, bet_c, pot_c, p_c = y[mask], bet[mask], pot[mask], probs[mask]
        call_c = p_c >= 0.5
        n_c = len(y_c)
        coverages.append(mask.mean() * 100)
        harsh.append((_ev_harsh(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100)
        lenient.append((_ev_lenient(call_c, y_c, bet_c, pot_c).sum() / n_c) * 100)
        thrs.append(t)

    if not coverages:
        return

    order = np.argsort(coverages)
    coverages = np.array(coverages)[order]
    harsh = np.array(harsh)[order]
    lenient = np.array(lenient)[order]
    thrs = np.array(thrs)[order]

    def single(series: np.ndarray, label: str, fname: str, color: str) -> None:
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(coverages, series, marker="o", markersize=4, linewidth=1.8, label=label, color=color)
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
        plt.savefig(save_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    single(harsh, "Harsh EV (fold-bluff penalised)", f"{prefix}_ev_vs_coverage_harsh.png", "tab:red")
    single(lenient, "Lenient EV (folds neutral)", f"{prefix}_ev_vs_coverage_lenient.png", "tab:blue")

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(coverages, harsh, marker="o", markersize=4, linewidth=1.8, label="Harsh EV (fold-bluff penalised)", color="tab:red")
    ax.plot(coverages, lenient, marker="s", markersize=4, linewidth=1.8, label="Lenient EV (folds neutral)", color="tab:blue")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    for i in range(0, len(thrs), 3):
        ax.text(coverages[i], harsh[i], f"{thrs[i]:.2f}", fontsize=7, ha="center", va="bottom", color="tab:red", alpha=0.8)
    ax.set_xlabel("Coverage (% of test hands retained by confidence filter)")
    ax.set_ylabel("BB / 100")
    ax.set_title(f"EV vs Coverage\n{split_name}")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(save_dir / f"{prefix}_ev_vs_coverage_combined.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_predictions(path: Path, df_meta: pd.DataFrame, labels: np.ndarray, probs: np.ndarray, opt_thr: float, domain: str) -> None:
    out = pd.DataFrame(
        {
            "__orig_row_id": df_meta["__orig_row_id"].values,
            "domain": domain,
            "true_label": labels.astype(int),
            "model_prob_bluff": probs,
            "model_pred_default_0.5": (probs >= 0.5).astype(int),
            "model_pred_tuned": (probs >= opt_thr).astype(int),
            "threshold": df_meta["threshold"].values if "threshold" in df_meta.columns else np.nan,
            "hs": df_meta["hs"].values if "hs" in df_meta.columns else np.nan,
            "pot_river_bb": df_meta["pot_river_bb"].values if "pot_river_bb" in df_meta.columns else np.nan,
            "river_effective_bet_amount_bb": df_meta["river_effective_bet_amount_bb"].values
            if "river_effective_bet_amount_bb" in df_meta.columns
            else np.nan,
        }
    )
    out.to_csv(path, index=False)


# =============================================================================
# TRAINING
# =============================================================================


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to(device: torch.device, *tensors: torch.Tensor) -> list[torch.Tensor]:
    return [t.to(device, non_blocking=True) for t in tensors]


def train_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer, crit: nn.Module, device: torch.device) -> float:
    model.train()
    total = 0.0
    for cards, tab, seqs, lens, y in loader:
        cards, tab, seqs, lens, y = _to(device, cards, tab, seqs, lens, y)
        opt.zero_grad()
        loss = crit(model(cards, tab, seqs, lens), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def eval_epoch(model: nn.Module, loader: DataLoader, crit: nn.Module, device: torch.device) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total = 0.0
    probs, labels = [], []

    with torch.no_grad():
        for cards, tab, seqs, lens, y in loader:
            cards, tab, seqs, lens, y = _to(device, cards, tab, seqs, lens, y)
            logits = model(cards, tab, seqs, lens)
            total += crit(logits, y).item() * len(y)
            probs.extend(torch.sigmoid(logits).cpu().numpy())
            labels.extend(y.cpu().numpy())

    probs_arr = np.array(probs)
    labels_arr = np.array(labels)
    auc = roc_auc_score(labels_arr, probs_arr)
    return total / len(loader.dataset), auc, probs_arr, labels_arr


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    args = parse_args()

    global VARIANT_TO_RUN, DATA_PATH, XGB_CONFIG_DIR, RESULTS_ROOT
    global XGB_SEED, XGB_CONFIG, RANDOM_SEED, DATALOADER_WORKERS
    global BATCH_SIZE, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE, WEIGHT_DECAY, USE_POS_WEIGHT

    VARIANT_TO_RUN = args.variant
    DATA_PATH = args.data_path
    XGB_CONFIG_DIR = args.xgb_config_dir
    RESULTS_ROOT = args.results_root
    XGB_SEED = args.xgb_seed
    XGB_CONFIG = args.xgb_config
    RANDOM_SEED = args.xgb_seed
    DATALOADER_WORKERS = args.dataloader_workers
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LEARNING_RATE = args.learning_rate
    EARLY_STOPPING_PATIENCE = args.early_stopping_patience
    WEIGHT_DECAY = args.weight_decay
    USE_POS_WEIGHT = not args.no_pos_weight

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = RESULTS_ROOT / VARIANT_TO_RUN
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = RESULTS_ROOT / f"training_log_{VARIANT_TO_RUN}.txt"
    log = open(str(log_path), "w", encoding="utf-8")

    def _p(msg: object = "") -> None:
        print(msg)
        log.write(str(msg) + "\n")
        log.flush()

    _p("Pipeline 1 Deep Ablation — Shared XGBoost Splits")
    _p("=" * 70)
    _p(f"Variant           : {VARIANT_TO_RUN}")
    _p(f"Data path         : {DATA_PATH}")
    _p(f"XGB config splits : {XGB_CONFIG_DIR}")
    _p(f"Results root      : {RESULTS_ROOT}")
    _p(f"Device            : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    use_cnn_gru = needs_cnn_gru(VARIANT_TO_RUN)

    _p("\nLoading dataframe...")
    df_full = load_base_df(DATA_PATH)
    _p(f"Rows after base filter: {len(df_full):,}")

    _p("\nLoading XGBoost row-ID splits...")
    ids = load_row_ids(XGB_CONFIG_DIR)
    df_train = subset_by_orig_ids(df_full, ids["train"])
    df_val = subset_by_orig_ids(df_full, ids["val"])
    df_test_target = subset_by_orig_ids(df_full, ids["test_target"])
    df_test_full = subset_by_orig_ids(df_full, ids["test_full"])
    assert_disjoint_by_orig_id(df_train, df_val, df_test_full)
    _p(
        f"Train: {len(df_train):,} | Val: {len(df_val):,} | "
        f"Target test: {len(df_test_target):,} | Full test: {len(df_test_full):,}"
    )

    orig_to_pos = pd.Series(np.arange(len(df_full)), index=df_full["__orig_row_id"].values)
    pos_train = orig_to_pos.loc[df_train["__orig_row_id"].values].values.astype(np.int64)
    pos_val = orig_to_pos.loc[df_val["__orig_row_id"].values].values.astype(np.int64)
    pos_test_target = orig_to_pos.loc[df_test_target["__orig_row_id"].values].values.astype(np.int64)
    pos_test_full = orig_to_pos.loc[df_test_full["__orig_row_id"].values].values.astype(np.int64)

    cache_tag = f"base{len(df_full)}"
    base_cards = base_seqs = base_lens = None

    if use_cnn_gru:
        _p("\nBuilding/loading card tensors...")
        base_cards = build_or_load_card_tensors(df_full, cache_tag)
        _p("\nBuilding/loading action sequences...")
        base_seqs, base_lens = build_or_load_sequences(df_full, cache_tag)

    _p("\nPreparing tabular features...")
    X_train_df, y_train = select_tabular_features(df_train, VARIANT_TO_RUN)
    X_val_df, y_val = select_tabular_features(df_val, VARIANT_TO_RUN)
    X_target_df, y_target = select_tabular_features(df_test_target, VARIANT_TO_RUN)
    X_full_df, y_full_test = select_tabular_features(df_test_full, VARIANT_TO_RUN)

    tab_cols = X_train_df.columns.tolist()
    X_val_df = X_val_df.reindex(columns=tab_cols, fill_value=0)
    X_target_df = X_target_df.reindex(columns=tab_cols, fill_value=0)
    X_full_df = X_full_df.reindex(columns=tab_cols, fill_value=0)

    binary_cols = [c for c in tab_cols if X_train_df[c].nunique(dropna=True) <= 2]
    cont_cols = [c for c in tab_cols if c not in binary_cols]
    pre = ColumnTransformer(
        [
            ("cont", StandardScaler(), cont_cols),
            ("bin", "passthrough", binary_cols),
        ]
    )

    X_tab_train = pre.fit_transform(X_train_df).astype(np.float32)
    X_tab_val = pre.transform(X_val_df).astype(np.float32)
    X_tab_target = pre.transform(X_target_df).astype(np.float32)
    X_tab_full = pre.transform(X_full_df).astype(np.float32)

    lens_train = base_lens[pos_train] if base_lens is not None else np.zeros(len(df_train), dtype=np.int64)
    lens_val = base_lens[pos_val] if base_lens is not None else np.zeros(len(df_val), dtype=np.int64)
    lens_target = base_lens[pos_test_target] if base_lens is not None else np.zeros(len(df_test_target), dtype=np.int64)
    lens_full = base_lens[pos_test_full] if base_lens is not None else np.zeros(len(df_test_full), dtype=np.int64)

    _p(f"Tabular features: {len(tab_cols)} ({len(cont_cols)} continuous, {len(binary_cols)} binary)")
    _p(
        f"Train bluff: {(y_train == 1).mean():.1%} | "
        f"Val bluff: {(y_val == 1).mean():.1%} | "
        f"Target test bluff: {(y_target == 1).mean():.1%} | "
        f"Full test bluff: {(y_full_test == 1).mean():.1%}"
    )

    loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=DATALOADER_WORKERS,
        pin_memory=(DATALOADER_WORKERS > 0),
    )

    train_loader = DataLoader(
        PokerDataset(base_cards, base_seqs, pos_train, X_tab_train, lens_train, y_train, use_cnn_gru),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        PokerDataset(base_cards, base_seqs, pos_val, X_tab_val, lens_val, y_val, use_cnn_gru),
        shuffle=False,
        **loader_kwargs,
    )
    target_loader = DataLoader(
        PokerDataset(base_cards, base_seqs, pos_test_target, X_tab_target, lens_target, y_target, use_cnn_gru),
        shuffle=False,
        **loader_kwargs,
    )
    full_loader = DataLoader(
        PokerDataset(base_cards, base_seqs, pos_test_full, X_tab_full, lens_full, y_full_test, use_cnn_gru),
        shuffle=False,
        **loader_kwargs,
    )

    model = build_model(VARIANT_TO_RUN, tabular_dim=len(tab_cols)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=10,
        min_lr=LEARNING_RATE * 0.05,
    )

    if USE_POS_WEIGHT:
        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device))
    else:
        crit = nn.BCEWithLogitsLoss()

    _p(f"\nModel parameters: {n_params:,}")
    _p(f"{'Epoch':<7} {'Train Loss':<13} {'Val Loss':<12} {'Val AUC'}")
    _p("-" * 50)

    best_auc = -1.0
    best_epoch = 0
    patience_ctr = 0
    best_state = None
    train_losses, val_losses, val_aucs = [], [], []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_epoch(model, train_loader, opt, crit, device)
        vl_loss, vl_auc, _, _ = eval_epoch(model, val_loader, crit, device)
        sched.step(vl_auc)

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        val_aucs.append(vl_auc)

        marker = ""
        if vl_auc > best_auc:
            best_auc = vl_auc
            best_epoch = epoch
            patience_ctr = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = " * best"
        else:
            patience_ctr += 1

        _p(f"{epoch:<7} {tr_loss:<13.4f} {vl_loss:<12.4f} {vl_auc:.4f}{marker}")

        if patience_ctr >= EARLY_STOPPING_PATIENCE:
            _p(f"\nEarly stopping at epoch {epoch}")
            break

    elapsed = time.time() - t0

    if best_state is None:
        raise RuntimeError("Training finished without a best model state. Check validation labels/probabilities.")

    model.load_state_dict(best_state)

    _, _, val_probs, val_labels = eval_epoch(model, val_loader, crit, device)
    opt_thr = find_opt_threshold(val_labels, val_probs)

    _, target_auc, target_probs, target_labels = eval_epoch(model, target_loader, crit, device)
    _, full_auc, full_probs, full_labels = eval_epoch(model, full_loader, crit, device)

    target_bet = df_test_target["river_effective_bet_amount_bb"].values.astype(float)
    target_pot = df_test_target["pot_river_bb"].values.astype(float)
    full_bet = df_test_full["river_effective_bet_amount_bb"].values.astype(float)
    full_pot = df_test_full["pot_river_bb"].values.astype(float)

    target_metrics = compute_metrics_from_probs(target_probs, target_labels, opt_thr, target_bet, target_pot)
    full_metrics = compute_metrics_from_probs(full_probs, full_labels, opt_thr, full_bet, full_pot)

    _p(f"\nBest epoch: {best_epoch} | Val AUC: {best_auc:.4f}")
    _p(
        f"Target AUC: {target_metrics['auc']:.4f} | "
        f"Target F1 tuned: {target_metrics['f1_tuned']:.4f} | "
        f"Target lenient EV: {target_metrics['lenient_bb100_default']:+.2f}"
    )
    _p(
        f"Full   AUC: {full_metrics['auc']:.4f} | "
        f"Full   F1 tuned: {full_metrics['f1_tuned']:.4f} | "
        f"Full   lenient EV: {full_metrics['lenient_bb100_default']:+.2f}"
    )
    _p(f"Training time: {elapsed / 60:.1f} min")

    _p("\nTarget test classification report:")
    _p(classification_report(target_labels, (target_probs >= opt_thr).astype(int), target_names=["value", "bluff"], zero_division=0))
    _p("\nFull test classification report:")
    _p(classification_report(full_labels, (full_probs >= opt_thr).astype(int), target_names=["value", "bluff"], zero_division=0))

    np.save(str(out_dir / "val_probs.npy"), val_probs)
    np.save(str(out_dir / "val_labels.npy"), val_labels)
    np.save(str(out_dir / "target_probs.npy"), target_probs)
    np.save(str(out_dir / "target_labels.npy"), target_labels)
    np.save(str(out_dir / "full_probs.npy"), full_probs)
    np.save(str(out_dir / "full_labels.npy"), full_labels)

    save_predictions(out_dir / "val_predictions.csv", df_val, val_labels, val_probs, opt_thr, "val")
    save_predictions(out_dir / "test_predictions_target.csv", df_test_target, target_labels, target_probs, opt_thr, "target")
    save_predictions(out_dir / "test_predictions_full.csv", df_test_full, full_labels, full_probs, opt_thr, "full")

    torch.save(
        {
            "model_state_dict": best_state,
            "tabular_features": tab_cols,
            "variant": VARIANT_TO_RUN,
            "best_epoch": best_epoch,
            "val_auc": best_auc,
            "target_auc": target_auc,
            "full_auc": full_auc,
            "xgb_config": XGB_CONFIG,
            "xgb_seed": XGB_SEED,
        },
        str(out_dir / "model.pt"),
    )

    save_training_curve(train_losses, val_losses, val_aucs, out_dir, VARIANT_TO_RUN)
    save_ev_curves_from_probs(target_probs, target_labels, target_bet, target_pot, out_dir, f"Target-domain — {VARIANT_TO_RUN}", "target")
    save_ev_curves_from_probs(full_probs, full_labels, full_bet, full_pot, out_dir, f"Full-domain — {VARIANT_TO_RUN}", "full")

    result = {
        "variant": VARIANT_TO_RUN,
        "xgb_seed": XGB_SEED,
        "xgb_config": XGB_CONFIG,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_test_target": len(df_test_target),
        "n_test_full": len(df_test_full),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "val_auc": round(float(best_auc), 4),
        "opt_threshold": round(float(opt_thr), 3),
        "train_mins": round(float(elapsed / 60), 2),
    }
    result.update({f"target_{k}": v for k, v in target_metrics.items()})
    result.update({f"full_{k}": v for k, v in full_metrics.items()})

    with open(str(out_dir / "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    master_path = RESULTS_ROOT / "master_results.csv"
    row = pd.DataFrame([result])
    if master_path.exists():
        existing = pd.read_csv(str(master_path))
        existing = existing[existing["variant"] != VARIANT_TO_RUN]
        pd.concat([existing, row], ignore_index=True).to_csv(str(master_path), index=False)
    else:
        row.to_csv(str(master_path), index=False)

    _p(f"\nOutputs saved -> {out_dir}")
    _p(f"Master CSV    -> {master_path}")
    _p("Done.")
    log.close()


if __name__ == "__main__":
    main()
