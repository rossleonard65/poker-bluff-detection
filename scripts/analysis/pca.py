import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
scaler = StandardScaler()

# Config
script_dir = Path(__file__).resolve().parent
DATA_PATH = script_dir.parent.parent / "data" / "modelling" / "dynamic_labelled_data.parquet"
SPLITS_DIR = DATA_PATH.parent
TRAIN_IDX_PATH = SPLITS_DIR / "v2" / "split_train_indices.npy"

MINIMUM_HAND_COUNT   = 100   # Ensure Player stats have large enough sample size
MARGINAL_HAND_WINDOW = 0.10  # Minimum gap between Hand Strength and Pot Odds for labelling, to ensure no marginals are in data
MINIMUM_POT_ODDS     = 0.15  # Ensure small river bets are not included in data

# Metadata columns to exclude 
METADATA_COLS = [
    "source", "source_file", "hand", "table",
    "time", "day", "month", "year",
    "hero_id", "villain_id",
    "hero_seat_number", "villain_seat_number"
]

LEAKAGE_COLS = [
    "villain_action_showdown", "hero_action_showdown",
    "pot_at_showdown", "pot_showdown_bb",
    "bet_type",
    "hero_total_hands_won_pct", "villain_total_hands_won_pct",
    "hero_won_sd_pct", "villain_won_sd_pct"
]
# Raw strings — not yet encoded (action lists and card strings)

RAW_STRING_COLS = [
    "cards_flop", "cards_turn", "cards_river",
    "villain_action_preflop", "villain_action_flop",
    "villain_action_turn", "villain_action_river",
    "hero_action_preflop", "hero_action_flop",
    "hero_action_turn", "hero_action_river",
    # %pot action lists — also raw lists, not yet encoded
    "villain_action_preflop_%pot", "villain_action_flop_%pot",
    "villain_action_turn_%pot", "villain_action_river_%pot",
    "hero_action_preflop_%pot", "hero_action_flop_%pot",
    "hero_action_turn_%pot", "hero_action_river_%pot",
    # Full action records
    "full_action_preflop",
    "full_action_flop",
    "full_action_turn",
    "full_action_river",
    "full_action_preflop_%pot",
    "full_action_flop_%pot",
    "full_action_turn_%pot",
    "full_action_river_%pot"
]
# Redundant columns with numeric versions already present

REDUNDANT_COLS = [
    # Raw stacks superseded by _bb versions
    "hero_starting_stack", "villain_starting_stack",
    # Raw pot values superseded by _bb versions
    "pot_at_preflop", "pot_at_flop",
    "pot_at_turn", "pot_at_river",
    "river_bet_amount",
    # Label/name strings superseded by numeric IDs
    "rule_name", "flop_rule_name", "turn_rule_name",
    "bet_bucket",
    # player_count is identical to active_player_count_preflop
    "player_count",
    # String action labels superseded by _numeric versions
    "first_action_preflop", "first_action_flop", "first_action_turn",
    # Aggressor raw player-ID strings — binary flags are the encoded versions
    "aggressor_preflop", "aggressor_flop", "aggressor_turn", "aggressor_river",
]

DUPLICATED_COLUMNS = [
    # EMHS - Represented by {street}_board_strength columns
    "emhs_rule_id", "flop_emhs_rule_id", "turn_emhs_rule_id",
]

UNIMPORTANT_FEATURES = [
    "hero_ante", "villain_ante",
    "hero_is_river_aggressor", "villain_is_river_aggressor"
]

LABEL_RELATED = [
    'hs', 'threshold', 'new_is_bluff', 'n_streets', 'range_size'
]

ONE_HOT_ENCODED = [
    "flop_flush_possible", "turn_flush_possible", "river_flush_possible", "flop_flush_draw",
    "flop_paired", "turn_paired", "river_paired", "board_trips", "straight_possible_turn",	"straight_possible_river",
    "river_is_broadway", "river_completes_flush", "river_completes_straight", "river_all_in", "check_raise_flop", "check_raise_turn",
    "villain_is_preflop_aggressor", "hero_is_preflop_aggressor", "villain_is_flop_aggressor", "hero_is_flop_aggressor", "villain_is_turn_aggressor", "hero_is_turn_aggressor"
]

ALL_EXCLUDE = METADATA_COLS + LEAKAGE_COLS + RAW_STRING_COLS + REDUNDANT_COLS + DUPLICATED_COLUMNS + UNIMPORTANT_FEATURES + LABEL_RELATED + ["old_is_bluff"] + ONE_HOT_ENCODED# This is old label

TARGET = "new_is_bluff"


def load_data():
    
    df = pd.read_parquet(DATA_PATH)
    n_raw = len(df)
    
    #######################################################################################
    # Apply dataset filter — must match exactly what is applied in all downstream scripts #
    #######################################################################################
    
    # Minimum hand played filter
    df = df[(df["hero_total_hands"] >= MINIMUM_HAND_COUNT) & (df["villain_total_hands"] >= MINIMUM_HAND_COUNT)].reset_index(drop=True)
    n_total_hand_filtered  = len(df)
    print(f"  {n_raw - n_total_hand_filtered:,} rows removed (Heror and Villain require 'total_hands' >= 100)")
    
    # Remove "obvious calls", where bluff/value decision does not matter (ie, hero is getting such a good price to call, that prediction does not matter)
    df = df[df["threshold"] >= MINIMUM_POT_ODDS].reset_index(drop=True)
    n_small_bets = len(df)
    print(f"  {n_total_hand_filtered - n_small_bets:,} more rows removed (Pot Odds < {MINIMUM_POT_ODDS} - easy call regardless of bluff/value prediction)")
    
    # Removing Marginal Hands
    df = df[(df["hs"] - df["threshold"]).abs() >= MARGINAL_HAND_WINDOW].reset_index(drop=True)
    n_marginal_removed = len(df)
    print(f"  {n_small_bets - n_marginal_removed:,} more rows removed (margin < {MARGINAL_HAND_WINDOW})")

    return df

def select_features(df: pd.DataFrame):

    y = df[TARGET]

    # Drop excluded columns and the target
    cols_to_drop = [c for c in ALL_EXCLUDE if c in df.columns] + [TARGET]
    print(f"Dropping {len(ONE_HOT_ENCODED)} columns")
    X = df.drop(columns=cols_to_drop)
    print(f"Columns remaining: {len(X.columns)}")
          
    return X, y



def main():

    df = load_data()
    
    X, y = select_features(df)
    
    X_scaled = scaler.fit_transform(X)

    idx_train = np.load(TRAIN_IDX_PATH)

    X_train = pd.DataFrame(X_scaled[idx_train], columns=X.columns)


    # Fit PCA with all components first
    pca = PCA()
    pca.fit(X_train)

    # Cumulative explained variance
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    # Plot to find the elbow
    plt.plot(range(1, len(cumvar) + 1), cumvar)
    plt.axhline(0.95, color='r', linestyle='--', label='95% threshold')
    plt.xlabel('Number of components')
    plt.ylabel('Cumulative explained variance')
    plt.legend()
    plt.show()

    # Find n_components for 95% variance
    n_components_95 = np.argmax(cumvar >= 0.95) + 1
    print(f"Components needed for 95% variance: {n_components_95}")


if __name__ == "__main__":
    
    main()