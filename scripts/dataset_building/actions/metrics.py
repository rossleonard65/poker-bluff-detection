import os
import sys
import pandas as pd
import numpy as np

from helpers import *


ACTIONS_FOLDER_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\actions"
METRICS_OUTPUT_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\player_metrics"



def safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    Calculates a percentage rate, returning NaN where the denominator is 0.
    NaN is the correct choice here - a player who never faced a 3bet 
    has no 3bet defence rate, which is different from 0%.
    """
    return np.where(denominator > 0, round((numerator / denominator) * 100, 3), np.nan)


def load_and_aggregate(actions_file_path):
        
    df = pd.read_parquet(actions_file_path)
    
    # Sum all count columns per player
    # This is the core aggregation - collapse all hands into one row per player
    stat_columns = [c for c in df.columns if c not in ("player_id", "timestamp")]
    aggregated = df.groupby("player_id")[stat_columns].sum().reset_index()

    print(f"Unique players: {len(aggregated):,}")

    return aggregated
    

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives percentage-based metrics from raw aggregated counts.
    """
    m = df.copy()

    # --- Preflop ---
    m["VPIP"]           = safe_rate(m["vpip_counter"],         m["total_hands"])
    m["PFR"]            = safe_rate(m["2bet_preflop"],         m["total_hands"])
    m["3bet_pct"]       = safe_rate(m["3bet_preflop"],         m["faced_2bet_preflop"])
    m["4bet_pct"]       = safe_rate(m["4bet_preflop"],         m["faced_3bet_preflop"])
    m["fold_to_3bet"]   = safe_rate(m["fold_after_2betting_preflop"], m["faced_3bet_preflop"])
    m["fold_to_4bet"]   = safe_rate(m["fold_after_3betting_preflop"], m["faced_4bet_preflop"])
    m["steal_pct"]      = safe_rate(m["attempted_steal"],      m["total_hands"])
    m["fold_to_steal"]  = safe_rate(m["folded_to_steal"],      m["faced_attempt_to_steal"])
    m["limp_pct"]       = safe_rate(m["limp_preflop"],         m["total_hands"])
    m["bb_defend_pct"]  = safe_rate(m["defended_bb_preflop"],  m["option_to_defend_bb_preflop"])

    # --- Flop ---
    m["cbet_flop_pct"]          = safe_rate(m["c_bet_flop"],           m["option_to_cbet_flop"])
    m["fold_to_cbet_flop_pct"]  = safe_rate(m["fold_to_cbet_flop"],    m["saw_flop"])
    m["donk_bet_flop_pct"]      = safe_rate(m["donk_bet_flop"],        m["option_to_donk_bet_flop"])
    m["check_raise_flop_pct"]   = safe_rate(m["check_raise_flop"],     m["saw_flop"])

    # --- Turn ---
    m["cbet_turn_pct"]          = safe_rate(m["c_bet_turn"],           m["option_to_cbet_turn"])
    m["fold_to_cbet_turn_pct"]  = safe_rate(m["fold_to_cbet_turn"],    m["saw_turn"])
    m["donk_bet_turn_pct"]      = safe_rate(m["donk_bet_turn"],        m["option_to_donk_bet_turn"])
    m["check_raise_turn_pct"]   = safe_rate(m["check_raise_turn"],     m["saw_turn"])

    # --- River ---
    m["cbet_river_pct"]         = safe_rate(m["c_bet_river"],          m["option_to_cbet_river"])
    m["fold_to_cbet_river_pct"] = safe_rate(m["fold_to_cbet_river"],   m["saw_river"])
    m["donk_bet_river_pct"]     = safe_rate(m["donk_bet_river"],       m["option_to_donk_bet_river"])
    m["check_raise_river_pct"]  = safe_rate(m["check_raise_river"],    m["saw_river"])

    # --- Showdown ---
    m["wtsd_pct"]       = safe_rate(m["went_to_showdown"],     m["saw_flop"])
    m["won_sd_pct"]     = safe_rate(m["won_at_showdown"],      m["went_to_showdown"])

    return m




def main():

    for actions_file in os.listdir(ACTIONS_FOLDER_PATH):
        
        full_path = os.path.join(ACTIONS_FOLDER_PATH, actions_file)
        
        aggregated = load_and_aggregate(full_path)
        metrics = compute_metrics(aggregated)
        
        output_path = os.path.join(METRICS_OUTPUT_PATH, actions_file)
        
        metrics.to_parquet(output_path, index=False)
        
        print(f"\nWritten player metrics to {output_path}")
        print(f"Columns: {list(metrics.columns)}")

    return


if __name__ == '__main__':
    main()