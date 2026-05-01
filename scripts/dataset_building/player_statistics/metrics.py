import os
import sys
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from helpers import *


ROOT = Path(__file__).resolve().parents[3] 

RAW_PHH_FOLDER = ROOT / "data" / "raw" / "handhq"
ACTIONS_FOLDER_PATH = ROOT / "data" / "tabular" / "actions"
METRICS_OUTPUT_PATH = ROOT / "data" / "tabular" / "metrics"



def safe_rate(numerator: pd.Series, denominator: pd.Series, percentage: bool = True) -> pd.Series:
    """
    Calculates a percentage rate, returning NaN where the denominator is 0.
    NaN is the correct choice here - a player who never faced a 3bet 
    has no 3bet defence rate, which is different from 0%.
    """
    if percentage:
        return np.where(denominator > 0, round((numerator / denominator) * 100, 3), np.nan)
    else:
        return np.where(denominator > 0, round((numerator / denominator), 1), np.nan)
        

def load_and_aggregate(actions_file_path):
    
    parquet_file = pq.ParquetFile(actions_file_path)
    
    stat_columns = None
    aggregated = None

    for batch in parquet_file.iter_batches(batch_size=100_000):
        chunk = batch.to_pandas()

        if stat_columns is None:
            stat_columns = [c for c in chunk.columns if c not in ("player_id", "timestamp")]

        chunk_agg = chunk.groupby("player_id")[stat_columns].sum()

        if aggregated is None:
            aggregated = chunk_agg
        else:
            # Add the chunk's counts to the running total
            aggregated = aggregated.add(chunk_agg, fill_value=0)

    aggregated = aggregated.reset_index()
    print(f"Unique players: {len(aggregated):,}")
    
    return aggregated
    

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives percentage-based metrics from raw aggregated counts.
    """
    m = df.copy()

    # --- Preflop ---
    m["VPIP"]                   = safe_rate(m["vpip_counter"],                    m["total_hands"])
    all_raises = m["2bet_preflop"] + m["3bet_preflop"] + m["4bet_preflop"] + m["5bet_plus_preflop"]
    m["PFR"]                    = safe_rate(all_raises,                           m["total_hands"])
    m["AF"]                     = safe_rate(m["AF_numerator"],                    m["AF_denominator"], percentage=False)
    m["3bet_pct"]               = safe_rate(m["3bet_preflop"],                    m["faced_2bet_preflop"])
    m["4bet_pct"]               = safe_rate(m["4bet_preflop"],                    m["faced_3bet_preflop"])
    m["fold_to_3bet"]           = safe_rate(m["fold_after_2betting_preflop"],     m["faced_3bet_preflop"])
    m["fold_to_4bet"]           = safe_rate(m["fold_after_3betting_preflop"],     m["faced_4bet_preflop"])
    m["steal_pct"]              = safe_rate(m["attempted_steal"],                 m["option_to_attempt_steal"])
    m["fold_to_steal"]          = safe_rate(m["folded_to_steal"],                 m["faced_attempt_to_steal"])
    m["limp_pct"]               = safe_rate(m["limp_preflop"],                    m["total_hands"])
    m["bb_defend_pct"]          = safe_rate(m["defended_bb_preflop"],             m["option_to_defend_bb_preflop"])

    # --- Flop ---
    m["cbet_flop_pct"]          = safe_rate(m["c_bet_flop"],                      m["option_to_cbet_flop"])
    m["fold_to_cbet_flop_pct"]  = safe_rate(m["fold_to_cbet_flop"],               m["faced_cbet_flop"])
    m["donk_bet_flop_pct"]      = safe_rate(m["donk_bet_flop"],                   m["option_to_donk_bet_flop"])
    m["check_raise_flop_pct"]   = safe_rate(m["check_raise_flop"],                m["checked_and_faced_bet_flop"])

    # --- Turn ---
    m["cbet_turn_pct"]          = safe_rate(m["c_bet_turn"],                      m["option_to_cbet_turn"])
    m["fold_to_cbet_turn_pct"]  = safe_rate(m["fold_to_cbet_turn"],               m["faced_cbet_turn"])
    m["donk_bet_turn_pct"]      = safe_rate(m["donk_bet_turn"],                   m["option_to_donk_bet_turn"])
    m["check_raise_turn_pct"]   = safe_rate(m["check_raise_turn"],                m["checked_and_faced_bet_turn"])

    # --- River ---
    m["cbet_river_pct"]         = safe_rate(m["c_bet_river"],                     m["option_to_cbet_river"])
    m["fold_to_cbet_river_pct"] = safe_rate(m["fold_to_cbet_river"],              m["faced_cbet_river"])
    m["donk_bet_river_pct"]     = safe_rate(m["donk_bet_river"],                  m["option_to_donk_bet_river"])
    m["check_raise_river_pct"]  = safe_rate(m["check_raise_river"],               m["checked_and_faced_bet_river"])

    # --- Showdown ---
    m["total_hands_won_pct"]    = safe_rate(m["total_hands_won"],                 m["total_hands"])
    m["wtsd_pct"]               = safe_rate(m["went_to_showdown"],                m["saw_flop"])
    m["won_sd_pct"]             = safe_rate(m["won_at_showdown"],                 m["went_to_showdown"])

    return m




def main():

    for actions_file in os.listdir(ACTIONS_FOLDER_PATH):
        
        print(f"File: {actions_file}")
        
        full_path = os.path.join(ACTIONS_FOLDER_PATH, actions_file)
        
        aggregated = load_and_aggregate(full_path)
    
        metrics = compute_metrics(aggregated)
        
        output_path = os.path.join(METRICS_OUTPUT_PATH, actions_file)
        
        metrics.to_parquet(output_path, index=False)
        
        print(f"Written player metrics to {output_path}\n")

    return


if __name__ == '__main__':
    main()