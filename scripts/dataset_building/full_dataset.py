import os, sys
import pandas as pd

MAIN_DF = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\hand.parquet"
METRICS_FOLDER_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\metrics"
OUTPUT_DF = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_raw.parquet"


METRICS_PLAYER_ID_COL = "player_id" 

METRIC_COLS = [
    "VPIP", "PFR", "AF",
    "total_hands", "total_hands_won_pct", "wtsd_pct", "won_sd_pct",
    "limp_pct", "3bet_pct", "4bet_pct",
    "bb_defend_pct", "steal_pct", "fold_to_steal", 
    "cbet_flop_pct", "check_raise_flop_pct", "fold_to_cbet_flop_pct", "donk_bet_flop_pct",
    "cbet_turn_pct",  "fold_to_cbet_turn_pct", "cbet_river_pct"
]


def format_stakes(stakes):
    """Convert stakes like '4.0' -> '4', '0.25' -> '0.25'"""
    return str(stakes).rstrip('0').rstrip('.')


def load_metrics_file(source, stakes):
    """Load the correct metrics parquet file for a given source and stakes."""
    stakes_clean = format_stakes(stakes)
    filename = f"{source}_{stakes_clean}.parquet"
    
    filepath = os.path.join(METRICS_FOLDER_PATH, filename)
    

    if not os.path.exists(filepath):
        print(f"[WARNING] Metrics file not found: {filepath}")
        return None

    return pd.read_parquet(filepath).set_index(METRICS_PLAYER_ID_COL)


def lookup_player_metrics(metrics_df, player_id, prefix):
    """
    Given a metrics dataframe (indexed by player ID), look up a player
    and return a dict of prefixed metric columns e.g. {"hero_VPIP": 0.45, ...}
    """
    
    if metrics_df is None or player_id not in metrics_df.index:
        return {f"{prefix}_{col}": None for col in METRIC_COLS}

    row = metrics_df.loc[player_id]
    return {f"{prefix}_{col}": row[col] for col in METRIC_COLS}


def main():
    df = pd.read_parquet(MAIN_DF)

    # Initialise new columns with None
    for col in METRIC_COLS:
        df[f"hero_{col}"] = None
        df[f"villain_{col}"] = None

    # Group by source and stakes to avoid re-opening the same file repeatedly
    for (source, stakes), group in df.groupby(["source", "stakes"]):

        metrics_df = load_metrics_file(source, stakes)
                
        hero_records = []
        villain_records = []

        for idx, row in group.iterrows():
            
            hero_id = row["hero_id"].replace("'", "")
            villain_id = row["villain_id"].replace("'", "")
            
            hero_metrics = lookup_player_metrics(metrics_df, hero_id, "hero")
            villain_metrics = lookup_player_metrics(metrics_df, villain_id, "villain")
            
            hero_records.append((idx, hero_metrics))
            villain_records.append((idx, villain_metrics))
            
            
        # Assign back to the main df
        for idx, metrics in hero_records:
            for col, val in metrics.items():
                df.at[idx, col] = val

        for idx, metrics in villain_records:
            for col, val in metrics.items():
                df.at[idx, col] = val

        print(f"[DONE] source={source}, stakes={stakes}, rows={len(group)}")

    # Save the enriched dataframe
    df.to_parquet(OUTPUT_DF, index=False)
    print(f"\nSaved enriched dataframe to: {OUTPUT_DF}")
    
    
    
    
if __name__ == '__main__':
    
    main()