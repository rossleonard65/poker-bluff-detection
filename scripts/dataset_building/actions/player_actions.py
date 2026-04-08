import os
import re
from datetime import datetime
from multiprocessing import Pool, cpu_count
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from helpers import *

RAW_PHH_FOLDER = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\raw\handhq"
ACTIONS_FOLDER_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\actions"

BATCH_SIZE = 50000

STAT_COLUMNS = [
    "total_hands", "vpip_counter",
    "aggression_frequency_numerator", "aggression_frequency_denominator",
    "preflop_aggression_frequency_numerator", "flop_aggression_frequency_numerator", "turn_aggression_frequency_numerator", "river_aggression_frequency_numerator",
    "preflop_aggression_frequency_denominator", "flop_aggression_frequency_denominator", "turn_aggression_frequency_denominator", "river_aggression_frequency_denominator",   
    "fold_preflop", "fold_to_open_preflop",
    "fold_after_2betting_preflop", "fold_after_calling_2bet_preflop",
    "fold_after_3betting_preflop", "fold_after_calling_3bet_preflop",
    "fold_after_4betting_preflop", "fold_after_calling_4bet_preflop",
    "fold_after_5betting_plus_preflop", "fold_after_calling_5bet_preflop",
    "faced_2bet_preflop", "faced_3bet_preflop",
    "faced_4bet_preflop", "faced_5bet_plus_preflop",
    "limp_preflop", "limp_fold_preflop", "limp_call_preflop", "limp_raise_preflop",
    "bb_check_preflop", "bb_raise_preflop",
    "defended_bb_preflop", "option_to_defend_bb_preflop",
    "call_2bet_preflop", "call_3bet_preflop",
    "call_4bet_preflop", "call_5bet_plus_preflop",
    "attempted_steal", "folded_to_steal", "faced_attempt_to_steal",
    "2bet_preflop", "3bet_preflop", "4bet_preflop",
    "5bet_plus_preflop", "allin_preflop",
    "saw_flop",
    "fold_flop", "fold_to_cbet_flop", "fold_to_raise_flop", "fold_to_donk_bet_flop",
    "check_flop", "checked_cbet_option_flop",
    "call_flop", "check_call_flop",
    "bet_flop", "c_bet_flop", "option_to_cbet_flop",
    "donk_bet_flop", "option_to_donk_bet_flop",
    "raise_flop", "check_raise_flop", "allin_flop",
    "saw_turn",
    "fold_turn", "fold_to_cbet_turn", "fold_to_raise_turn", "fold_to_donk_bet_turn",
    "check_turn", "checked_cbet_option_turn",
    "call_turn", "check_call_turn",
    "bet_turn", "c_bet_turn", "option_to_cbet_turn",
    "donk_bet_turn", "option_to_donk_bet_turn",
    "raise_turn", "check_raise_turn", "allin_turn",
    "saw_river",
    "fold_river", "fold_to_cbet_river", "fold_to_raise_river", "fold_to_donk_bet_river",
    "check_river", "checked_cbet_option_river",
    "call_river", "check_call_river",
    "bet_river", "c_bet_river", "option_to_cbet_river",
    "donk_bet_river", "option_to_donk_bet_river",
    "raise_river", "check_raise_river", "allin_river",
    "went_to_showdown", "split_pot_at_showdown", "won_at_showdown"
]
print(f"Columns needed: {len(STAT_COLUMNS)+2}")

PARQUET_SCHEMA = pa.schema([
    pa.field("player_id", pa.string()),
    pa.field("timestamp", pa.timestamp("ns")),
] + [pa.field(col, pa.int64()) for col in STAT_COLUMNS])


HAND_BLOCK_PATTERN = re.compile(r'\[\d+\]\n')


def flush_batch(batch, writer, output_path):
    df = pd.DataFrame(batch)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    for col in STAT_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    df = df[["player_id", "timestamp"] + STAT_COLUMNS]
    table = pa.Table.from_pandas(df, schema=PARQUET_SCHEMA, preserve_index=False)

    if writer is None:
        writer = pq.ParquetWriter(output_path, PARQUET_SCHEMA)

    writer.write_table(table)
    return writer


def process_folder(folder):
    folder_path = os.path.join(RAW_PHH_FOLDER, folder)

    if not os.path.isdir(folder_path):
        return

    print(f"[{os.getpid()}] Starting: {folder}")

    source = folder.split("-")[0]
    subfolders = [f.path for f in os.scandir(folder_path) if f.is_dir()]
    phh_folder = subfolders[0]
    stake = os.path.basename(phh_folder)
    output_path = os.path.join(ACTIONS_FOLDER_PATH, f"{source}_{stake}.parquet")


    if os.path.exists(output_path):
        
        print(f"File already exists: {output_path}")
        print("Assuming data is already collated - skipping.\n")
        return
    
    
    writer = None
    batch = []
    total_rows = 0

    for phh_file in os.listdir(phh_folder):
        with open(os.path.join(phh_folder, phh_file), 'r') as f:
            content = f.read()

        hand_blocks = HAND_BLOCK_PATTERN.split(content)[1:]

        for hand in hand_blocks:
            
            features = hand.split("\n")
            hand_feature_set = {}

            for feat in features:
                clean_feature = feat.strip()
                if clean_feature:
                    key_value = clean_feature.split(" = ")
                    key = key_value[0]
                    value = key_value[1]
                    hand_feature_set[key] = parse_maybe_list(value)

            actions = hand_feature_set.get("actions")
            players = hand_feature_set.get("players")
            stacks = hand_feature_set.get("starting_stacks")
            blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
            antes = hand_feature_set.get("antes")

            try:
                all_stats = process_all_actions(actions, players, stacks, blinds_or_straddles, antes)

                day = hand_feature_set.get("day")
                month = hand_feature_set.get("month")
                year = hand_feature_set.get("year")
                time = hand_feature_set.get("time")
                time_tokens = time.split(":")
                timestamp = datetime(int(year), int(month), int(day), int(time_tokens[0]), int(time_tokens[1]), int(time_tokens[2]))

                for player_id, stats in all_stats.items():
                    row = {
                        "player_id": player_id,
                        "timestamp": timestamp,
                    }
                    row.update(stats)
                    batch.append(row)

                if len(batch) >= BATCH_SIZE:
                    writer = flush_batch(batch, writer, output_path)
                    total_rows += len(batch)
                    print(f"[{os.getpid()}] {folder}: flushed {total_rows} rows")
                    batch = []

            except Exception as e:
                hand_id = hand_feature_set.get("hand")
                print(f"Error processing hand: {hand_id}, from file: {phh_file}, with error: {e}")
                
            
    if batch:
        writer = flush_batch(batch, writer, output_path)
        total_rows += len(batch)

    if writer:
        writer.close()

    print(f"[{os.getpid()}] Done: {folder} — {total_rows} rows written")


def construct_full_player_dataset():
    os.makedirs(ACTIONS_FOLDER_PATH, exist_ok=True)

    folders = [f for f in os.listdir(RAW_PHH_FOLDER)
               if os.path.isdir(os.path.join(RAW_PHH_FOLDER, f))
               and "PTY" in f]
    print(f"Folders to process: {len(folders)}")
    
    n_workers = min(cpu_count(), len(folders))
    print(f"Processing {len(folders)} folders across {n_workers} workers")

    with Pool(processes=n_workers) as pool:
        pool.map(process_folder, folders)


if __name__ == "__main__":
    construct_full_player_dataset()