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
    "option_to_attempt_steal", "attempted_steal", "folded_to_steal", "faced_attempt_to_steal",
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
    "went_to_showdown", "split_pot_at_showdown", "won_at_showdown", "total_hands_won"
]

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


def process_file(args):
    """
    Processes a single .phhs file and returns a list of row dicts.
    Accepts a tuple of (phh_folder, phh_file) to be compatible with pool.map.
    """
    phh_folder, phh_file = args

    rows = []

    try:
        with open(os.path.join(phh_folder, phh_file), 'r') as f:
            content = f.read()
    except Exception as e:
        print(f"[{os.getpid()}] Failed to read file {phh_file}: {e}")
        return rows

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

        hand_id = hand_feature_set.get("hand")
            
        actions = hand_feature_set.get("actions")
        players = hand_feature_set.get("players")
        stacks = hand_feature_set.get("starting_stacks")
        blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
        antes = hand_feature_set.get("antes")

        try:
            all_stats = process_all_actions(actions, players, stacks, blinds_or_straddles, antes)
            
            if not all_stats:
                # Did not identify a winner - exclude this hand
                continue
            
            hand_id = hand_feature_set.get("hand")
            
            day = hand_feature_set.get("day")
            month = hand_feature_set.get("month")
            year = hand_feature_set.get("year")
            time = hand_feature_set.get("time")
            time_tokens = time.split(":")
            timestamp = datetime(int(year), int(month), int(day), int(time_tokens[0]), int(time_tokens[1]), int(time_tokens[2]))

            for player_id, stats in all_stats.items():
                row = {
                    "file": phh_file,
                    "hand_id": hand_id,
                    "player_id": player_id,
                    "timestamp": timestamp,
                }
                row.update(stats)
                rows.append(row)

        except Exception as e:
            print(f"[{os.getpid()}] Error processing hand: {hand_id}, from file: {phh_file}, with error: {e}")

    return rows


def process_folder(folder):
    """
    Processes all .phhs files in a folder, parallelising at the file level.
    The main process collects results from workers and handles all writing.
    """
    folder_path = os.path.join(RAW_PHH_FOLDER, folder)

    if not os.path.isdir(folder_path):
        return

    print(f"Starting: {folder}")

    source = folder.split("-")[0]
    subfolders = [f.path for f in os.scandir(folder_path) if f.is_dir()]
    phh_folder = subfolders[0]
    stake = os.path.basename(phh_folder)
    output_path = os.path.join(ACTIONS_FOLDER_PATH, f"{source}_{stake}.parquet")

    if os.path.exists(output_path):
        print(f"File already exists: {output_path} — skipping.\n")
        return

    phh_files = os.listdir(phh_folder)
    print(f"  {folder}: {len(phh_files)} files to process across {N_WORKERS} workers")

    # Build args list for each file
    file_args = [(phh_folder, phh_file) for phh_file in phh_files]

    writer = None
    batch = []
    total_rows = 0
    total_hands_excluded = 0

    with Pool(processes=N_WORKERS) as pool:
        # imap_unordered returns results as they complete, keeping memory usage low
        # since we process and flush each file's rows as they arrive rather than
        # waiting for all files to finish before writing
        for file_rows in pool.imap_unordered(process_file, file_args):
            batch.extend(file_rows)

            if len(batch) >= BATCH_SIZE:
                writer = flush_batch(batch, writer, output_path)
                total_rows += len(batch)
                print(f"  {folder}: flushed {total_rows} rows")
                batch = []

    # Flush any remaining rows
    if batch:
        writer = flush_batch(batch, writer, output_path)
        total_rows += len(batch)

    if writer:
        writer.close()

    print(f"Done: {folder} — {total_rows} rows written\n")


def construct_full_player_dataset():
    os.makedirs(ACTIONS_FOLDER_PATH, exist_ok=True)

    folders = [f for f in os.listdir(RAW_PHH_FOLDER)
               if os.path.isdir(os.path.join(RAW_PHH_FOLDER, f))]
    print(f"Folders to process: {len(folders)}")

    # Process folders sequentially - parallelism now happens within each folder
    for folder in folders:
        process_folder(folder)


# N_WORKERS is defined at module level so it is accessible inside worker processes
# without being passed as an argument to every function call.
# cpu_count() - 1 leaves one core free for the OS and the main writing process.
N_WORKERS = max(1, cpu_count() - 1)

if __name__ == "__main__":
    print(f"Using {N_WORKERS} worker processes")
    construct_full_player_dataset()