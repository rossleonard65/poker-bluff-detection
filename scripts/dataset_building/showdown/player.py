import json
import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from helpers import *


ALL_SHOWDOWN_HANDS = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\showdown"
PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\player.parquet"

CHUNK_SIZE = 50000  # number of player rows to accumulate before writing to parquet


def construct_showdown_player_dataset():
        
    player_level_dataset = []
    parquet_writer = None
    hand_count = 0
    player_count = 0

    for file in os.listdir(ALL_SHOWDOWN_HANDS):
        
        full_path = f"{ALL_SHOWDOWN_HANDS}/{file}"
        
        if not os.path.isfile(full_path):
            continue
        
        print(f"Processing file: {file}")
        
        with open(full_path, "r") as f:
            content = json.load(f)
        
        source, bb_dollar = extract_info_from_filename(file)
        
        for source_file, hands in tqdm(content.items()):
            for hand in hands:
                
                hand_count += 1
                
                features = hand.split("\n")
                
                hand_feature_set = {
                    "source": source,
                    "bb_dollar": bb_dollar,
                    "source_file": source_file
                }
                
                for f in features:
                    clean_feature = f.strip()
                    if clean_feature:   
                        key_value = clean_feature.split(" = ")
                        key = key_value[0]
                        value = key_value[1]
                        hand_feature_set[key] = parse_maybe_list(value)
                        
                active_player_features_rows = get_active_player_features(hand_feature_set)
                player_level_dataset += active_player_features_rows

                # once we hit the chunk size, flush to parquet and clear the buffer
                if len(player_level_dataset) >= CHUNK_SIZE:
                    chunk_df = pd.DataFrame(player_level_dataset)
                    table = pa.Table.from_pandas(chunk_df, preserve_index=False)

                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(PLAYER_LEVEL_DATASET_PATH, table.schema)
                    
                    parquet_writer.write_table(table)
                    player_count += len(player_level_dataset)
                    player_level_dataset = []  # clear the buffer

    # write any remaining rows that didn't fill a full chunk
    if player_level_dataset:
        chunk_df = pd.DataFrame(player_level_dataset)
        table = pa.Table.from_pandas(chunk_df, preserve_index=False)

        if parquet_writer is None:
            parquet_writer = pq.ParquetWriter(PLAYER_LEVEL_DATASET_PATH, table.schema)
        
        parquet_writer.write_table(table)
        player_count += len(player_level_dataset)

    if parquet_writer:
        parquet_writer.close()

    print(f"Hand count: {hand_count}")
    print(f"Player count: {player_count}")
    print(f"Saved Player-Level dataset to: '{PLAYER_LEVEL_DATASET_PATH}'")


if __name__ == "__main__":
    construct_showdown_player_dataset()