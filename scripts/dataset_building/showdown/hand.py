import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from pathlib import Path
from helpers import *




ROOT = Path(__file__).resolve().parents[3]  # go up to repo root

ALL_SHOWDOWN_HANDS = ROOT / "data" / "showdown"
PLAYER_LEVEL_DATASET_PATH = ROOT / "data" / "tabular" / "showdown" / "player.parquet"
HAND_LEVEL_DATASET_PATH = ROOT / "data" / "tabular" / "showdown" / "hand.parquet"

CHUNK_SIZE = 50_000


def construct_showdown_hand_dataset():
    
    hand_level_dataset = []
    parquet_writer = None
    hand_count = 0

    print("Loading data...")
    player_df = pd.read_parquet(PLAYER_LEVEL_DATASET_PATH)
    print(f"Size of player df: {len(player_df)}")
        
    print("Grouping players...")
    grouped_players = player_df.groupby(
        ["hand_id", "table_name", "source", "bb_dollar", "time", "day", "month", "year"]
    )
    
    print(f"Number of hands: {len(grouped_players)}")
    
    print("Processing hands...")
    for hand in tqdm(grouped_players):
              
        hand_id = hand[0]
        rows = hand[1]

        if len(rows) == 2:
            # Head up
            all_players_river_actions = rows["action_river"].tolist()
            positions = rows["position"].tolist()
            
            is_target_hand, hero_position, villain_position = parse_river_action(
                all_players_river_actions, positions
            )
            
            if is_target_hand:
                hand_level_row = convert_to_hand_data(
                    rows, hero_position, villain_position
                )
                
                if hand_level_row:
                    hand_level_dataset.append(hand_level_row)
                    hand_count += 1

        # CHUNK WRITE (same pattern as player.py)
        if len(hand_level_dataset) >= CHUNK_SIZE:
            chunk_df = pd.DataFrame(hand_level_dataset)
            table = pa.Table.from_pandas(chunk_df, preserve_index=False)

            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(
                    HAND_LEVEL_DATASET_PATH, table.schema
                )

            parquet_writer.write_table(table)
            hand_level_dataset = []  # clear buffer

    #  write remaining rows
    if hand_level_dataset:
        chunk_df = pd.DataFrame(hand_level_dataset)
        table = pa.Table.from_pandas(chunk_df, preserve_index=False)

        if parquet_writer is None:
            parquet_writer = pq.ParquetWriter(
                HAND_LEVEL_DATASET_PATH, table.schema
            )

        parquet_writer.write_table(table)

    if parquet_writer:
        parquet_writer.close()

    print(f"Saved {hand_count} hands")
    print(f"Saved Hand-Level dataset to: '{HAND_LEVEL_DATASET_PATH}'")


if __name__ == "__main__":
    construct_showdown_hand_dataset()