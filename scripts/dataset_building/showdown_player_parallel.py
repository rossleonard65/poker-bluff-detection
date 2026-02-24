import json
import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

from helpers import *


ALL_SHOWDOWN_HANDS = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\showdown"
PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\player.parquet"


def process_file(file):
    """
    Worker function — processes a single JSON file and returns a list of player-level feature rows.
    """
    rows = []

    with open(f"{ALL_SHOWDOWN_HANDS}/{file}", "r") as f:
        content = json.load(f)

    source, bb_dollar = extract_info_from_filename(file)

    for section, hands in content.items():
        for hand in hands:

            features = hand.split("\n")
            hand_feature_set = {"source": source, "bb_dollar": bb_dollar}

            for feat in features:
                clean_feature = feat.strip()
                if clean_feature:
                    key_value = clean_feature.split(" = ")
                    key = key_value[0]
                    value = key_value[1]
                    hand_feature_set[key] = parse_maybe_list(value)

            active_player_features_rows = get_active_player_features(hand_feature_set)
            rows += active_player_features_rows

    print(f"Finished: {file} — {len(rows)} player rows")
    return rows


def construct_showdown_player_dataset():

    files = os.listdir(ALL_SHOWDOWN_HANDS)
    player_level_dataset = []

    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_file, file): file for file in files}

        for future in as_completed(futures):
            try:
                result = future.result()
                player_level_dataset += result
            except Exception as e:
                file = futures[future]
                print(f"Error processing {file}: {e}")

    print(f"Player count: {len(player_level_dataset)}")
    print(f"Saving Player-Level dataset to: '{PLAYER_LEVEL_DATASET_PATH}'")

    df = pd.DataFrame(player_level_dataset)
    print(df.head())
    df.to_parquet(PLAYER_LEVEL_DATASET_PATH, index=False)


if __name__ == "__main__":
    construct_showdown_player_dataset()