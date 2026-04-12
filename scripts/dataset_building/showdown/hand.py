import pandas as pd
from tqdm import tqdm

from helpers import *



PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\player.parquet"
HAND_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\hand.parquet"
  
  
                      
def construct_showdown_hand_dataset():
    
    hand_level_dataset = []
    
    print("Loading data...")
    player_df = pd.read_parquet(PLAYER_LEVEL_DATASET_PATH)
    print(f"Size of player df: {len(player_df)}")
        
    print("Grouping players...")
    grouped_players = player_df.groupby(["hand_id", "table_name", "source", "bb_dollar", "time", "day", "month", "year"])
    
    print(f"Number of hands: {len(grouped_players)}")
    
    """
    Extract only the hands where there is a bet on the river and we are deciding to call or fold. 
    I.e, remove hands that have the following actions (bare in mind, this dataset contains only showdown hands)
        - Check, check
        - Bet, Raise, ...
        
    We only want:
        - Check, bet, (model decision to call or fold)
        - Bet, (model decision to call or fold)
        
    We also only want 2 player hands - must be heads up on the river
    """
    
    print("Processing hands...")
    for hand in tqdm(grouped_players):
              
        hand_id = hand[0]
        rows = hand[1]

        if len(rows) == 2:
            # Head up
            all_players_river_actions = rows["action_river"].tolist()
            positions = rows["position"].tolist()
            
            # Need to check to see if this is the action sequence we want
            is_target_hand, hero_position, villain_position = parse_river_action(all_players_river_actions, positions)
            
            if is_target_hand:
                hand_level_row = convert_to_hand_data(rows, hero_position, villain_position)
                
                if hand_level_row:
                    hand_level_dataset.append(hand_level_row)
                    

    print(f"Saving Hand-Level dataset to: '{HAND_LEVEL_DATASET_PATH}'")
    pd.DataFrame(hand_level_dataset).to_parquet(HAND_LEVEL_DATASET_PATH, index=False)
    
    
if __name__ == "__main__":
    construct_showdown_hand_dataset()