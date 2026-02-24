import json
import os
import re
import pandas as pd

from helpers import *


RAW_PHH_FOLDER = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\raw\handhq"
ALL_SHOWDOWN_HANDS = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\showdown"
PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\player.parquet"
METRIC_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\metric.parquet"
HAND_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\hand.parquet"


                      
def construct_showdown_hand_dataset():
    
    hand_level_dataset = []
    
    print("Loading data...")
    player_df = pd.read_parquet(PLAYER_LEVEL_DATASET_PATH)
    print(f"Size of player df: {len(player_df)}")
    
    print("Grouping players...")
    grouped_players = player_df.groupby("hand")
    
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
    for hand in grouped_players:
        
        hand_counts = 0
        no_bet = 0
        action_wrong = 0
        not_heads_up = 0
              
        hand_id = hand[0]
        rows = hand[1]

        
        if len(rows) == 2:
            # Head up
            
            all_river_actions = rows["river"]
            
            # Need to filter out bet-raise hands, as we only want bet-call hands
            bet = False
            for player_actions in all_river_actions:
                for action in player_actions:

                    if bet and "bet" in action:
                        bet = False
                        action_wrong += 1
                        break
                    
                    if "bet" in action:
                        bet = True
            

            if not bet:
                no_bet += 1
                continue
            else:
                
                hand_counts += 1
                
                hand_level_row = convert_to_hand_data(rows)
                
                if hand_level_row:
                    hand_level_dataset.append(hand_level_row)
    
        else:
            not_heads_up += 1
            
    print(f"Number of hands: {hand_counts}")
    print(f"Number of not_heads_up: {not_heads_up}")
    print(f"Number of action_wrong: {action_wrong}")
    print(f"Number of no_bet: {no_bet}")
    print("\n")
    print(f"Saving Hand-Level dataset to: '{HAND_LEVEL_DATASET_PATH}'")
    pd.DataFrame(hand_level_dataset).to_parquet(HAND_LEVEL_DATASET_PATH, index=False)
    
    
if __name__ == "__main__":
    construct_showdown_hand_dataset()