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



def construct_full_player_dataset():
    
    for folder in os.listdir(RAW_PHH_FOLDER):

        if os.path.isdir(f"{RAW_PHH_FOLDER}/{folder}"):
            
            print("="*80)
            print(f"Starting to process folder '{RAW_PHH_FOLDER}/{folder}'")
            print("="*80,'\n')
            
            
            source = folder.split("-")[0]  # The site which sourced this data (ABS/PS/FTP/etc.)

            subfolders = [f.path for f in os.scandir(f"{RAW_PHH_FOLDER}/{folder}") if f.is_dir()]
            phh_folder = subfolders[0] # This is just to extract the stake subfolder in each location
            
            stake = os.path.basename(phh_folder)

            for phh_file in os.listdir(f'{phh_folder}'):
                            
                print(f"Processing hand history file '{phh_file}'")
                
                with open(f'{phh_folder}/{phh_file}', 'r') as f:
                    content = f.read()
                    
                hand_blocks = re.split(r'\[\d+\]\n', content)
                
                for hand in hand_blocks:
                    features = hand.split("\n")
                    
                    hand_feature_set = {"source": source, "bb_dollar": stake}
                    for f in features:
                        clean_feature = f.strip()
                        if clean_feature:   
                            key_value = clean_feature.split(" = ")
                            key = key_value[0]
                            value = key_value[1]

                            hand_feature_set[key] = parse_maybe_list(value) # handles any lists that are actually embedded in a string

                    
                    # parse hand actions first
                    # identify which positions do which actions
                    # then assign actions in the next loop
                    
                    
                    
                    

                    all_hand_actions = hand_feature_set.get("actions")
                    all_player_ids = hand_feature_set.get("players")
                    starting_stacks = hand_feature_set.get("starting_stacks")
                    blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
                    antes = hand_feature_set.get("antes")
                    
                    for i, player_tuple in enumerate(zip(all_player_ids, starting_stacks, blinds_or_straddles, antes)):
                        
                        position = i + 1
                        player_id = player_tuple[0]
                        stack = player_tuple[1]
                        blind = player_tuple[2]
                        ante = player_tuple[3]
                        
                        
                
    return




if __name__ == "__main__":
    
    hand_feature_set = {
        "actions" : ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'd dh p9 ????', 'd dh p10 ????', 'p3 cbr 0.75', 'p4 f', 'p5 f', 'p6 f', 'p7 f', 'p8 f', 'p9 f', 'p10 cc', 'p1 f', 'p2 cc', 'd db 5cAd7h', 'p2 cc', 'p3 cbr 0.75', 'p10 cc', 'p2 cc', 'd db 8s', 'p2 cc', 'p10 cc', 'p3 cbr 1.25', 'p2 f', 'p10 f'],
        "players" : ['XWGhIrZKPhyZwAhEaWmxLA', '9cB8YUs8166pyJihfngB6w', 'gKpgDONm3XJatxApttRL5g', 'Q4JULS4Qsf569ZU4mFs1Fw', 'Ucle7G0AqSjCbBtOOXVTGw', 'mbuDq8kiH90B0mcENoZSyQ', 'AJCAK4ySZJTtQfOGyILjCA', 'LXTPg2pSalyFd1SzQzvlEA', 'qNVZkaOuBYQvOYG2eNeMsA', 'SIcgQJacxHgFqTdRNWs4Rw'],
        "blinds_or_straddles" : [0.10, 0.25, 0, 0, 0, 0, 0, 0, 0, 0],
        "source": "your_da",
        "bb_dollar": 0.69
    }
    
    print(get_active_player_features(hand_feature_set))

    
