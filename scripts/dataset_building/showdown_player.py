import json
import os
import re
import pandas as pd

from helpers import *


RAW_PHH_FOLDER = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\raw\handhq"
ALL_SHOWDOWN_HANDS = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\showdown"
PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\test_player_1.parquet"
METRIC_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\metric.parquet"
HAND_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\showdown\hand.parquet"



def construct_showdown_player_dataset():
        
    player_level_dataset = []

    hand_count = 0

    for file in os.listdir(ALL_SHOWDOWN_HANDS):

        with open(f"{ALL_SHOWDOWN_HANDS}/{file}", "r") as f:
            content = json.load(f)
        
        source, bb_dollar = extract_info_from_filename(file)
        
        for section, hands in content.items():
            for hand in hands:
                
                hand_count += 1
                
                """
                Need to construct a dictionary of hand features. For example, change from this:
                
                    hand = "variant = 'NT'\nante_trimming_status = false\nantes = [0, 0, 0, 0, 0, 0, 0, 0]\nblinds_or_straddles = [0.25, 0.50, 0, 0, 0, 0, 0, 0]\nmin_bet = 0.50\nstarting_stacks = [129.78, 95.19, 45.55, 20.70, 45.75, 50.83, 48.90, 11.99]\nactions = ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'p3 f', 'p4 cc', 'p5 f', 'p6 f', 'p7 f', 'p8 cc', 'p1 cc', 'p2 cc', 'd db Jh4hAs', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'd db Qh', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'd db Qd', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'p1 sm Ks3c', 'p4 sm Ah8c', 'p2 sm ????', 'p8 sm ????']\nvenue = 'Absolute Poker'\ntime = 00:00:30\nday = 1\nmonth = 7\nyear = 2009\nhand = 3017236954\nseats = [6, 7, 8, 9, 1, 2, 4, 5]\ntable = 'BRADFORD DR'\nplayers = ['BMyng2o6pagQIgRpmiCQMQ', 'O0txAOAtT90RGVNvRmWvog', 'EnKlplzd8njWiLPsQRuTzw', 'xGBE+n/7ah4wOSfvywQQZA', 'w86SPYa8vXgIWrTaebkjjw', 'N9zPI5ifZNzcnCU4bi85eg', 'BkEoLJBipGL0rbw5oXTV2A', '7oJz3cEbAx+te9dg63ZjgQ']\ncurrency_symbol = '$'\ntime_zone_abbreviation = 'ET'\n\n",

                to this instead:
                    
                    hand_feature_set = {
                        variant : 'NT',
                        ante_trimming_status : false,
                        antes : [0, 0, 0, 0, 0],
                        blinds_or_straddles : [0.25, 0.50, 0, 0, 0],
                        min_bet : 0.50,
                        starting_stacks : [12.82, 147.69, 17.90, 46.04, 55.30],
                        actions : ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'p3 f', 'p4 f', 'p5 f', 'p1 f'],
                        venue : 'Absolute Poker',
                        time : 00:00:01,
                        day : 1,
                        month : 7,
                        year : 2009,
                        hand : 3017235114,
                        seats : [2, 3, 4, 5, 6],
                        table : 'DEFIANCE ST',
                        players : ['Qt5Yyd/Y121jtIk37c7TSg', 'l1bCLGuFqeFRwUfPsiDu/g', '13/ez0NPA4uRcBJ1Rafl6A', 'TmKBFDTMzV3f+C/n1iWjGQ', 'C71mm6MhFIxjPW1vaAXL1g'],
                        winnings : [0, 0.75, 0, 0, 0],
                        currency_symbol : '$',
                        time_zone_abbreviation : 'ET'
                    }
                """
                
                features = hand.split("\n")
                hand_feature_set = {"source": source, "bb_dollar": bb_dollar}
                for f in features:
                    clean_feature = f.strip()
                    if clean_feature:   
                        key_value = clean_feature.split(" = ")
                        key = key_value[0]
                        value = key_value[1]

                        hand_feature_set[key] = parse_maybe_list(value) # handles any lists that are actually embedded in a string
                        
                # need to identify the features for each active player (active meaning they got to showdown)
                active_player_features_rows = get_active_player_features(hand_feature_set) # there will be one feature dictionary for each active player in the hand

                player_level_dataset += active_player_features_rows
        
        break
        
                  
    print(f"Hand count: {hand_count}")
    print(f"Player count: {len(player_level_dataset)}")
    print(f"Saving Player-Level dataset to: '{PLAYER_LEVEL_DATASET_PATH}'")
    
    df = pd.DataFrame(player_level_dataset)
    print(df.head())
    df.to_parquet(PLAYER_LEVEL_DATASET_PATH, index=False)
    

 
if __name__ == "__main__":
    construct_showdown_player_dataset()