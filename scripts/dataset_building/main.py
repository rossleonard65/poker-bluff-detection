import json, os
import pandas as pd

from helpers import *


ALL_SHOWDOWN_HANDS = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\showdown_hands"
PLAYER_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\player.parquet"
METRIC_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\metric.parquet"
HAND_LEVEL_DATASET_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hand.parquet"




def construct_player_level_dataset():
        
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
                    
    print(f"Hand count: {hand_count}")
    print(f"Player count: {len(player_level_dataset)}")
    print(f"Saving Player-Level dataset to: '{PLAYER_LEVEL_DATASET_PATH}'")
    pd.DataFrame(player_level_dataset).to_parquet(PLAYER_LEVEL_DATASET_PATH, index=False)

                      
def construct_hand_level_dataset():
    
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
    

def construct_metric_dataset():

    
    metric_dataset = []
    
    
    print("Loading data...")
    player_df = pd.read_parquet(PLAYER_LEVEL_DATASET_PATH)
    
    print("Grouping rows into player data...")
    grouped_players = player_df.groupby("players")


    print("Processing hands...")
    for player, hands in grouped_players:
        
        print(f"player: {player}")
        print(f"player type: {type(player)}\n")
        
        print(f"hands: {hands}")
        print(f"count: {len(hands)}")
        print(f"type: {type(hands)}")


    return




if __name__ == "__main__":
    
    construct_metric_dataset()

    
