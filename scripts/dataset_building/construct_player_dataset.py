"""
A script that will load in all of our show down hands from "/data/showdown_hands" and transform them into tabular data files
These data tables will be player-wise. Specifically, we will be storing the features of each player in each hand, given that the player
actually makes it to showdown. We store all of the relevant features for that player, such as:
    - Starting stack
    - Position
    - Action on each street
    - Other features of the hand itself
"""

import json, sys
import pandas as pd

from helpers import parse_maybe_list, get_active_player_features



dataset = []
file = r"data\showdown_hands\ABS-2009-07-01_2009-07-23_50NLH_OBFU.json"

"""
# folder = "data/showdown_hands"
# for file in os.listdir(folder):

Just going to test on a sample file for now - uncomment the two above lines and indent the following code to process all files
"""

with open(file, "r") as f:
    content = json.load(f)
    
for source, hands in content.items():
    for hand in hands:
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
        hand_feature_set = {}
        for f in features:
            clean_feature = f.strip()
            if clean_feature:   
                key_value = clean_feature.split(" = ")
                key = key_value[0]
                value = key_value[1]

                hand_feature_set[key] = parse_maybe_list(value) # This will just handle any lists that are actually embedded in a string
                  
        # Next, we need to identify the features for each active player (active meaning they got to showdown)
        active_player_features_rows = get_active_player_features(hand_feature_set) # there will be one feature dictionary for each active player in the hand
        
        dataset += active_player_features_rows
            

dataframe = pd.DataFrame(dataset)
dataframe.to_csv("sample_dataset.csv", index=False)