import ast, os
   
   
   


PLAYER_FEATURES = ["players", "hand", "table", "time", "day", "month", "year", "seats", "antes", "blinds_or_straddles", "starting_stacks"]      # This determines which fields will be extracted from the hand for the player
STREETS = ["preflop", "flop", "turn", "river", "showdown"]
STRING_INDEX_FOR_POSITION = 1

DEAL_BOARD = "d db"
SHOW_MUCK = "sm"
FOLD = "f"
CHECK_CALL = "cc"
BET = "cbr"

#######################
#   General Helpers   #
#######################

def parse_maybe_list(value):
    """
    Takes in an unknown value. If it is a list embedded in a string, then it converts it to a regular python list and returns it
    """
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return value





#############################################
#   Raw PHH data transformation functions   #
#############################################
 

def parse_hand_actions(actions: list[str], blind_bets: list[float], source: str, bb_dollar: float):
    
    """
    For a given hand, convert the list of actions into a more detailed description of all player actions.
    
    Input:
        - actions = The raw list of actions derived from a .phh data file
        
            For example: ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'p3 f', 'p4 cc', 'p5 f', 'p6 cbr 1', 'p7 f', 'p8 cbr 2', 'p1 f', 'p2 f', 'p4 cc', 'p6 cc', 'd db 3s7h7c', 'p4 cc', 'p6 cc', 'p8 cbr 2.50', 'p4 f', 'p6 cc', 'd db 5h', 'p6 cc', 'p8 cbr 7', 'p6 cc', 'd db 4h', 'p6 cc', 'p8 cbr 1', 'p6 cbr 8', 'p8 cc', 'p6 sm 7d8c', 'p8 sm ????']
        
        
        - blind_bets = The raw list of blind bets and straddles derived from a .phh data file
        
            For example: [0.25, 0.50, 0, 0, 0, 0, 0, 0]
            
    Returns:
        - action_dict = A dictionary which documents all of the actions on each street.
            
            For example:
                {
                    'preflop': [
                        'p3 folds',
                        'p4 calls 0.5',
                        'p5 folds',
                        'p6 bet 1.0',
                        ....
                    ],
                    'flop': [
                        'p4 checks',
                        'p6 checks',
                        'p8 bet 2.5',
                        ...
                    ],
                    'turn': [
                        'p6 checks',
                        'p8 bet 7.0',
                        'p6 calls 7.0'
                    ],
                    'river: [
                        'p6 checks',
                        'p8 bet 1.0',
                        'p6 bet 8.0',
                        'p8 calls 7.0'
                    ],
                    'showdown': [
                        'p6 shows 7d8c',
                        'p8 shows ????'
                    ],
                    'pot_sizes': [
                        6.75,
                        11.75,
                        25.75,
                        41.75
                    ],
                    'community_cards': [
                        '3s7h7c',
                        '5h',
                        '4h'
                    ]
                }
    """
    
    curr_street_index = 0
    community_cards = []
    
    action_dict = {street: [] for street in STREETS} # This will keep track of all player actions at each street
    
    
    current_action = "bet"          # Treat 'bet' as the initial default game state
    current_bet = blind_bets[-1]    # The big blind, unless someone has straddled

    current_pot = 0.0               # Increment the pot with all bets at the end of each street
    pot_sizes = []                  # Record  pot sizes at the beginning of each street
    
    current_street_actions = {str(position+1): blind for position, blind in enumerate(blind_bets)}  # This will document each players bets 
                                                                                                    # This gets reset at each street
                                                                                                    # Initially is just set as the blinds
    
    for action in actions:
        
        # Increment street when "dealer deals board"
        if DEAL_BOARD in action:
            curr_street_index += 1
            current_action = "checks"
            current_bet = 0
            
            # Record new community card(s)
            cards = action.split()[-1]
            community_cards.append(cards)
            
            # ADD ALL THE MONEY FROM THE LAST STREET HERE
            current_pot += round(sum(list(current_street_actions.values())), 2)
            pot_sizes.append(current_pot)
            current_street_actions = {}     # Reset the actions for the next street
                    
            continue
        
        elif SHOW_MUCK in action:
            # Signifies the end of the game
            curr_street_index = -1
            
            current_action = "shows"
            
                        
        # Identify the street and the current player
        curr_player_position = action[1] # this will be the exact string index of the player position
        street = STREETS[curr_street_index]

        
        # Decifer player actions
        if action[-1] == FOLD:
            # This will be a player folding
            action_dict[street].append(f"p{curr_player_position} folds")
            continue
        
        elif "?" in action and SHOW_MUCK not in action:
            # TODO: Potential to count players in hand here if required
            continue
        
        else:

            if BET in action:
                current_action = "bet"
                current_bet = float(action.split()[-1]) # The bet amount
                
                current_street_actions[curr_player_position] = current_bet
                action_dict[street].append(f"p{curr_player_position} bet {current_bet}")
            
            elif CHECK_CALL in action:
                
                if current_action == "checks":                    
                    action_dict[street].append(f"p{curr_player_position} checks")
                    
                
                else:
                    current_action = "calls"
                    
                    if curr_player_position in current_street_actions: # if the current player has already invested money
                                                                       # Maybe he bet and was raised and action has now come back to him
                                                                       
                        already_invested = current_street_actions[curr_player_position]
                        difference = current_bet - already_invested
                        
                        if not difference:
                            # This will be the exact instance that the big blind can just check and see a flop
                            action_dict[street].append(f"p{curr_player_position} checks")
                            current_street_actions[curr_player_position] = current_bet                  # Still have to increment the pot with their blind
                            
                        else:    
                            action_dict[street].append(f"p{curr_player_position} calls {difference}")
                            current_street_actions[curr_player_position] = current_bet
                        
                    else:   # This will be a regular flat call - ie, the player's first time putting money in the pot this street
                        current_street_actions[curr_player_position] = current_bet
                        action_dict[street].append(f"p{curr_player_position} calls {current_bet}")
            
            else:
                # This will be showdown
                cards = action.split()[-1]
                action_dict[street].append(f"p{curr_player_position} shows {cards}")
    
    
    # The final increment from the river betting
    current_pot += round(sum(list(current_street_actions.values())), 2)
    pot_sizes.append(current_pot)
    
    action_dict["pot_sizes"] = pot_sizes  
    action_dict["community_cards"] = community_cards  
    action_dict["big_blind_size"] = bb_dollar  
    action_dict["source"] = source  
        
             
    return action_dict
                
    
def get_player_features(position: int, hand_feature_set: dict):
    """
    Takes a player's position and the hand data and extracts the player's information for that specific hand
    """
    
    player_features = {"position": position}
    
    index = position - 1
    
    for feature in PLAYER_FEATURES:
        try:
            feature_data = hand_feature_set.get(feature)   
            if type(feature_data) == list:
                player_data = feature_data[index]
                
            else:
                player_data = feature_data.replace("'", "")
            
            player_features[feature] = f"'{player_data}'"
            
        except:
            # Most likely issue here is that the current feature is not documented in the given hand
            player_features[feature] = "Unknown"
            
    
    return player_features
   
    
def get_active_player_features(hand_feature_set):
    """
    For a given hand, create a player feature dictionary for each active player.
    """
    rows = [] # Will return a list of feature dictionaries, one for each player
    

    hand_actions = hand_feature_set.get("actions")
    blinds_or_straddles = [
        blind 
        for blind in hand_feature_set.get("blinds_or_straddles")
        if blind # Removed the "0"'s that are recorded for non-blind players
    ]
    source = hand_feature_set.get("source")
    bb_dollar = hand_feature_set.get("bb_dollar")
    
    
    action_dict = parse_hand_actions(hand_actions, blinds_or_straddles, source, bb_dollar)
    
    active_player_positions = [
        player[STRING_INDEX_FOR_POSITION]
        for player in action_dict.get("showdown")
    ]
    all_player_actions = {position: {} for position in active_player_positions}
    
    hand_features = {}
    
    for street, actions in action_dict.items():
        if street in STREETS:
            for position in active_player_positions:
                player_actions = [
                    action.replace(f"p{position} ", "").replace("shows ", "") # dropping text data - only require action info
                    for action in actions
                    if f"p{position} " in action
                ]
                all_player_actions[position][street] = player_actions
        else:
            # This will be the data we have for other fields that are not street actions (final pot size, community cards)
            hand_features[street] = actions
            
    # "all_player_actions" only contains players who went to showdown
    for player_position, player_actions in all_player_actions.items():
        
        player_features = get_player_features(int(player_position), hand_feature_set)

        all_player_features = player_features | player_actions | hand_features
        
        rows.append(all_player_features)
    
    return rows
        

def extract_info_from_filename(file_name: str) -> (str, float):
    
    tokens = file_name.split("_")
    
    bb_cents = int(tokens[2].replace("NLH", ""))      # The big blind in cents
    bb_dollar = float(bb_cents / 100)
    
    source = tokens[0].split("-")[0]        # The site where the data came from
    
    return source, bb_dollar    
    
    
def identify_aggressor(player_level_rows):
    
    """
    For a given hand (which is provided as a list of player level rows of data), identify the villain and the hero.
    This assumes that the action has gone "Bet-Call", and there was no raises or no checking through.
    """
    
    hero = None
    villain = None
    
    for _, hand_data in player_level_rows.iterrows():

        all_river_actions = hand_data["river"]
        
        for action in all_river_actions:
            if "bet" in action:
                villain = hand_data
            else:
                hero = hand_data
    
    return hero, villain


def check_river_action(river_action):
    """
    Takes in the list of river actions and checks if it is the ideal situation for our research.
    That is, it is heads up and the action has gone "check-bet-call" or "bet-call". I.e hero is deciding 
    whether the villain is bluffing or value betting.
    """
    
    if len(river_action) > 3:
        return False
    
    bet = False
    call = False
    
    for action in river_action:
        if "bet" in action:
            if bet:
                # In this case, action has gone bet-bet. We dont want this.
                return False
            else:            
                bet = True
                
        elif "call" in action: 
            call = True
    
    if bet and call:
        return True
    else:
        return False


def convert_to_hand_data(player_level_rows):
    
    hero, villain = identify_aggressor(player_level_rows)
    
    if hero is None or villain is None:
        return {}
    
    """
    Since the Hand and Pot data will be the same for both Hero and Villain entries,
    we can just use the Hero instance to populate the fields for these features.
    """
    
    row = {

        # Hand Data
        "source": hero["source"],
        "stakes": hero["big_blind_size"],
        "hand": hero["hand"],
        "table": hero["table"],
        "time": hero["time"],
        "day": hero["day"],
        "month": hero["month"],
        "year": hero["year"],
        
        # Community Cards
        "flop": hero["community_cards"][0],
        "turn": hero["community_cards"][1],
        "river": hero["community_cards"][2],
        
        # Pot Data
        "pot_flop": hero["pot_sizes"][0],
        "pot_turn": hero["pot_sizes"][1],
        "pot_river": hero["pot_sizes"][2],
        "pot_showdown": hero["pot_sizes"][3],
        
        # Hero Data
        "hero_id": hero["players"],
        "hero_seat": hero["seats"],
        "hero_ante": hero["antes"],
        "hero_blinds_or_straddles": hero["blinds_or_straddles"],
        "hero_starting_stack": hero["starting_stacks"],
        "hero_position": hero["position"],
        "hero_preflop": hero["preflop"],
        "hero_flop": hero["flop"],
        "hero_turn": hero["turn"],
        "hero_river": hero["river"],
        "hero_showdown": hero["showdown"],
        
        # Villain Data
        "villain_id": villain["players"],
        "villain_seat": villain["seats"],
        "villain_ante": villain["antes"],
        "villain_blinds_or_straddles": villain["blinds_or_straddles"],
        "villain_starting_stack": villain["starting_stacks"],
        "villain_position": villain["position"],
        "villain_preflop": villain["preflop"],
        "villain_flop": villain["flop"],
        "villain_turn": villain["turn"],
        "villain_river": villain["river"],
        "villain_showdown": villain["showdown"],
    }
    
    
    return row


    
    
if __name__ == "__main__":
    
    river_actions = [
        "check",
        "check"
    ]
    
    print(check_river_action(river_actions))
    