import ast
   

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

def identify_blinds(blinds_or_straddles: list[float]):
        
    blind_bets = []
    
    for bet in blinds_or_straddles:
        if bet:
            blind_bets.append(bet)
        else:
            break
    
    return blind_bets    

def parse_hand_actions(actions: list[str], blinds_or_straddles: list[float]):
    """
    For a given hand, convert the list of actions into a more detailed description of all player actions.
    
    Input:
        - actions = The raw list of actions derived from a .phh data file
        
            For example: ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'p3 f', 'p4 cc', 'p5 f', 'p6 cbr 1', 'p7 f', 'p8 cbr 2', 'p1 f', 'p2 f', 'p4 cc', 'p6 cc', 'd db 3s7h7c', 'p4 cc', 'p6 cc', 'p8 cbr 2.50', 'p4 f', 'p6 cc', 'd db 5h', 'p6 cc', 'p8 cbr 7', 'p6 cc', 'd db 4h', 'p6 cc', 'p8 cbr 1', 'p6 cbr 8', 'p8 cc', 'p6 sm 7d8c', 'p8 sm ????']
        
        
        - blinds_or_straddles = The raw list of blind bets and straddles derived from a .phh data file
        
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
    
    
    blind_bets = identify_blinds(blinds_or_straddles)
    
    curr_street_index = 0
    streets = ["preflop", "flop", "turn", "river", "showdown"]
    community_cards = []
    
    action_dict = {street: [] for street in streets} # This will keep track of all player actions at each street
    
    
    current_action = "bet"          # Treat 'bet' as the initial default game state due to the blinds
    current_bet = blind_bets[-1]    # This will be the big blind, unless someone has straddled
    
    current_pot = 0.0               # We will increment the pot with all bets at the end of each street
    pot_sizes = []                  # This will record the pot sizes at the beginning of each street
    
    current_street_actions = {str(position+1): blind for position, blind in enumerate(blind_bets)} # This will document each players bets 
                                                                                              # This gets reset at each street
                                                                                              # Initially is just set as the blinds
    
    for action in actions:
        
        # Street incrementing
        if "d db" in action:
            curr_street_index += 1
            current_action = "checks"
            current_bet = 0
            
            # Record community cards
            cards = action.split()[-1]
            community_cards.append(cards)
            
            # ADD ALL THE MONEY FROM THE LAST STREET HERE
            current_pot += round(sum(list(current_street_actions.values())), 2)
            pot_sizes.append(current_pot)
            current_street_actions = {}     # Reset the actions for the next street
                    
            continue
        
        elif "sm" in action:
            # Signifies the end of the game
            curr_street_index = -1
            
            current_action = "shows"
            
            """ Do NOT uncomment this - we cannot increment the pot here as it will do so 'X' times (once per player that makes it to showdown) """
            # current_pot += sum(list(current_street_actions.values()))
            # print(f"Final pot: {current_pot}")
            
                        
        # Identify the street and the current player
        curr_player_position = action[1] # this will be the exact string index of the player position
        street = streets[curr_street_index]

        
        # Decifer player actions
        if action[-1] == "f":
            # This will be a player folding
            action_dict[street].append(f"p{curr_player_position} folds")
            continue
        
        elif "?" in action and "sm" not in action:
            # TODO: Potential to count players in hand here if required
            continue
        
        else:

            if "cbr" in action:
                current_action = "bet"
                current_bet = float(action.split()[-1]) # this will be the current bet
                
                current_street_actions[curr_player_position] = current_bet
                action_dict[street].append(f"p{curr_player_position} bet {current_bet}")
            
            elif "cc" in action:
                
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
                            action_dict[street].append(f"p{curr_player_position} calls {difference}")   # Unsure whether to keep this logic
                                                                                                        # Basically, the record shows the player calls the difference
                                                                                                        # Is this preferred to the record showing him call the total...?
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
        
             
    return action_dict
                
    
target_fields = ["players", "hand", "table", "time", "day", "month", "year", "seats", "antes", "blinds_or_straddles", "starting_stacks"]      # This determines which fields will be extracted from the hand for the player

def get_player_features(position: int, hand_feature_set: dict):
    """
    Takes a player's position and the hand data and extracts the player's information for that specific hand
    """
    
    features = {}
    
    index = position - 1
    
    for field in target_fields:
        try:
            field_data = hand_feature_set.get(field)   
            if type(field_data) == list:
                player_data = field_data[index]
                
            else:
                player_data = field_data.replace("'", "")
            
            features[field] = f"'{player_data}'"
            
        except:
            # Most likely issue here is that the current field is not documented in the given hand
            features[field] = "Unknown"
            
    features["position"] = position
    
    
    
    return features
    
def get_active_player_features(hand_feature_set):
    """
    For a given hand, create a player feature dictionary for each active player. 
    """
    rows = [] # Will return a list of feature dictionaries, one for each player
    
    streets = ["preflop", "flop", "turn", "river", "showdown"]
       
    actions = hand_feature_set.get("actions")
    blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
    action_dict = parse_hand_actions(actions, blinds_or_straddles)
    
    active_player_positions = [player_showdown[1] for player_showdown in action_dict.get("showdown")]
    all_player_actions = {position: {} for position in active_player_positions}
    hand_features = {}
    
    for street, actions in action_dict.items():
        if street in streets:
            for position in active_player_positions:
                player_actions = [action.replace(f"p{position} ", "").replace("shows ", "") for action in actions if f"p{position} " in action]
                all_player_actions[position][street] = player_actions
        else:
            # This will be the data we have for other fields that are not street actions (final pot size, community cards)
            hand_features[street] = actions # TODO: These features do not belong in the "action_dict" object as they are not player actions
            
    # "all_player_actions" only contains players who went to showdown
    
    for player_position, action_list in all_player_actions.items():
        
        player_features = get_player_features(int(player_position), hand_feature_set)

        all_player_features = player_features | action_list | hand_features
        
        all_player_features
        
        rows.append(all_player_features)
    
    return rows
        

    
if __name__ == "__main__":
    
    raw_actions = ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'p3 f', 'p4 cc', 'p5 f', 'p6 cbr 1', 'p7 f', 'p8 cbr 2', 'p1 f', 'p2 f', 'p4 cc', 'p6 cc', 'd db 3s7h7c', 'p4 cc', 'p6 cc', 'p8 cbr 2.50', 'p4 f', 'p6 cc', 'd db 5h', 'p6 cc', 'p8 cbr 7', 'p6 cc', 'd db 4h', 'p6 cc', 'p8 cbr 1', 'p6 cbr 8', 'p8 cc', 'p6 sm 7d8c', 'p8 sm ????']
    # raw_actisons = ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'd dh p7 ????', 'd dh p8 ????', 'p3 f', 'p4 cc', 'p5 f', 'p6 f', 'p7 f', 'p8 cc', 'p1 cc', 'p2 cc', 'd db Jh4hAs', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'd db Qh', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'd db Qd', 'p1 cc', 'p2 cc', 'p4 cc', 'p8 cc', 'p1 sm Ks3c', 'p4 sm Ah8c', 'p2 sm ????', 'p8 sm ????']
    blinds = [0.25, 0.50, 0, 0, 0, 0, 0, 0]
    
    actions = parse_hand_actions(raw_actions, blinds)
    
    print(actions)
    
    # blinds = [0.25, 0.50, 0, 0, 0, 0]
    
    # r = identify_blinds(blinds)
    
    # print(r)
    
    