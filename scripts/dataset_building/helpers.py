import ast, os, pprint
   
   

# Constants

# This determines which fields will be extracted from the hand for the player   
PLAYER_FEATURES = ["players", "hand", "source", "bb_dollar", "hand_player_count", "table", "time", "day", "month", "year", "seats", "starting_stacks"]
PLAYER_FEATURE_RENAME_DICT = {"players": "player_id", "hand": "hand_id", "table": "table_name", "seats": "seat_number"}


STREETS = ["preflop", "flop", "turn", "river", "showdown"]
PREFLOP_LIST_INDEX = 0

STRING_INDEX_FOR_POSITION = 1

DEAL_HAND = "d dh"
DEAL_BOARD = "d db"
SHOW_MUCK = "sm"
FOLD = "f"
CHECK_CALL = "cc"
BET = "cbr"



################################
##   Small Helper Functions   ##
################################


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


def extract_info_from_filename(file_name: str) -> (str, float):
    
    tokens = file_name.split("_")
    
    bb_cents = int(tokens[2].replace("NLH", ""))      # The big blind in cents
    bb_dollar = float(bb_cents / 100)
    
    source = tokens[0].split("-")[0]        # The site where the data came from
    
    return source, bb_dollar    
    

def extract_player_position_from_action(action: str) -> int:
    
    player_position = int(action.split()[0][STRING_INDEX_FOR_POSITION:])
    
    return player_position


def identify_player_id_from_action(action: str, players: list[str]) -> str:
    """
    From a given action, identify the player's position, and thus, their player ID
    """
    player_position = extract_player_position_from_action(action)
    player_position_list_index = player_position - 1
    player_id = players[player_position_list_index]
    
    return player_id





##############################
##   Poker Data Functions   ##
##############################
 

def create_full_action_dict(actions: list[str], blind_bets: list[float], source: str, bb_dollar: float):
    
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
    
    curr_street_index = PREFLOP_LIST_INDEX 
    community_cards = []
    
    action_dict = {street: [] for street in STREETS} # This will keep track of all player actions at each street
    
    
    current_action = "bet"          # Treat 'bet' as the initial default game state
    current_bet = blind_bets[-1]    # The big blind, unless someone has straddled

    pot = 0.0               # Increment the pot with all bets at the end of each street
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
            pot += round(sum(list(current_street_actions.values())), 2)
            pot_sizes.append(pot)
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
    pot += round(sum(list(current_street_actions.values())), 2)
    pot_sizes.append(pot)
    
    action_dict["pot_sizes"] = pot_sizes  
    action_dict["community_cards"] = community_cards  
    action_dict["big_blind_size"] = bb_dollar  
    action_dict["source"] = source  
        
             
    return action_dict


def create_player_action_dict(actions: list[str], players: list[str], stacks: list[float], blind_bets: list[float], antes: list[float]):
    
    curr_street_index = PREFLOP_LIST_INDEX 
    street = STREETS[curr_street_index]
    
    hand_player_count = 0
    
    pot = 0.0               # Increment the pot with all bets at the end of each street
    pot_sizes = {}                  # Record pot sizes at the beginning of each street

    current_action = "bet"          # Treat 'bet' as the initial default game state
    current_bet = max(blind_bets)    # The big blind, unless someone has straddled

    community_cards = {}
    
    current_stacks = dict(zip(players, stacks))

    # This is what we will return from the function
    # Need to keep track of all player actions at each street
    player_action_dict = {
        player: {
            f"action_{street}": []
            for street in STREETS
        }
        for player in players
    }

    current_street_actions = {}     # This will document each players bets 
                                    # This gets reset at each street
                                    # Initially is just set as the blinds
                                    
    for player_id, blind, ante in zip(players, blind_bets, antes):
        current_street_actions[player_id] = blind
        
        pot += ante # Only adding the ante to the pot here as we will add the blinds later.
                    # Blinds will be added after all preflop action - prevents issue with blinds
                    # being counted twice (once here, and again if a blind player bets preflop)
        
        current_stacks[player_id] -= (blind + ante)
        
        player_action_dict[player_id]["blinds"] = str(blind)
        player_action_dict[player_id]["antes"] = str(ante)

    
    pot_sizes["pot_at_preflop"] = pot + sum(blind_bets) # Include blind in record of pot size
    
    
    for action in actions:
        
        if DEAL_HAND in action:
            hand_player_count += 1
            continue
        
        
        # Increment street when "dealer deals board"
        elif DEAL_BOARD in action:
            
            curr_street_index += 1
            street = STREETS[curr_street_index]
            current_action = "checks"
            current_bet = 0
            
            # Add all the bets from the previous street to the pot - this will include the blinds for preflop
            pot += round(sum(list(current_street_actions.values())), 2)      
            pot_sizes[f"pot_at_{street}"] = pot
            
            # Record new community card(s)
            cards = action.split()[-1]
            community_cards[f"cards_{street}"] = cards
            
            current_street_actions = {}     # Reset the actions for the next street
            
            continue
        
        
        elif SHOW_MUCK in action and street == "river":
            # Signifies the end of the game
            # The 'street == "river"' is required as error occurs when all in before river 
            street = "showdown"
    
    
        # Extract player ID
        curr_player_id = identify_player_id_from_action(action, players)


        # Decifer player actions
        if action[-1] == FOLD:
            # This will be a player folding
            player_action_dict[curr_player_id][f"action_{street}"].append("fold")
            continue
        
        
        else:
            if BET in action:
                current_action = "bet"
                current_bet = float(action.split()[-1]) # The bet amount
                
                # Update the player's actions this street
                current_street_actions[curr_player_id] = current_bet
                
                # Update stacks
                current_stacks[curr_player_id] -= current_bet
                
                # Check if player's stack is now empty (did he go all in?)
                if current_stacks[curr_player_id] == 0.0:
                    player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {current_bet}")
                else:
                    player_action_dict[curr_player_id][f"action_{street}"].append(f"bet {current_bet}")
            
            
            elif CHECK_CALL in action:
                
                if current_action == "checks":                    
                    player_action_dict[curr_player_id][f"action_{street}"].append("check")
                    
                
                else:
                    current_action = "calls"
                    
                    if curr_player_id in current_street_actions:    # if the current player has already invested money
                                                                    # Maybe he bet and was raised and action has now come back to him
                                                                       
                        already_invested = current_street_actions[curr_player_id]
                        difference = current_bet - already_invested
                        
                        stack = current_stacks[curr_player_id]
                        remaining_stack = stack - difference
                        
                        if not difference:
                            # This will be the exact instance that the big blind can just check and see a flop
                            player_action_dict[curr_player_id][f"action_{street}"].append("checks")
                            current_street_actions[curr_player_id] = current_bet     # Still have to increment the pot with their blind
                            
                        else:
                            
                            if remaining_stack <= 0:
                                # The call means that the player is all in
                                call_size = stack
                                current_stacks[curr_player_id] = 0
                                player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {call_size}")
                                
                            elif remaining_stack > 0:
                                # Regular call - player will have chips remaining in their stack
                                call_size = difference
                                current_stacks[curr_player_id] = remaining_stack
                                player_action_dict[curr_player_id][f"action_{street}"].append(f"call {call_size}")
                            
                            current_street_actions[curr_player_id] = call_size
                            
                        
                    else:   # This will be a regular flat call - ie, the player's first time putting money in the pot this street
                        
                        stack = current_stacks[curr_player_id]
                        remaining_stack = stack - current_bet
                        
                        if remaining_stack <= 0:
                            # The call means that the player is all in
                            call_size = stack
                            current_stacks[curr_player_id] = 0
                            player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {call_size}")
                            
                        elif remaining_stack > 0:
                            # Regular call - player will have chips remaining in their stack
                            call_size = current_bet
                            current_stacks[curr_player_id] = remaining_stack
                            player_action_dict[curr_player_id][f"action_{street}"].append(f"call {call_size}")
                            
                        current_street_actions[curr_player_id] = call_size
                        
            
            elif SHOW_MUCK in action and street == "showdown":
                # This will be showdown
                cards = action.split()[-1]
                player_action_dict[curr_player_id][f"action_{street}"].append(f"show {cards}")
    
    
    # The final increment from the river betting
    pot += round(sum(list(current_street_actions.values())), 2)
    pot_sizes["pot_at_showdown"] = pot
    
    player_action_dict["pot_sizes"] = pot_sizes  
    player_action_dict["community_cards"] = community_cards          
    player_action_dict["hand_player_count"] = hand_player_count          
             
    return player_action_dict    
    
    
def get_basic_player_features(position: int, hand_feature_set: dict):
    """
    Takes a player's position and the hand data and extracts the player's information for that specific hand
    """
    
    player_features = {"position": position}
    
    index = position - 1
    
    for feature in PLAYER_FEATURES:
        
        # This is just to rename some of the features from their raw entry to a more preferred one
        if feature in PLAYER_FEATURE_RENAME_DICT:
            feature_name = PLAYER_FEATURE_RENAME_DICT[feature]
        else:
            feature_name = feature
        
        
        try:
            feature_data = hand_feature_set.get(feature)   
            if type(feature_data) == list:
                player_data = feature_data[index]
                
            elif type(feature_data) == str:
                player_data = feature_data.replace("'", "")
            
            else:
                player_data = feature_data
            
            player_features[feature_name] = f"'{player_data}'"
            
        except:
            # Most likely issue here is that the current feature is not documented in the given hand
            player_features[feature_name] = "Unknown" 
    
   
    return player_features
   
       
def get_active_player_features(hand_feature_set: dict):
    """
    For a given hand, create a player feature dictionary for each active player.
    """
    rows = [] # Will return a list of feature dictionaries, one for each player
    

    actions = hand_feature_set.get("actions")

    players = hand_feature_set.get("players")
    stacks = hand_feature_set.get("starting_stacks")
    blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
    antes = hand_feature_set.get("antes")
    
   
    action_dict = create_player_action_dict(actions, players, stacks, blinds_or_straddles, antes)
    
    hand_feature_set["hand_player_count"] = action_dict.get("hand_player_count")
       
    community_cards = action_dict.get('community_cards')
    pot_sizes = action_dict.get('pot_sizes')
    
    for i, player in enumerate(players):

        position = i + 1
        player_actions = action_dict.get(player)
        
        if player_actions.get("action_showdown"): # Only include players who made it to showdown
                    
            player_features = get_basic_player_features(position, hand_feature_set)
            
            all_player_features = player_features | player_actions | community_cards | pot_sizes
            
            rows.append(all_player_features)
        
    return rows
        

def identify_aggressor(player_level_rows):
    
    """
    For a given hand (which is provided as a list of player level rows of data), identify the villain and the hero.
    This assumes that the action has gone "Bet-Call", and there was no raises or no checking through.
    """
    
    hero = None
    villain = None
    
    for _, hand_data in player_level_rows.iterrows():

        all_river_actions = hand_data["action_river"]
        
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
        "stakes": hero["bb_dollar"],
        "hand": hero["hand_id"],
        "table": hero["table_name"],
        "time": hero["time"],
        "day": hero["day"],
        "month": hero["month"],
        "year": hero["year"],
        
        # Community Cards
        "cards_flop": hero["cards_flop"],
        "cards_turn": hero["cards_turn"],
        "cards_river": hero["cards_river"],
        
        # Pot Data
        "pot_at_preflop": hero["pot_at_preflop"],
        "pot_at_flop": hero["pot_at_flop"],
        "pot_at_turn": hero["pot_at_turn"],
        "pot_at_river": hero["pot_at_river"],
        "pot_at_showdown": hero["pot_at_showdown"],
        
        # Hero Data
        "hero_id": hero["player_id"],
        "hero_seat_number": hero["seat_number"],
        "hero_ante": hero["antes"],
        "hero_blinds_or_straddles": hero["blinds"],
        "hero_starting_stack": hero["starting_stacks"],
        "hero_position": hero["position"],
        
        "hero_action_preflop": hero["action_preflop"],
        "hero_action_flop": hero["action_flop"],
        "hero_action_turn": hero["action_turn"],
        "hero_action_river": hero["action_river"],
        "hero_action_showdown": hero["action_showdown"],
        
        # Villain Data
        "villain_id": villain["player_id"],
        "villain_seat_number": villain["seat_number"],
        "villain_ante": villain["antes"],
        "villain_blinds_or_straddles": villain["blinds"],
        "villain_starting_stack": villain["starting_stacks"],
        "villain_position": villain["position"],
        
        "villain_action_preflop": villain["action_preflop"],
        "villain_action_flop": villain["action_flop"],
        "villain_action_turn": villain["action_turn"],
        "villain_action_river": villain["action_river"],
        "villain_action_showdown": villain["action_showdown"],
    }
    
    
    return row


    
    
if __name__ == "__main__":
    
    hf = {
        'actions': ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'p3 cbr 0.75', 'p4 cc', 'p1 cc', 'p2 cc', 'd db 5cAd7h', 'p1 cc', 'p2 cc', 'p3 cbr 0.75', 'p4 cc', 'p1 cc', 'p2 cc', 'd db 8s', 'p1 cc', 'p2 cc', 'p4 cc', 'p3 cbr 23.5', 'p1 cc', 'p2 cc', 'p4 f', 'd db 9s', 'p1 cc', 'p2 cc', 'p3 cc'],
        'players': ['XWGhIrZKPhyZwAhEaWmxLA', '9cB8YUs8166pyJihfngB6w', 'gKpgDONm3XJatxApttRL5g', 'SIcgQJacxHgFqTdRNWs4Rw'],
        'blinds_or_straddles': [0.10, 0.25, 0, 0],
        'antes': [0.05, 0.05, 0.05, 0.05],
        'starting_stacks': [3.0, 25.5, 39.0, 12.8],
        'source': "your da",
        'bb_dollar': 0.1
    }
    
    pprint.pprint(get_active_player_features(hf))
    
    
    
    
    
