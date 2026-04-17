import ast
import numpy as np   
import pprint


# This determines which fields will be extracted from the hand for the player   
PLAYER_FEATURES = ["players", "hand", "source", "source_file", "bb_dollar", "table", "time", "day", "month", "year", "seats", "starting_stacks"]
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
    
    """
    Creates a player level action dictionary, documenting a players actions at each street, including their blinds and antes 
    and their cards at showdown. Also returns the community cards, the total players in the hand, and the pot sizes at each street.
    
    For example:
    
    {
        '/P+7Z0P/b7YiK60FW9dRAQ': {
            'action_flop': ['call 75.0'],
            'action_preflop': ['call 40.0'],
            'action_river': ['call 803.5'],
            'action_showdown': ['show AsAd'],
            'action_turn': ['call 225.0'],
            'antes': '2.5',
            'blinds': '0'
        },
        '3wT3m+GDGtVWU1KR2MWJ1Q': {
            'action_flop': ['bet 75.0'],
            'action_preflop': ['bet 40.0'],
            'action_river': ['all in 803.5'],
            'action_showdown': ['show AhAc'],
            'action_turn': ['bet 225.0'],
            'antes': '2.5',
            'blinds': '0'
        },
        'X+u4T/E5ANkyZLKm1YjqwQ': {
            'action_flop': [],
            'action_preflop': ['fold'],
            'action_river': [],
            'action_showdown': [],
            'action_turn': [],
            'antes': '2.5',
            'blinds': '10'
        },
        'XrM1XlN29RxmLx3oZHhG0w': {
            'action_flop': [],
            'action_preflop': ['fold'],
            'action_river': [],
            'action_showdown': [],
            'action_turn': [],
            'antes': '2.5',
            'blinds': '5'
        },
        'wyXD1O26Buq3VWHAij37Jg': {
            'action_flop': [],
            'action_preflop': ['fold'],
            'action_river': [],
            'action_showdown': [],
            'action_turn': [],
            'antes': '2.5',
            'blinds': '0'
        },
        'eXXdS46B0E4apgZgp7gHFw': {
            'action_flop': ['fold'],
            'action_preflop': ['call 40.0'],
            'action_river': [],
            'action_showdown': [],
            'action_turn': [],
            'antes': '2.5',
            'blinds': '0'
        },
        'community_cards': {
            'cards_flop': 'Kc7s4h',
            'cards_river': '9d',
            'cards_turn': '6s'
        },
        'pot_sizes': {
            'pot_at_flop': 150.0,
            'pot_at_preflop': 30.0,
            'pot_at_river': 750.0,
            'pot_at_showdown': 2357.0,
            'pot_at_turn': 300.0
        },
        'active_player_counts': {
            'active_player_count_preflop': 5,
            'active_player_count_flop': 3,
            'active_player_count_river': 2,
            'active_player_count_turn': 2
        }, 
        'street_aggressors': {
            'aggressor_preflop': 'GDGtVWU1KR2MWJ1Q',
            'aggressor_flop': 'GDGtVWU1KR2MWJ1Q',
            'aggressor_river': 'GDGtVWU1KR2MWJ1Q',
            'aggressor_turn': GDGtVWU1KR2MWJ1Q
        }
    }
    """
    
    # Convert potentially negative blinds to positive
    blind_bets = [abs(blind) for blind in blind_bets]
    
    curr_street_index = PREFLOP_LIST_INDEX 
    street = STREETS[curr_street_index]
    
    pot = 0.0               # Carries the committed money from all previous streets
    pot_sizes = {}          # Record pot sizes at the beginning of each street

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
        } | {
            f"action_{street}_%pot": []
            for street in STREETS
        }
        for player in players
    }

    current_street_actions = {}     # This will document each players bets 
                                    # This gets reset at each street
                                    # Initially is just set as the blinds

    hand_player_count = 0
    active_players = 0              # Will equal hand_player_count once deal actions are processed
    folds_this_street = 0           # Reset at each street transition
    active_player_counts = {}       # Snapshot of active players at the start of each street

    street_aggressors = {}          # The last player to bet/raise on each street (None if no aggression)
    current_aggressor = None        # Overwritten with each bet/raise, reset each street
                                    
    for player_id, blind, ante in zip(players, blind_bets, antes):
        current_street_actions[player_id] = blind
        
        pot += ante # Only adding the ante to the pot here as we will add the blinds later.
                    # Blinds will be added after all preflop action - prevents issue with blinds
                    # being counted twice (once here, and again if a blind player bets preflop)
        
        current_stacks[player_id] -= (blind + ante)
        
        player_action_dict[player_id]["blinds"] = str(blind)
        player_action_dict[player_id]["antes"] = str(ante)

    pot_sizes["pot_at_preflop"] = round(pot + sum(blind_bets), 2) # Include blind in record of pot size
    
    
    def _pct_pot(amount: float) -> float:
        """
        Calculate an action amount as a percentage of the pot at the moment the
        action fires.  The denominator is:
            pot  (all money committed in prior streets, including antes)
          + sum of current_street_actions  (everything committed so far THIS street)
        
        This means the denominator grows with every bet/call that has already
        been placed before the current action, giving a true running-pot %.
        Rounded to 4 d.p. to keep values readable.
        """
        running_pot = pot + sum(current_street_actions.values())
        if running_pot <= 0:
            return 0.0
        return round(amount / running_pot, 4)

    
    for action in actions:
        
        if DEAL_HAND in action:
            hand_player_count += 1
            active_players += 1
            continue
        
        
        # Increment street when "dealer deals board"
        elif DEAL_BOARD in action:
            
            # Snapshot aggressor for the street we just finished
            street_aggressors[f"aggressor_{street}"] = current_aggressor

            # Snapshot active players for the NEXT street BEFORE subtracting folds —
            # e.g. active_players_flop = number of players who made it to the flop
            active_players -= folds_this_street
            next_street = STREETS[curr_street_index + 1]
            active_player_counts[f"active_player_count_{next_street}"] = active_players

            # Also snapshot preflop on first DEAL_BOARD (all hands dealt, no folds yet counted here)
            if f"active_player_count_preflop" not in active_player_counts:
                active_player_counts["active_player_count_preflop"] = hand_player_count

            curr_street_index += 1
            street = STREETS[curr_street_index]
            current_action = "checks"
            current_bet = 0
            folds_this_street = 0
            current_aggressor = None
            
            # Add all the bets from the previous street to the pot - this will include the blinds for preflop
            pot += sum(list(current_street_actions.values()))
            pot_sizes[f"pot_at_{street}"] = round(pot, 2)
            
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
            player_action_dict[curr_player_id][f"action_{street}_%pot"].append("fold")
            folds_this_street += 1
            continue
        
        
        else:
            if BET in action:
                current_bet = float(action.split()[-1]) # The bet amount
                
                # Determine label BEFORE overwriting current_action:
                # if someone has already bet this street, this is a raise
                aggression_label = "raise" if current_action == "bet" else "bet"
                current_action = "bet"  # update state for subsequent actions
                
                # Capture the pot BEFORE this bet is added to current_street_actions
                # so the % reflects "bet/raise relative to pot facing the player"
                pct = _pct_pot(current_bet)
                
                # Update the player's actions this street
                current_street_actions[curr_player_id] = current_bet
                
                # Update stacks
                current_stacks[curr_player_id] = round(current_stacks[curr_player_id] - current_bet, 2)
                
                # Check if player's stack is now empty (did he go all in?)
                if current_stacks[curr_player_id] <= 0:
                    player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {current_bet}")
                    player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"all in {pct}")
                else:
                    player_action_dict[curr_player_id][f"action_{street}"].append(f"{aggression_label} {current_bet}")
                    player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"{aggression_label} {pct}")
                
                current_aggressor = curr_player_id  # Last aggressor on this street
            
            
            elif CHECK_CALL in action:
                
                if current_action == "checks":
                    player_action_dict[curr_player_id][f"action_{street}"].append("check")
                    player_action_dict[curr_player_id][f"action_{street}_%pot"].append("check")
                    
                
                else:
                    current_action = "calls"
                    
                    if curr_player_id in current_street_actions:    # if the current player has already invested money
                                                                    # Maybe he bet and was raised and action has now come back to him
                                                                       
                        already_invested = current_street_actions[curr_player_id]
                        difference = round(current_bet - already_invested, 2)
                        
                        stack = current_stacks[curr_player_id]
                        remaining_stack = round(stack - difference, 2)
                        
                        if not difference:
                            # This will be the exact instance that the big blind can just check and see a flop
                            player_action_dict[curr_player_id][f"action_{street}"].append("checks")
                            player_action_dict[curr_player_id][f"action_{street}_%pot"].append("checks")
                            current_street_actions[curr_player_id] = current_bet     # Still have to increment the pot with their blind
                            
                        else:
                            # Capture pot BEFORE updating current_street_actions for this call
                            pct = _pct_pot(difference)
                            
                            if remaining_stack <= 0:
                                # The call means that the player is all in
                                current_stacks[curr_player_id] = 0
                                player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {stack}")
                                player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"all in {_pct_pot(stack)}")
                                
                                current_street_actions[curr_player_id] = stack
                                
                            elif remaining_stack > 0:
                                # Regular call - player will have chips remaining in their stack
                                current_stacks[curr_player_id] = remaining_stack
                                player_action_dict[curr_player_id][f"action_{street}"].append(f"call {difference}")
                                player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"call {pct}")
                                
                                current_street_actions[curr_player_id] = current_bet
                            
                            
                        
                    else:   # This will be a regular flat call - ie, the player's first time putting money in the pot this street
                        
                        stack = current_stacks[curr_player_id]
                        remaining_stack = round(stack - current_bet, 2)
                        
                        # Capture pot BEFORE updating current_street_actions for this call
                        pct = _pct_pot(current_bet)
                        
                        if remaining_stack <= 0:
                            # The call means that the player is all in
                            current_stacks[curr_player_id] = 0
                            player_action_dict[curr_player_id][f"action_{street}"].append(f"all in {stack}")
                            player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"all in {_pct_pot(stack)}")
                                
                            current_street_actions[curr_player_id] = stack
                            
                        elif remaining_stack > 0:
                            # Regular call - player will have chips remaining in their stack
                            current_stacks[curr_player_id] = remaining_stack
                            player_action_dict[curr_player_id][f"action_{street}"].append(f"call {current_bet}")
                            player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"call {pct}")
                                
                            current_street_actions[curr_player_id] = current_bet
                            
                        
            
            elif SHOW_MUCK in action and street == "showdown":
                # This will be showdown
                cards = action.split()[-1]
                player_action_dict[curr_player_id][f"action_{street}"].append(f"show {cards}")
                player_action_dict[curr_player_id][f"action_{street}_%pot"].append(f"show {cards}")
    
    
    # The final increment from the river betting
    pot += sum(list(current_street_actions.values()))
    pot_sizes["pot_at_showdown"] = round(pot, 2)

    # active_players at this point already reflects who saw the river (turn folds were
    # subtracted at the DEAL_BOARD transition). River folds don't change who "saw" the river.
    active_player_counts["active_player_count_river"] = active_players
    street_aggressors["aggressor_river"] = current_aggressor
    
    player_action_dict["pot_sizes"] = pot_sizes  
    player_action_dict["community_cards"] = community_cards    
    player_action_dict["active_player_counts"] = active_player_counts
    player_action_dict["street_aggressors"] = street_aggressors
             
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
            
            player_features[feature_name] = player_data
            
        except:
            # Most likely issue here is that the current feature is not documented in the given hand
            player_features[feature_name] = np.nan
    
   
    return player_features
   
       
def get_active_player_features(hand_feature_set: dict):
    """
    For a given hand, create a player feature dictionary for each active player.
    An active player is defined as a player who makes it to showdown in a hand
    """
    
    rows = [] # Will return a list of feature dictionaries, one for each player
    

    actions = hand_feature_set.get("actions")

    players = hand_feature_set.get("players")
    stacks = hand_feature_set.get("starting_stacks")
    blinds_or_straddles = hand_feature_set.get("blinds_or_straddles")
    antes = hand_feature_set.get("antes")
    
    action_dict = create_player_action_dict(actions, players, stacks, blinds_or_straddles, antes)
           
    community_cards = action_dict.get('community_cards')
    street_player_counts = action_dict.get('active_player_counts')
    street_aggressors = action_dict.get('street_aggressors')
    pot_sizes = action_dict.get('pot_sizes')
    
    for i, player in enumerate(players):

        position = i + 1
        player_actions = action_dict.get(player)
        
        if player_actions.get("action_showdown"): # Only include players who made it to showdown
                    
            player_features = get_basic_player_features(position, hand_feature_set)
            
            all_player_features = player_features | player_actions | community_cards | pot_sizes | street_player_counts | street_aggressors
            
            rows.append(all_player_features)
        
    return rows


def parse_river_action(sublists, positions):
    """
    sublists: list of two action lists e.g. [['check', 'call 10.0'], ['bet 21.0']]
    positions: list of two position numbers corresponding to each sublist e.g. [2, 7]
    """

    # Guard against empty action lists
    if any(len(s) == 0 for s in sublists):
        return False, None, None

    # Sort by position to determine who acts first
    paired = sorted(zip(positions, sublists), key=lambda x: x[0])
    first_pos, first = paired[0]
    second_pos, second = paired[1]

    # Interleave actions in order
    if len(first) == 1 and len(second) == 1:
        sequence = [(first_pos, first[0]), (second_pos, second[0])]
    elif len(first) == 2 and len(second) == 1:
        sequence = [(first_pos, first[0]), (second_pos, second[0]), (first_pos, first[1])]
    else:
        return False, None, None

    # Parse actions
    aggressive = False
    actions = []

    for pos, action in sequence:
        if action.startswith('bet') or (action.startswith('all in') and not aggressive):
            # First aggression — a bet or an all-in shove as the opening aggression
            action_type = 'bet'
            aggressive = True
        elif action.startswith('call') or (action.startswith('all in') and aggressive):
            # Calling action — a regular call or an all-in call facing existing aggression
            action_type = 'call'
        elif action.startswith('check'):
            action_type = 'check'
        else:
            return False, None, None
        actions.append((pos, action_type))

    action_types = [a[1] for a in actions]

    if action_types == ['bet', 'call']:
        villain_position = actions[0][0]
        hero_position = actions[1][0]
    elif action_types == ['check', 'bet', 'call']:
        villain_position = actions[1][0]
        hero_position = actions[2][0]
    else:
        return False, None, None

    return True, hero_position, villain_position


def convert_to_hand_data(player_level_rows, hero_position, villain_position):
        
    if hero_position is None or villain_position is None:
        return {}
    
    hero_data = player_level_rows[player_level_rows["position"] == hero_position].iloc[0]
    villain_data = player_level_rows[player_level_rows["position"] == villain_position].iloc[0]
    
    """
    Since the Hand and Pot data will be the same for both Hero and Villain entries,
    we can just use the Hero instance to populate the fields for these features.
    """
    row = {

        # Hand Data 
        "source": hero_data["source"],
        "source_file": hero_data["source_file"],
        "hand": hero_data["hand_id"],
        "table": hero_data["table_name"],
        "time": hero_data["time"],
        "day": hero_data["day"],
        "month": hero_data["month"],
        "year": hero_data["year"],
        "stakes": hero_data["bb_dollar"],
        "player_count": hero_data["active_player_count_preflop"],
        
        # Community Cards
        "cards_flop": hero_data["cards_flop"],
        "cards_turn": hero_data["cards_turn"],
        "cards_river": hero_data["cards_river"],
        
        # Pot Data
        "pot_at_preflop": hero_data["pot_at_preflop"],
        "pot_at_flop": hero_data["pot_at_flop"],
        "pot_at_turn": hero_data["pot_at_turn"],
        "pot_at_river": hero_data["pot_at_river"],
        "pot_at_showdown": hero_data["pot_at_showdown"],

        # Active player counts per street
        "active_player_count_preflop": hero_data["active_player_count_preflop"],
        "active_player_count_flop": hero_data["active_player_count_flop"],
        "active_player_count_turn": hero_data["active_player_count_turn"],
        "active_player_count_river": hero_data["active_player_count_river"],

        # Street aggressors
        "aggressor_preflop": hero_data["aggressor_preflop"],
        "aggressor_flop": hero_data["aggressor_flop"],
        "aggressor_turn": hero_data["aggressor_turn"],
        "aggressor_river": hero_data["aggressor_river"],
        
        # Hero Data
        "hero_id": hero_data["player_id"],
        "hero_seat_number": hero_data["seat_number"],
        "hero_ante": hero_data["antes"],
        "hero_blinds_or_straddles": hero_data["blinds"],
        "hero_starting_stack": hero_data["starting_stacks"],
        "hero_position": hero_data["position"],
        
        "hero_action_preflop": hero_data["action_preflop"],
        "hero_action_flop": hero_data["action_flop"],
        "hero_action_turn": hero_data["action_turn"],
        "hero_action_river": hero_data["action_river"],
        "hero_action_showdown": hero_data["action_showdown"],

        "hero_action_preflop_%pot": hero_data["action_preflop_%pot"],
        "hero_action_flop_%pot": hero_data["action_flop_%pot"],
        "hero_action_turn_%pot": hero_data["action_turn_%pot"],
        "hero_action_river_%pot": hero_data["action_river_%pot"],
        
        # Villain Data
        "villain_id": villain_data["player_id"],
        "villain_seat_number": villain_data["seat_number"],
        "villain_ante": villain_data["antes"],
        "villain_blinds_or_straddles": villain_data["blinds"],
        "villain_starting_stack": villain_data["starting_stacks"],
        "villain_position": villain_data["position"],
        
        "villain_action_preflop": villain_data["action_preflop"],
        "villain_action_flop": villain_data["action_flop"],
        "villain_action_turn": villain_data["action_turn"],
        "villain_action_river": villain_data["action_river"],
        "villain_action_showdown": villain_data["action_showdown"],

        "villain_action_preflop_%pot": villain_data["action_preflop_%pot"],
        "villain_action_flop_%pot": villain_data["action_flop_%pot"],
        "villain_action_turn_%pot": villain_data["action_turn_%pot"],
        "villain_action_river_%pot": villain_data["action_river_%pot"],
    }
    
    
    return row


    
if __name__ == "__main__":
    
    
    hf = {
        "variant": 'NT',
        "ante_trimming_status": False,
        "antes": [0, 0, 0, 0, 0],
        "blinds_or_straddles": [0.10, 0.25, 0, 0, -0.25],
        "min_bet": 0.25,
        "starting_stacks": [28.68, 23.85, 4.35, 16.28, 25],
        "actions": ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'p3 f', 'p4 cbr 0.75', 'p5 cc', 'p1 f', 'p2 cc', 'd db 3hTd8c', 'p2 cc', 'p4 cbr 1.52', 'p5 cc', 'p2 cc', 'd db Ad', 'p2 cc', 'p4 cc',  'p5 cc', 'd db 5d', 'p2 cbr 1.50', 'p4 f',  'p5 cbr 6.50', 'p2 cc', 'p2 sm ThTs', 'p4 sm ????'],
        "venue": 'PartyPoker',
        "time": '00:02:20',
        "day": 1,
        "month": 7,
        "year": 2009,
        "hand": 16405532628,
        "seats": [5, 6, 1, 2, 4],
        "table": 'Table  125559',
        "players": ['p1', 'p2', 'p3', 'p4', 'p5'],
        "winnings": [0, 7.26, 0, 0, 0],
        "currency": 'USD',
        "currency_symbol": '$'
    }
    
    
    pprint.pprint(create_player_action_dict(hf.get("actions"), hf.get("players"), hf.get("starting_stacks"), hf.get("blinds_or_straddles"), hf.get("antes")))
