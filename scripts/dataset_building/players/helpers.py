import ast, os, pprint, copy, sys

from treys import Card, Evaluator
   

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
 
def remove_blinds_antes_from_stacks(stacks, blinds, antes):

    updated_stacks = []
    
    for stack, blind, ante in zip(stacks, blinds, antes):
        updated_stacks.append(stack - (blind + ante))
    
    return updated_stacks


def split_actions_into_streets(actions):
    
    street_actions = {
        street: []
        for street in STREETS
    }
    community_cards = ''
    
    curr_street_index = PREFLOP_LIST_INDEX
    street = STREETS[curr_street_index]
    
    all_in_preflop = False
    
    for action in actions:
        
        if DEAL_HAND in action:
            # Skip dealing
            continue
        
        elif DEAL_BOARD in action:
            # When community cards are dealt, increment the street
            curr_street_index += 1
            street = STREETS[curr_street_index]

            # Record the community cards
            cards = action.split()[-1]
            community_cards += cards
            
            continue
        
        elif SHOW_MUCK in action:
            # Record the showdown hands
            street_actions['showdown'].append(action) 

            continue
        
        else:
            street_actions[street].append(action)    
    
    # Need to track if the hand was all in preflop, and there was no action at later streets
    # This is necessary for proper tracking of "Went to Showdown" and "Seen {street}" statistics
    if street_actions.get("showdown") and not street_actions.get("flop"):
        all_in_preflop = True
    
    
    return street_actions, community_cards, all_in_preflop


def check_for_steal(players, curr_player_id):
    """
    Check if a given player is eligible to attempt to steal the blinds
    """
    if len(players) >= 7:
        # For larger tables, allow Cut off and Dealer
        if curr_player_id in players[-2:]:
            return True

    elif len(players) >= 5:
        # For mid size tables, only allow Dealer
        if curr_player_id == players[-1]:
            return True
        
    else:
        # For small tables, do not allow anyone
        return False


def find_winner(showdown_actions: list[str], community_cards: list[str], players: list[str]):
    """
    Determine the winning player in a poker hand.

    Args:
        showdown_list: e.g. ['p4 sm ThTs', 'p5 sm As3s']
        community_str: e.g. '3d3hTc2h6s'

    Returns:
        Winning player ID as a string e.g. 'p4'
    """
    
    
    evaluator = Evaluator()

    community_cards = [
        Card.new(community_cards[i:i+2])
        for i in range(0, len(community_cards), 2)
    ]

    scores = {}
    for action in showdown_actions:
        player_id, _, hole_str = action.split()
        
        if "?" in hole_str:
            continue
        
        hole_cards = [
            Card.new(hole_str[i:i+2])
            for i in range(0, len(hole_str), 2)
        ]
        scores[player_id] = evaluator.evaluate(community_cards, hole_cards)

    winning_player_position = min(scores, key=scores.get)
    winning_player_id = identify_player_id_from_action(winning_player_position, players)
    
    return winning_player_id

      
### Main Functions ### 
           
def process_all_actions(actions, all_players, stacks, blinds, antes):

    # Prepare stacks
    stacks = remove_blinds_antes_from_stacks(stacks, blinds, antes)
    
    # Split actions into streets and extract community cards. Also record if we are all in Preflop (no more actions post flop)
    street_actions, community_cards, all_in_preflop = split_actions_into_streets(actions)
    
    # Preflop Actions
    preflop_action_list = street_actions.get("preflop")
    preflop_stats, aggressor, player_stack_dict, active_players, all_in_preflop_players = preflop_actions(preflop_action_list, all_players, stacks, blinds)

    # Initialise player stats dictionary
    player_stats = {p: dict(s) for p, s in preflop_stats.items()}
    
    
    # Record what players we have per street
    if all_in_preflop:
        players_seeing_flop = []
    else:
        players_seeing_flop = [
            player_id
            for player_id in active_players
            if player_id not in all_in_preflop_players
        ]
    
    players_per_street = {
        "flop": players_seeing_flop
    }
    
    # Parse remaining streets
    post_flop_streets = ["flop", "turn", "river"]
    for i, street in enumerate(post_flop_streets):

        action_list = street_actions.get(street)
                
        aggression_features, aggressor, player_stack_dict, active_players = postflop_actions(action_list, all_players, active_players, player_stack_dict, aggressor, street)

        # Update player stats for this street
        for player, stats in aggression_features.items():
            
            player_stats.setdefault(player, {}).update(stats)

        # Track the players which will see the next street
        if street != "river":
            next_street = post_flop_streets[i+1]
            next_street_action_list = street_actions.get(next_street)
            if not next_street_action_list:
                # If there are no actions, then do not track any active players
                players_per_street[next_street] = []
            else:
                players_per_street[next_street] = active_players.copy()
    
    # Record which players went to which street
    for street, players_in_street in players_per_street.items():
        for player_id in all_players:
            if player_id in players_in_street:
                player_stats[player_id][f"saw_{street}"] = 1
            else:
                player_stats[player_id][f"saw_{street}"] = 0
                
    
    # Process Showdown Statistics
    showdown_action_list = street_actions.get("showdown")

    showdown_stats, winner_found = showdown_actions(showdown_action_list, all_players, community_cards, all_in_preflop, all_in_preflop_players)
    
    if not winner_found:
        # If we dont know who won, and more importantly, dont know the hand, then exclude this hand from data
        return {}
    
        
    for player, stats in showdown_stats.items():
        player_stats.setdefault(player, {}).update(stats)
        
        # Aggregate Aggression Frequency Counters
        player_stats[player]["aggression_frequency_numerator"] = player_stats[player]["preflop_aggression_frequency_numerator"] + player_stats[player]["flop_aggression_frequency_numerator"] + player_stats[player]["turn_aggression_frequency_numerator"] + player_stats[player]["river_aggression_frequency_numerator"]
        player_stats[player]["aggression_frequency_denominator"] = player_stats[player]["preflop_aggression_frequency_denominator"] + player_stats[player]["flop_aggression_frequency_denominator"] + player_stats[player]["turn_aggression_frequency_denominator"] + player_stats[player]["river_aggression_frequency_denominator"]
    
        
    return player_stats




### Action List Parsing Functions ###

def preflop_actions(actions, players, stacks, blinds):
    
    preflop_aggression_features = {
        player_id: {
            "total_hands": 1,
            "vpip_counter": 0,
            
            "preflop_aggression_frequency_numerator": 0,
            "preflop_aggression_frequency_denominator": 0,
            
            "fold_preflop": 0,
            "fold_to_open_preflop": 0,
            
            "fold_after_2betting_preflop": 0,
            "fold_after_calling_2bet_preflop": 0,
            
            "fold_after_3betting_preflop": 0,
            "fold_after_calling_3bet_preflop": 0,
            
            "fold_after_4betting_preflop": 0,
            "fold_after_calling_4bet_preflop": 0,
            
            "fold_after_5betting_plus_preflop": 0,
            "fold_after_calling_5bet_preflop": 0,
            
            "faced_2bet_preflop": 0,
            "faced_3bet_preflop": 0,
            "faced_4bet_preflop": 0,
            "faced_5bet_plus_preflop": 0,
            
            "limp_preflop": 0,
            "limp_fold_preflop": 0,
            "limp_call_preflop": 0,
            "limp_raise_preflop": 0,
            
            "bb_check_preflop": 0,
            "bb_raise_preflop": 0,
            
            "defended_bb_preflop": 0,
            "option_to_defend_bb_preflop": 0,
            
            "call_2bet_preflop": 0,
            "call_3bet_preflop": 0,
            "call_4bet_preflop": 0,
            "call_5bet_plus_preflop": 0,
            
            "option_to_attempt_steal": 0,
            "attempted_steal": 0,
            "folded_to_steal": 0,
            "faced_attempt_to_steal": 0,
            
            "2bet_preflop": 0,
            "3bet_preflop": 0,
            "4bet_preflop": 0,
            "5bet_plus_preflop": 0,
            
            "allin_preflop": 0
        }
        for player_id in players        
    }
    
    bb_index = blinds.index(max(blinds))
    player_in_bb = players[bb_index]
    protect_bb_possible = True
    
    big_blind = max(blinds)
    current_bet = big_blind
    current_bet_type = 1
    
    aggressor = None
    limp_pot = True
    
    steal_attempted = False
    steal_possible = True
    
    player_bets = {
        player: {
            "bet_type": "blind",
            "size": blind
        }
        for player, blind in zip(players, blinds)
    }
    
    # Track players who go all in pre flop
    all_in_players = []

    player_stack = dict(zip(players, stacks))
    active_players = copy.deepcopy(players)
    
    for action in actions:
        
        if DEAL_HAND in action:
            continue
        
        
        curr_player_id = identify_player_id_from_action(action, players)
        
        last_action = player_bets.get(curr_player_id).get("bet_type")
        already_invested = player_bets.get(curr_player_id).get("size")
        
        
        # First need to increment base total frequencies
        if curr_player_id == player_in_bb and protect_bb_possible and current_bet_type == 2:
            preflop_aggression_features[curr_player_id]["option_to_defend_bb_preflop"] += 1
            protect_bb_possible = False
        
        if steal_possible and check_for_steal(players, curr_player_id):
            preflop_aggression_features[curr_player_id]["option_to_attempt_steal"] = 1
            
        if steal_attempted and already_invested > 0 and last_action == "blind":
            preflop_aggression_features[curr_player_id]["faced_attempt_to_steal"] = 1
        
        if "bet" in last_action and curr_player_id != aggressor:
            # In this case, the player will have been raised after previously betting
            if current_bet_type < 5:
                preflop_aggression_features[curr_player_id][f"faced_{current_bet_type}bet_preflop"] += 1
            else:
                preflop_aggression_features[curr_player_id][f"faced_5bet_plus_preflop"] += 1
        
        elif aggressor != None and curr_player_id != aggressor and current_bet_type == 2:
            preflop_aggression_features[curr_player_id][f"faced_2bet_preflop"] += 1
            
        # Track Aggression Frequency Denominator
        preflop_aggression_features[curr_player_id][f"preflop_aggression_frequency_denominator"] += 1
        
        
        if BET in action:
  
            new_bet_type = current_bet_type + 1
            
            current_bet = float(action.split()[-1])
            
            # Check if this player has previously invested chips into the pot on this street - maybe they are limp-calling,
            # In this case, we must only subtract the difference, since we have already subtracted the limp from their stack
            remainder = current_bet - already_invested
            # Now update the tracker
            player_bets[curr_player_id] = {
                "bet_type": f"{new_bet_type}bet",
                "size": current_bet   
            }
            
            # Update stacks following bets
            player_stack[curr_player_id] = round(player_stack[curr_player_id] - remainder, 2)
            
            
            # Check if the bet puts the player all-in
            if round(player_stack[curr_player_id], 2) <= 0:
                preflop_aggression_features[curr_player_id]["allin_preflop"] = 1
                all_in_players.append(curr_player_id)
            
            
            if last_action == "limp":
                # This checks if the player has limp-rasied
                preflop_aggression_features[curr_player_id][f"limp_raise_preflop"] += 1
            
            if steal_possible and check_for_steal(players, curr_player_id):
                preflop_aggression_features[curr_player_id]["attempted_steal"] += 1
                steal_attempted = True
            
            elif limp_pot and curr_player_id == player_in_bb:
                preflop_aggression_features[curr_player_id]["bb_raise_preflop"] += 1
            
              
            if new_bet_type < 5:
                preflop_aggression_features[curr_player_id][f"{new_bet_type}bet_preflop"] += 1
            
            else:
                preflop_aggression_features[curr_player_id]["5bet_plus_preflop"] += 1

            # Record VPIP counter
            preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1
            preflop_aggression_features[curr_player_id][f"preflop_aggression_frequency_numerator"] += 1
            
            current_bet_type = new_bet_type 
            aggressor = curr_player_id
            
            # Steal will no longer be possible following a bet
            steal_possible = False
            limp_pot = False


        elif CHECK_CALL in action:
            
            # Check BB's actions
            if curr_player_id == player_in_bb:
                if limp_pot:
                    # BB checking his action after we've had some limpers
                    preflop_aggression_features[curr_player_id]["bb_check_preflop"] = 1

                    # Do not increment Aggression Frequency counter for checks - subtract one here to counter original increment
                    preflop_aggression_features[curr_player_id][f"preflop_aggression_frequency_denominator"] -= 1
                    continue
                
                elif current_bet_type == 2:
                    # BB defends and calls an open
                    preflop_aggression_features[curr_player_id]["defended_bb_preflop"] += 1
                    preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1
                    
                
            # Remaining actions will all be Calls 
            
            # Limp
            if limp_pot:
                preflop_aggression_features[curr_player_id]["limp_preflop"] += 1
                preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1

                # Steal will no longer be possible following a limp
                steal_possible = False
                
            # Calls a bet
            else:
                # Check if the player has limp-called
                if last_action == "limp":
                    # Document this as a "limp-call" action, and reset the "limp" action - want to decifer between these
                    preflop_aggression_features[curr_player_id]["limp_call_preflop"] += 1
                    preflop_aggression_features[curr_player_id]["limp_preflop"] = 0
                    
                # Regardless of whether the player limp-called / cold-called / regular called, document this here
                if current_bet_type < 5:
                    preflop_aggression_features[curr_player_id][f"call_{current_bet_type}bet_preflop"] += 1
                    preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1
                    
                else:
                    preflop_aggression_features[curr_player_id][f"call_5bet_plus_preflop"] += 1
                    preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1


            # Record VPIP counter
            preflop_aggression_features[curr_player_id][f"vpip_counter"] = 1
            
            # Update Stacks
            remainder = current_bet - already_invested
            player_stack[curr_player_id] = round(player_stack[curr_player_id] - remainder, 2)
            
            # Check if the call puts the player all-in
            if round(player_stack[curr_player_id], 2) <= 0:
                preflop_aggression_features[curr_player_id]["allin_preflop"] = 1
                all_in_players.append(curr_player_id)
                
            # Update bet tracker
            if limp_pot:
                player_bets[curr_player_id] = {
                    "bet_type": "limp",
                    "size": current_bet   
                }
            else:
                player_bets[curr_player_id] = {
                    "bet_type": f"calling_{current_bet_type}bet",
                    "size": current_bet   
                }
                     
                        
        else:
            # This should be folds
            if "blind" == last_action:
                if steal_attempted:
                    preflop_aggression_features[curr_player_id]["folded_to_steal"] = 1
                
                if aggressor != None:
                    preflop_aggression_features[curr_player_id]["fold_to_open_preflop"] = 1
                else:
                    preflop_aggression_features[curr_player_id]["fold_preflop"] = 1
            
            elif "limp" == last_action:
                preflop_aggression_features[curr_player_id]["limp_fold_preflop"] = 1
                
            elif "call" in last_action:
                preflop_aggression_features[curr_player_id][f"fold_after_{last_action}_preflop"] = 1
            
            else:
                if int(last_action[0]) < 5:
                    preflop_aggression_features[curr_player_id][f"fold_after_{last_action}ting_preflop"] = 1
                else:
                    preflop_aggression_features[curr_player_id][f"fold_after_5betting_plus_preflop"] = 1
                    
                                
            # Remove player from list of active players
            active_players.remove(curr_player_id)
            
           
    return preflop_aggression_features, aggressor, player_stack, active_players, all_in_players
    
    
def postflop_actions(actions: list[str], all_players: list[str], active_players: list[str], player_stack: dict, previous_aggressor: None, street: str):
    
    aggression_features = {
        player_id: {
            f"{street}_aggression_frequency_numerator": 0,
            f"{street}_aggression_frequency_denominator": 0,
            
            f"fold_{street}": 0,
            f"fold_to_cbet_{street}": 0,
            f"fold_to_raise_{street}": 0,
            f"fold_to_donk_bet_{street}": 0,
            
            f"check_{street}": 0,
            f"checked_cbet_option_{street}": 0,
            
            f"call_{street}": 0,
            f"check_call_{street}": 0,
            
            f"bet_{street}": 0,
            
            f"c_bet_{street}": 0,
            f"option_to_cbet_{street}": 0,
            
            f"donk_bet_{street}": 0,
            f"option_to_donk_bet_{street}": 0,
            
            f"raise_{street}": 0,
            f"check_raise_{street}": 0,
            
            f"allin_{street}": 0,
        }
        for player_id in all_players        
    }
    
    if len(actions) == 0:
        return aggression_features, None, {}, []
    
    current_bet = 0
    current_bet_type = 0
    
    current_aggressor = None
    
    if previous_aggressor != None:
        c_bet_possible = True
        donk_bet_possible = True
    else:
        c_bet_possible = False
        donk_bet_possible = False
        
    c_bet_occured = False
    donk_bet_occured = False
    
    player_bets = {
        player: {
            "bet_type": None,
            "size": 0
        }
        for player in active_players
    }

        
    for action in actions:
        
        curr_player_id = identify_player_id_from_action(action, all_players)
        
        last_action = player_bets.get(curr_player_id).get("bet_type")
        already_invested = player_bets.get(curr_player_id).get("size")
        
        
        # Monitor donk bet possibility
        if curr_player_id == previous_aggressor and donk_bet_possible:
            # Once action has reached the previous aggressor, donk bet can no longer occur
            donk_bet_possible = False 
            
        # Check if C bet is possible
        if curr_player_id == previous_aggressor and current_aggressor == None:
            aggression_features[curr_player_id][f"option_to_cbet_{street}"] += 1
        
        # Check if Donk bet is possible
        elif donk_bet_possible and curr_player_id != previous_aggressor:
            aggression_features[curr_player_id][f"option_to_donk_bet_{street}"] += 1
            
        # Track Aggression Frequency Denominator
        aggression_features[curr_player_id][f"{street}_aggression_frequency_denominator"] += 1
            
        
        if BET in action:
            
            new_bet_type = current_bet_type + 1
                    
            current_bet = float(action.split()[-1])
            
            # Check if this player has previously invested chips into the pot on this street - maybe they are limp-calling,
            # In this case, we must only subtract the difference, since we have already subtracted the limp from their stack
            remainder = current_bet - already_invested
            # Now update the tracker
            player_bets[curr_player_id] = {
                "bet_type": f"{new_bet_type}bet",
                "size": current_bet   
            }
            
            # Update stacks following bets
            player_stack[curr_player_id] = round(player_stack[curr_player_id] - remainder, 2)
            
            
            # Check for an All In
            if round(player_stack[curr_player_id], 2) <= 0:
                aggression_features[curr_player_id][f"allin_{street}"] += 1
                     
                      
            # Donk Bet
            if c_bet_possible and curr_player_id != previous_aggressor and current_aggressor == None:
                aggression_features[curr_player_id][f"donk_bet_{street}"] += 1
                donk_bet_occured = True
            
            # C bet
            elif c_bet_possible and curr_player_id == previous_aggressor and current_aggressor == None:
                aggression_features[curr_player_id][f"c_bet_{street}"] += 1
                c_bet_occured = True
            
            # Regular Bet (first bet on this street)
            elif previous_aggressor == None and current_aggressor == None:
                aggression_features[curr_player_id][f"bet_{street}"] += 1
            
            # Check Raise Bet
            elif current_aggressor != None and last_action == 'check':
                aggression_features[curr_player_id][f"check_raise_{street}"] += 1
            
            # Raise Bet
            else:
                aggression_features[curr_player_id][f"raise_{street}"] += 1
                
            # Increment Aggression Frequency Counter
            aggression_features[curr_player_id][f"{street}_aggression_frequency_numerator"] += 1
            
            
            current_bet_type = new_bet_type 
            current_aggressor = curr_player_id
            
            c_bet_possible = False
            donk_bet_possible = False
            
            
        elif CHECK_CALL in action:
            
            # Checks
            if current_aggressor == None:
                
                if c_bet_possible and curr_player_id == previous_aggressor:
                    aggression_features[curr_player_id][f"checked_cbet_option_{street}"] = 1
                    c_bet_possible = False
                
                else:
                    aggression_features[curr_player_id][f"check_{street}"] += 1
                
                # Update bet tracker
                player_bets[curr_player_id] = {
                    "bet_type": 'check',
                    "size": 0   
                }
                
                # Do not increment Aggression Frequency counter for checks - subtract one here to counter original increment
                aggression_features[curr_player_id][f"{street}_aggression_frequency_denominator"] -= 1
                
                
            # Calls
            else:
                if last_action == 'check':
                    aggression_features[curr_player_id][f"check_call_{street}"] = 1
                    
                    # Going to differentiate between check-calls and regular checks
                    aggression_features[curr_player_id][f"check_{street}"] = 0
                    
                
                else:
                    aggression_features[curr_player_id][f"call_{street}"] += 1

                # Update bet tracker
                player_bets[curr_player_id] = {
                    "bet_type": f"calling_{current_bet_type}bet",
                    "size": current_bet   
                }
                
                # Update Stacks
                remainder = current_bet - already_invested
                player_stack[curr_player_id] = round(player_stack[curr_player_id] - remainder, 2)
                
                # Check if the call puts the player all-in
                if round(player_stack[curr_player_id], 2) <= 0:
                    aggression_features[curr_player_id][f"allin_{street}"] = 1

            
        else:
            
            if c_bet_occured and current_bet_type == 1:
                aggression_features[curr_player_id][f"fold_to_cbet_{street}"] = 1
            
            elif donk_bet_occured and current_bet_type == 1:
                aggression_features[curr_player_id][f"fold_to_donk_bet_{street}"] = 1
            
            elif last_action is not None and "bet" in last_action and curr_player_id != current_aggressor:
                aggression_features[curr_player_id][f"fold_to_raise_{street}"] = 1
                                
            else:
                aggression_features[curr_player_id][f"fold_{street}"] = 1
            
            
            active_players.remove(curr_player_id)
    

    return aggression_features, current_aggressor, player_stack, active_players


def showdown_actions(actions: list[str], players: list[str], community_cards: str, all_in_preflop: bool, all_in_preflop_players: list[str] = []):

    # Showdown Statistics
    showdown_stats = {
        player_id: {
            "total_hands_won": 0,
            "total_split_pots": 0,
            
            "went_to_showdown": 0,
            "won_at_showdown": 0
        }
        for player_id in players
    }
    
    if len(actions) == 0 or len(community_cards) == 0:
        # If there is no showdown actions or community cards, means the hand has ended early because everyone folded.
        
        winner_found = True
        
        return showdown_stats, winner_found
    
    winner_found = False
    
    # Initiate Poker Hand Evaluator
    evaluator = Evaluator()

    # Format community cards as required by Evaluator
    new_community_cards = [
        Card.new(community_cards[i:i+2])
        for i in range(0, len(community_cards), 2)
    ]
    
    hand_scores = {}

    for hand in actions:
        player, _, hole_str = hand.split()
        
        player_position = int(player[STRING_INDEX_FOR_POSITION:])
        player_id = players[player_position - 1]
        
        # Record Showdown count - do not increment for all in pre flop players
        if not all_in_preflop and player_id not in all_in_preflop_players:
            showdown_stats[player_id]["went_to_showdown"] = 1
        
        # Skip hand if player mucks
        if "?" in hole_str:
            continue
        
        hole_cards = [
            Card.new(hole_str[i:i+2])
            for i in range(0, len(hole_str), 2)
        ]
        
        hand_scores[player_id] = evaluator.evaluate(new_community_cards, hole_cards)


    if not hand_scores:
        # Some outlier hands do not show any cards at showdown
        # Excluding these from the data
        return showdown_stats, winner_found
    
    # Need to find all winners of the hand - Can on occasion have multiple winners (split pots)
    min_score = min(hand_scores.values())
    winners = [player_id for player_id, score in hand_scores.items() if score == min_score]


    if len(winners) > 1:
        for winner in winners:
            showdown_stats[winner]["split_pot"] = 1
    
    else:
        if not all_in_preflop: 
            showdown_stats[winners[0]]["won_at_showdown"] = 1
        
        showdown_stats[winners[0]]["total_hands_won"] = 1

                    
    winner_found = True
    
    return showdown_stats, winner_found




#### Unit Tests ####

def test_preflop_actions():
    stacks = [1730.50, 1702.50, 1127.50, 2264.40, 2314, 1285.50]
    blinds = [5, 10, 0, 0, 0, 0]
    players = ['sb', 'bb', 'utg', 'mid', 'co', 'd']
    
    all_actions = [
        # 1. BB check (limpers, BB gets free look)
        ['p3 cc', 'p4 cc', 'p5 f', 'p6 f', 'p1 f', 'p2 cc'],

        # 2. Limp fold (p3 limps, folds to raise)
        ['p3 cc', 'p4 cc', 'p5 cbr 45', 'p6 f', 'p1 f', 'p2 f', 'p3 f', 'p4 cc'],

        # 3. Limp raise (p4 limps, then raises after p5 opens)
        ['p3 cc', 'p4 cc', 'p5 cbr 60', 'p6 f', 'p1 f', 'p2 f', 'p3 f', 'p4 cbr 230', 'p5 cc'],

        # 4. 3bet then fold to 4bet
        ['p3 f', 'p4 cbr 50', 'p5 cbr 150', 'p6 f', 'p1 f', 'p2 f', 'p4 cbr 400', 'p5 f'],

        # 5. Cold call then fold to squeeze
        ['p3 f', 'p4 cbr 50', 'p5 cc', 'p6 cbr 175', 'p1 f', 'p2 f', 'p3 f', 'p4 f', 'p5 f'],

        # 6. BB walk (everyone folds to BB, BB gets free hand)
        # Expected: all others fold_preflop=1, bb gets bb_check_preflop=1
        ['p3 f', 'p4 f', 'p5 f', 'p6 f', 'p1 f', 'p2 cc'],

        # 7. BB defends against open raise
        # Expected: bb defended_bb_preflop=1, option_to_defend_bb_preflop=1
        ['p3 f', 'p4 f', 'p5 cbr 30', 'p6 f', 'p1 f', 'p2 cc'],

        # 8. BB raises (BB raise preflop) against limpers
        # Expected: bb bb_raise_preflop=1, p3/p4 limp_fold_preflop=1
        ['p3 cc', 'p4 cc', 'p5 f', 'p6 f', 'p1 f', 'p2 cbr 45', 'p3 f', 'p4 f'],

        # 9. Steal attempt from CO (p5), BB folds
        # Expected: co attempted_steal=1, sb folded_to_steal=1, bb folded_to_steal=1
        ['p3 f', 'p4 f', 'p5 cbr 30', 'p6 f', 'p1 f', 'p2 f'],

        # 10. Steal attempt called by BB
        # Expected: co attempted_steal=1, bb faced_attempt_to_steal=1, defended_bb_preflop=1
        ['p3 f', 'p4 f', 'p5 cbr 30', 'p6 f', 'p1 f', 'p2 cc'],

        # 11. 5bet shove
        # Expected: p4 2bet=1, 4bet=1, faced_3bet=1, faced_5bet=1, fold_after_4betting=1
        #           p5 3bet=1, 5bet_plus=1, faced_4bet=1
        ['p3 f', 'p4 cbr 50', 'p5 cbr 150', 'p6 f', 'p1 f', 'p2 f', 'p4 cbr 400', 'p5 cbr 900', 'p4 f'],

        # 12. Limp call (p3 limps, faces raise, calls)
        # Expected: p3 limp_preflop=0, limp_call_preflop=1, call_2bet_preflop=1
        ['p3 cc', 'p5 cbr 40', 'p6 f', 'p1 f', 'p2 f', 'p4 f', 'p3 cc'],

        # 13. Multiple limpers, one raises, some fold some call
        # Expected: p3 limp_fold=1, p4 limp_call=1, p5 2bet=1
        ['p3 cc', 'p4 cc', 'p5 cbr 40', 'p6 f', 'p1 f', 'p2 f', 'p3 f', 'p4 cc'],

        # 14. SB completes (limp from SB), BB raises, SB folds
        # Expected: p1 limp_preflop=0, limp_fold_preflop=1, p2 bb_raise_preflop=1
        ['p3 f', 'p4 f', 'p5 f', 'p6 f', 'p1 cc', 'p2 cbr 40', 'p1 f'],

        # 15. All in preflop - 3bet shove called
        # Expected: p4 2bet=1, call_3bet=1, allin=1, faced_3bet=1
        #           p5 3bet=1, allin=1
        ['p3 f', 'p4 cbr 50', 'p5 cbr 1127', 'p6 f', 'p1 f', 'p2 f', 'p4 cc'],
    ]
    
    for actions in all_actions:
        preflop_aggression_features, aggressor, current_stacks, all_in_preflop_players = preflop_actions(actions, players, stacks, blinds)

        pprint.pprint(preflop_aggression_features)
        print("\n")


def test_postflop_actions():
    
    test_cases = [
    # C bet possible but checks through
    {
        "actions": ['p3 cc', 'p5 cc', 'p6 cc'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co', 'd'],
        "player_stack": {'utg': 1000, 'co': 1000, 'd': 1000},
        'previous_aggressor': 'utg'
    },

    # Previous aggressor c bets and players fold
    {
        "actions": ['p3 cbr 20', 'p5 f', 'p6 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co', 'd'],
        "player_stack": {'utg': 1000, 'co': 1000, 'd': 1000},
        'previous_aggressor': 'utg'
    },

    # C bet called then turn seen
    # Expected: utg c_bet=1, co call_flop=1, both saw_turn=1
    {
        "actions": ['p3 cbr 20', 'p5 cc'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': 'utg'
    },

    # Donk bet then previous aggressor folds
    # Expected: bb donk_bet=1, d fold_to_donk_bet=1, bb saw_turn=1
    {
        "actions": ['p2 cbr 20', 'p6 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['bb', 'd'],
        "player_stack": {'bb': 1000, 'd': 1000},
        'previous_aggressor': 'd'
    },

    # Check raise
    # Expected: co check=1, check_raise=1, utg c_bet=1, fold_to_raise=1
    {
        "actions": ['p3 cc', 'p5 cbr 20', 'p3 cbr 90', 'p5 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': 'co'
    },

    # No previous aggressor, regular bet and call
    # Expected: utg bet_flop=1, co call_flop=1, both saw_turn=1
    {
        "actions": ['p3 cbr 20', 'p5 cc'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': None
    },

    # All in on flop
    # Expected: utg c_bet=1, allin=1, co call_flop=1, allin=1
    {
        "actions": ['p3 cbr 1000', 'p5 cc'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': 'utg'
    },

    # Multiway pot, donk bet, one calls, one folds
    # Expected: bb donk_bet=1, co call_flop=1, d fold_to_donk_bet=1
    #           bb saw_turn=1, co saw_turn=1, d saw_turn=0
    {
        "actions": ['p2 cbr 20', 'p5 cc', 'p6 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['bb', 'co', 'd'],
        "player_stack": {'bb': 1000, 'co': 1000, 'd': 1000},
        'previous_aggressor': 'd'
    },

    # Check fold - player checks then folds to a bet
    # Expected: co check_fold=1, utg bet_flop=1
    {
        "actions": ['p3 cc', 'p5 cbr 20', 'p3 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': None
    },

    # C bet then raise then fold
    # Expected: utg c_bet=1, fold_to_raise=1, co raise_flop=1
    {
        "actions": ['p3 cbr 20', 'p5 cbr 60', 'p3 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co'],
        "player_stack": {'utg': 1000, 'co': 1000},
        'previous_aggressor': 'utg'
    },
    
    # Player calls cbet, then a raise occurs and they fold
    {
        "actions": ['p3 cbr 20', 'p5 cc', 'p6 cbr 100', 'p3 f', 'p5 f'],
        "all_players": ['sb', 'bb', 'utg', 'mid', 'co', 'd'],
        "active_players": ['utg', 'co', 'd'],
        "player_stack": {'utg': 1000, 'co': 1000, 'd': 1000},
        'previous_aggressor': 'utg'
    },
]
    
    
    for test in test_cases:
        
        actions = test.get("actions")
        all_players = test.get("all_players")
        active_players = test.get("active_players")
        player_stack = test.get("player_stack")
        previous_aggressor = test.get("previous_aggressor")
    
        flop_aggression_features, current_aggressor, _, new_active_players = postflop_actions(actions, all_players, active_players, player_stack, previous_aggressor, street="flop")

        pprint.pprint(flop_aggression_features)
        print(current_aggressor)
        print(new_active_players)
        print("\n")
        
    return




def main():
    
    """
    hf = {
        "variant": 'NT',
        "ante_trimming_status": False,
        "antes": [0, 0],
        "blinds_or_straddles": [0.25, 0.50],
        "min_bet": 0.50,
        "starting_stacks": [14.55, 23.30],
        # "actions": ['d dh p1 ????', 'd dh p2 ????', 'p2 cbr 1.50', 'p1 cbr 14.55', 'p2 cc', 'p1 sm ????', 'p2 sm ????', 'd db 8c8d5s', 'p1 sm ????', 'p2 sm ????', 'd db Ac', 'p1 sm ????', 'p2 sm ????', 'd db 9c', 'p1 sm AhKh', 'p2 sm AdKd'],
        "actions": ['d dh p1 ????', 'd dh p2 ????', 'p2 cbr 1.50', 'p1 cc', 'd db 8c8d5s', 'p1 cbr 13.05', 'p2 cc', 'p1 sm ????', 'p2 sm ????', 'd db Ac', 'p1 sm ????', 'p2 sm ????', 'd db 9c', 'p1 sm KcJs', 'p2 sm Jh5h'],
        "venue": 'PokerStars',
        "time": "00:59:48",
        "day": 1,
        "month": 7,
        "year": 2009,
        "hand": 59940193164,
        "seats": [1, 2],
        "seat_count": 2,
        "table": '9Puy2HWN1RQe5SSjq162gA',
        "players": ['Fp/oksNpipCrD2MJ2pH20g', 'tDV+zhxH9+3DkJDzoTERyg'],
        "currency_symbol": '$',
        "time_zone_abbreviation": 'ET'
    }
    """
    """ 
    hf = {
        "variant": 'NT',
        "ante_trimming_status": False,
        "antes": [0, 0, 0],
        "blinds_or_straddles": [0.25, 0.50, 0],
        "min_bet": 0.50,
        "starting_stacks": [140.75, 50.50, 58.60],
        "actions": ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'p3 f', 'p1 f'],
        "venue": 'Full Tilt Poker',
        "time": '09:18:20',
        "day": 18,
        "month": 7,
        "year": 2009,
        "hand": 26931213258,
        "seats": [4, 2, 3],
        "table": 'NVLeBaR6KvBm8pLHGiXzRQ',
        "players": ['KBw5JY0lN/jJJcqfgU4KZA', 'bxV8hJgD1ocawYdKPnkruA', 'VpOvkOV5gzk9ElKvJoV8FQ'],
        "winnings": [0, 0, 0],
        "currency_symbol": '$',
        "time_zone_abbreviation": 'ET'
    }
    """
    """
    hf = {
    "variant": 'NT',
    "ante_trimming_status": False,
    "antes": [2.50, 2.50, 2.50, 2.50, 2.50, 2.50],
    "blinds_or_straddles": [5, 10, 0, 0, 0, 0],
    "min_bet": 10,
    "starting_stacks": [1492.50, 2107.40, 1960, 1146, 1762.50, 1980],
    "actions": ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'p3 f', 'p4 cbr 40', 'p5 cc', 'p6 cc', 'p1 cc', 'p2 cc', 'd db Kc7s4h', 'p1 cc', 'p2 cc', 'p4 cbr 75', 'p5 cc', 'p6 f', 'p1 cc', 'p2 cc', 'd db 6s', 'p1 cc', 'p2 cc', 'p4 cbr 225', 'p5 cc', 'p1 f', 'p2 cc', 'd db 9d', 'p2 cc', 'p4 cbr 803.50', 'p5 cc', 'p2 f', 'p4 sm 9h9c', 'p5 sm AsAd'],
    "venue": 'Absolute Poker',
    "time": '00:02:58',
    "day": 1,
    "month": 7,
    "year": 2009,
    "hand": 3017254774,
    "seats": [2, 3, 4, 5, 6, 1],
    "table": 'CLEO AVE',
    "players": ['XrM1XlN29RxmLx3oZHhG0w', 'X+u4T/E5ANkyZLKm1YjqwQ', 'wyXD1O26Buq3VWHAij37Jg', '3wT3m+GDGtVWU1KR2MWJ1Q', '/P+7Z0P/b7YiK60FW9dRAQ', 'eXXdS46B0E4apgZgp7gHFw'],
    "currency_symbol": '$',
    "time_zone_abbreviation": 'ET',
    }
    """
    hf = {
        "variant": 'NT',
        "ante_trimming_status": False,
        "antes": [2.50, 2.50, 2.50, 2.50, 2.50, 2.50],
        "blinds_or_straddles": [5, 10, 0, 0, 0, 0],
        "min_bet": 10,
        "starting_stacks": [1492.50, 2107.40, 1960, 1146, 1762.50, 1980],
        "actions": ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'p3 f', 'p4 f', 'p5 f', 'p6 cbr 25', 'p1 cc', 'p2 cc', 'd db Kc7s4h', 'p1 cc', 'p2 cc',  'p6 cbr 40', 'p1 f', 'p2 f'],
        "venue": 'Absolute Poker',
        "time": '00:02:58',
        "day": 1,
        "month": 7,
        "year": 2009,
        "hand": 3017254774,
        "seats": [2, 3, 4, 5, 6, 1],
        "table": 'CLEO AVE',
        "players": ['XrM1XlN29RxmLx3oZHhG0w', 'X+u4T/E5ANkyZLKm1YjqwQ', 'wyXD1O26Buq3VWHAij37Jg', '3wT3m+GDGtVWU1KR2MWJ1Q', '/P+7Z0P/b7YiK60FW9dRAQ', 'eXXdS46B0E4apgZgp7gHFw'],
        "currency_symbol": '$',
        "time_zone_abbreviation": 'ET',
    }

    actions = hf.get("actions")
    
    street_actions, community_cards, all_in_preflop = split_actions_into_streets(actions)
    
    players = hf.get("players")
    stacks = hf.get("starting_stacks")
    blinds = hf.get("blinds_or_straddles")
    antes = hf.get("antes")
    
    player_stats = process_all_actions(actions, players, stacks, blinds, antes)
  
    for player, stats in player_stats.items():
        print(player, players.index(player)+1)
        for key, value in stats.items():
            if "steal" in key:
                print(key, value)
                
        print()
    
    
    # pprint.pprint(player_stats)
    
        
        
if __name__ == "__main__":
    
    main()
