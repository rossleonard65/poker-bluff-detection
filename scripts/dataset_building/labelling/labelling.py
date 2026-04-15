import pandas as pd
import numpy as np
from collections import Counter

# --------------------------
# Card rank mapping
# --------------------------
RANK_MAP = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6,
    '7': 7, '8': 8, '9': 9, 'T': 10,
    'J': 11, 'Q': 12, 'K': 13, 'A': 14
}

# --------------------------
# Parse cards
# --------------------------
def parse_cards(cards):
    if isinstance(cards, (list, tuple, np.ndarray)):
        if len(cards) == 0:
            return None
        cards = cards[0].split()[-1]

    if not isinstance(cards, str):
        return None

    if cards == '????' or len(cards) % 2 != 0:
        return None

    try:
        return [(RANK_MAP[cards[i]], cards[i+1]) for i in range(0, len(cards), 2)]
    except:
        return None

# --------------------------
# Extract boards
# --------------------------
def get_board(row):
    board = []
    for col in ('cards_flop', 'cards_turn', 'cards_river'):
        cards = parse_cards(row[col])
        if cards:
            board.extend(cards)
    return board if len(board) >= 3 else None

def get_flop_board(row):
    flop = parse_cards(row['cards_flop'])
    return flop if flop and len(flop) == 3 else None

def get_turn_board(row):
    flop = parse_cards(row['cards_flop'])
    turn = parse_cards(row['cards_turn'])
    if flop and turn:
        return flop + turn
    return None

# --------------------------
# Known showdown check
# --------------------------
def has_known_showdown(v):
    cards = parse_cards(v)
    return cards is not None and len(cards) == 2

# --------------------------
# Hand evaluation
# --------------------------
def evaluate_hand(cards):
    ranks = [r for r, _ in cards]
    suits = [s for _, s in cards]
    rank_counts = Counter(ranks)
    suit_counts = Counter(suits)

    flush_suit = None
    for s, c in suit_counts.items():
        if c >= 5:
            flush_suit = s
            break

    uniq_ranks = sorted(set(ranks))
    straights = []
    for i in range(len(uniq_ranks) - 4):
        if uniq_ranks[i+4] - uniq_ranks[i] == 4:
            straights.append(uniq_ranks[i+4])
    if set([14, 2, 3, 4, 5]).issubset(uniq_ranks):
        straights.append(5)

    if flush_suit:
        flush_cards = sorted([r for r,s in cards if s==flush_suit])
        for i in range(len(flush_cards)-4):
            if flush_cards[i+4]-flush_cards[i]==4:
                return 9, [flush_cards[i+4]]
        if set([14,2,3,4,5]).issubset(flush_cards):
            return 9, [5]

    quads = [r for r,c in rank_counts.items() if c==4]
    if quads:
        kicker = max([r for r in ranks if r not in quads])
        return 8, quads + [kicker]

    trips = [r for r,c in rank_counts.items() if c==3]
    pairs = [r for r,c in rank_counts.items() if c==2]
    if trips and (pairs or len(trips)>1):
        t = max(trips)
        p = max(pairs) if pairs else min(trips)
        return 7, [t,p]

    if flush_suit:
        flush_cards = sorted([r for r,s in cards if s==flush_suit], reverse=True)
        return 6, flush_cards[:5]

    if straights:
        return 5, [max(straights)]

    if trips:
        kicker = sorted([r for r in ranks if r not in trips], reverse=True)[:2]
        return 4, [max(trips)] + kicker

    if len(pairs) >= 2:
        top2 = sorted(pairs, reverse=True)[:2]
        kicker = max([r for r in ranks if r not in top2])
        return 3, top2 + [kicker]

    if len(pairs) == 1:
        kicker = sorted([r for r in ranks if r != pairs[0]], reverse=True)[:3]
        return 2, [pairs[0]] + kicker

    return 1, sorted(ranks, reverse=True)[:5]

# --------------------------
# Rule names
# --------------------------
RULE_NAMES = {
    0: "Weak Pair Fallback",
    1: "Paired Board",
    2: "Three Straight",
    3: "Four Straight",
    4: "Three Flush",
    5: "Four Flush",
    6: "Trips",
    7: "Full House on Board",
    8: "Quads on Board"
}

# --------------------------
# EMHS logic
# --------------------------
def ranks_and_suits(cards):
    ranks = [r for r,_ in cards]
    suits = [s for _,s in cards]
    return ranks, suits

def has_n_connected(ranks, n):
    uniq = sorted(set(ranks))
    for i in range(len(uniq)-n+1):
        if uniq[i+n-1]-uniq[i]==n-1:
            return True
    return False

def determine_emhs(board):
    ranks, suits = ranks_and_suits(board)
    rank_counts = Counter(ranks)
    suit_counts = Counter(suits)

    is_paired = any(c==2 for c in rank_counts.values())
    is_trips = any(c==3 for c in rank_counts.values())
    is_quads = any(c==4 for c in rank_counts.values())
    is_full_house = sorted(rank_counts.values())==[2,3]

    three_flush = any(c>=3 for c in suit_counts.values())
    four_flush = any(c>=4 for c in suit_counts.values())

    three_straight = has_n_connected(ranks,3)
    four_straight = has_n_connected(ranks,4)

    if is_quads:
        return 8, lambda v: evaluate_hand(v+board)[0] >= 8
    if is_full_house:
        return 7, lambda v: evaluate_hand(v+board)[0] >= 7
    if is_trips:
        return 6, lambda v: evaluate_hand(v+board)[0] >= 4
    if four_flush:
        return 5, lambda v: evaluate_hand(v+board)[0] >= 6
    if three_flush:
        return 4, lambda v: evaluate_hand(v+board)[0] >= 3
    if four_straight:
        return 3, lambda v: evaluate_hand(v+board)[0] >= 5
    if three_straight:
        return 2, lambda v: evaluate_hand(v+board)[0] >= 3
    if is_paired:
        return 1, lambda v: evaluate_hand(v+board)[0] >= 3

    return 0, lambda v: evaluate_hand(v+board)[0] > 1

# --------------------------
# Helper: EMHS from board
# --------------------------
def get_emhs_rule_from_board(board):
    if board is None:
        return None
    rule_id, _ = determine_emhs(board)
    return rule_id

# --------------------------
# Row classification
# --------------------------
def classify_row(row):
    board = get_board(row)
    villain = parse_cards(row['villain_action_showdown'])

    if board is None or villain is None:
        return None, None, None

    rule_id, emhs_check = determine_emhs(board)
    bet_type = 'value' if emhs_check(villain) else 'bluff'
    rule_name = RULE_NAMES.get(rule_id, "Unknown")

    return bet_type, rule_id, rule_name

# --------------------------
# Main processing
# --------------------------
def process_file(input_path, output_path):
    df = pd.read_parquet(input_path)

    # Existing classification (river)
    mask = df['villain_action_showdown'].apply(has_known_showdown)
    
    results = df.loc[mask].apply(
        classify_row, axis=1, result_type="expand"
    )
    
    results.columns = ['bet_type','emhs_rule_id','rule_name']

    df.loc[mask, ['bet_type','emhs_rule_id','rule_name']] = results.values

    #Flop + Turn EMHS
    df['flop_emhs_rule_id'] = df.apply(
        lambda row: get_emhs_rule_from_board(get_flop_board(row)),
        axis=1
    )

    df['turn_emhs_rule_id'] = df.apply(
        lambda row: get_emhs_rule_from_board(get_turn_board(row)),
        axis=1
    )

    # Optional: rule names
    df['flop_rule_name'] = df['flop_emhs_rule_id'].map(RULE_NAMES)
    df['turn_rule_name'] = df['turn_emhs_rule_id'].map(RULE_NAMES)

    df = df[mask]
    df.to_parquet(output_path, index=False)
    
    print(f"Saved output to {output_path}")

# --------------------------
# CLI entry
# --------------------------
if __name__ == "__main__":
    # import argparse

    # parser = argparse.ArgumentParser(description="EMHS Poker Classifier")
    # parser.add_argument("input", help="Input parquet file")
    # parser.add_argument("output", help="Output parquet file")

    # args = parser.parse_args()
    
    input = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_raw.parquet"
    output = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_labelled.parquet"
    process_file(input, output)