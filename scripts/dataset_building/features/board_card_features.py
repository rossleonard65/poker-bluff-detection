import pandas as pd


# -------------------------------------------------------------------------
# Card Parsing
# -------------------------------------------------------------------------

RANK_MAP = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8,
    '9': 9, 'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14
}

BROADWAY_RANKS = {10, 11, 12, 13, 14}


def parse_card(card: str) -> tuple[int, str]:
    """
    Parses a card string like 'Jd', 'Tc', 'Ah' into (rank, suit).
    Returns (rank as int, suit as str).
    """
    card = card.strip()
    rank_str = card[:-1]  # everything except last character
    suit_str = card[-1].lower()
    rank = RANK_MAP.get(rank_str.upper(), 0)
    return rank, suit_str


def parse_cards(cards_str: str) -> list[tuple[int, str]]:
    """
    Parses a string of concatenated cards like 'Jd7sKc' into a list of (rank, suit) tuples.
    Cards are always 2 characters each.
    """
    cards_str = cards_str.strip()
    cards = []
    for i in range(0, len(cards_str), 2):
        card_str = cards_str[i:i+2]
        if len(card_str) == 2:
            cards.append(parse_card(card_str))
    return cards


# -------------------------------------------------------------------------
# Individual Feature Extractors
# -------------------------------------------------------------------------

def get_ranks(cards: list[tuple[int, str]]) -> list[int]:
    return [r for r, s in cards]

def get_suits(cards: list[tuple[int, str]]) -> list[str]:
    return [s for r, s in cards]

def dominant_suit_count(cards: list[tuple[int, str]]) -> int:
    """Count of the most frequently appearing suit."""
    suits = get_suits(cards)
    if not suits:
        return 0
    return max(suits.count(s) for s in set(suits))

def flush_possible(cards: list[tuple[int, str]], threshold: int = 3) -> int:
    """Returns 1 if any suit appears >= threshold times."""
    return int(dominant_suit_count(cards) >= threshold)

def flush_draw(cards: list[tuple[int, str]]) -> int:
    """Returns 1 if exactly 2 cards share a suit on the flop (flush draw present)."""
    return int(dominant_suit_count(cards) == 2)

def board_paired(cards: list[tuple[int, str]]) -> int:
    """Returns 1 if any rank appears 2+ times."""
    ranks = get_ranks(cards)
    return int(len(ranks) != len(set(ranks)))

def board_trips(cards: list[tuple[int, str]]) -> int:
    """Returns 1 if any rank appears 3+ times."""
    ranks = get_ranks(cards)
    return int(any(ranks.count(r) >= 3 for r in set(ranks)))

def broadway_count(cards: list[tuple[int, str]]) -> int:
    """Count of broadway cards (T, J, Q, K, A) on the board."""
    return sum(1 for r, s in cards if r in BROADWAY_RANKS)

def connectedness(cards: list[tuple[int, str]]) -> int:
    """
    Measures how connected the board ranks are.
    Computed as 5 - (max_rank - min_rank) for the closest 3-card window,
    capped between 0 and 5. Higher = more connected.
    """
    ranks = sorted(set(get_ranks(cards)))
    if len(ranks) < 2:
        return 5  # single rank = maximally connected

    # find the tightest window across all combinations of ranks
    min_gap = float('inf')
    for i in range(len(ranks)):
        for j in range(i + 1, len(ranks)):
            gap = ranks[j] - ranks[i]
            min_gap = min(min_gap, gap)

    return max(0, 5 - min_gap)

def straight_possible(cards: list[tuple[int, str]]) -> int:
    """
    Returns 1 if 3+ board cards fall within any 5-rank window.
    Indicates a straight is possible or likely on this board.
    """
    ranks = sorted(set(get_ranks(cards)))
    for low in range(2, 11):  # windows: 2-6, 3-7, ..., 10-A
        high = low + 4
        count = sum(1 for r in ranks if low <= r <= high)
        if count >= 3:
            return 1
    return 0


# -------------------------------------------------------------------------
# River-Specific Features
# -------------------------------------------------------------------------

def river_completes_flush(flop_cards, river_card) -> int:
    """
    Returns 1 if the river card matches the suit of 2+ flop cards,
    completing or threatening a flush.
    """
    flop_suits = get_suits(flop_cards)
    river_suit = river_card[1]
    return int(flop_suits.count(river_suit) >= 2)

def river_completes_straight(all_board_cards_before_river, river_card) -> int:
    """
    Returns 1 if adding the river card creates a new straight possibility
    that didn't exist before (i.e. 3+ cards in a 5-rank window including river).
    """
    river_rank = river_card[0]
    prior_ranks = sorted(set(get_ranks(all_board_cards_before_river)))

    # check if river card is the card that tips a window to 3+
    for low in range(2, 11):
        high = low + 4
        prior_count = sum(1 for r in prior_ranks if low <= r <= high)
        river_in_window = int(low <= river_rank <= high)
        if prior_count + river_in_window >= 3 and prior_count < 3:
            return 1
    return 0


# -------------------------------------------------------------------------
# Main Encoding Function
# -------------------------------------------------------------------------

def encode_community_cards(original_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts structural board texture features from raw card strings.
    Expects columns: cards_flop, cards_turn, cards_river
    Returns the original dataframe with new feature columns appended.
    """
    df = original_df.copy()

    # Parse all card strings once
    flop_cards   = df['cards_flop'].apply(parse_cards)
    turn_cards   = df['cards_turn'].apply(lambda x: parse_cards(x))
    river_cards  = df['cards_river'].apply(lambda x: parse_cards(x))

    # Combined board states
    flop_turn        = flop_cards + turn_cards          # flop + turn card
    flop_turn_river  = flop_turn + river_cards          # full board

    # ------------------------------------------------------------------
    # Flush features
    # ------------------------------------------------------------------
    df['flop_flush_possible']   = flop_cards.apply(lambda c: flush_possible(c, threshold=2))
    df['turn_flush_possible']   = flop_turn.apply(lambda c: flush_possible(c, threshold=3))
    df['river_flush_possible']  = flop_turn_river.apply(lambda c: flush_possible(c, threshold=3))
    df['flop_flush_draw']       = flop_cards.apply(flush_draw)

    df['dominant_suit_count_flop']   = flop_cards.apply(dominant_suit_count)
    df['dominant_suit_count_turn']   = flop_turn.apply(dominant_suit_count)
    df['dominant_suit_count_river']  = flop_turn_river.apply(dominant_suit_count)

    # ------------------------------------------------------------------
    # Pair / trips features
    # ------------------------------------------------------------------
    df['flop_paired']   = flop_cards.apply(board_paired)
    df['turn_paired']   = flop_turn.apply(board_paired)
    df['river_paired']  = flop_turn_river.apply(board_paired)
    df['board_trips']   = flop_turn_river.apply(board_trips)

    # ------------------------------------------------------------------
    # Connectedness / straight features
    # ------------------------------------------------------------------
    df['flop_connectedness']        = flop_cards.apply(connectedness)
    df['straight_possible_flop']    = flop_cards.apply(straight_possible)
    df['straight_possible_turn']    = flop_turn.apply(straight_possible)
    df['straight_possible_river']   = flop_turn_river.apply(straight_possible)

    # ------------------------------------------------------------------
    # Broadway count
    # ------------------------------------------------------------------
    df['broadway_count_flop']   = flop_cards.apply(broadway_count)
    df['broadway_count_turn']   = flop_turn.apply(broadway_count)
    df['broadway_count_river']  = flop_turn_river.apply(broadway_count)

    # ------------------------------------------------------------------
    # River card specific features
    # ------------------------------------------------------------------
    df['river_card_rank']           = river_cards.apply(lambda c: c[0][0] if c else 0)
    df['river_is_broadway']         = river_cards.apply(lambda c: int(c[0][0] in BROADWAY_RANKS) if c else 0)
    df['river_completes_flush']     = df.apply(
        lambda row: river_completes_flush(parse_cards(row['cards_flop']), parse_cards(row['cards_river'])[0]),
        axis=1
    )
    df['river_completes_straight']  = df.apply(
        lambda row: river_completes_straight(
            parse_cards(row['cards_flop']) + parse_cards(row['cards_turn']),
            parse_cards(row['cards_river'])[0]
        ),
        axis=1
    )

    new_column_count = len(df.columns) - len(original_df.columns)
    
    print(f"Appending {new_column_count} new Community Card Enconding features.")
    return df


# -------------------------------------------------------------------------
# Quick sanity check
# -------------------------------------------------------------------------
if __name__ == "__main__":

    test_cases = [
        # (flop,    turn, river, description)
        ("Jd7sKc", "3s", "9s",  "Flush draw on flop, flush completes on river"),
        ("AcAhAs", "Ad", "Kh",  "Quad aces on board"),
        ("7s8s9s", "Ts", "Js",  "Straight flush board"),
        ("2c5hKd", "Qh", "3s",  "Rainbow disconnected board"),
        ("JdQdKd", "Ad", "Td",  "Royal flush on board"),
    ]

    rows = [{"cards_flop": f, "cards_turn": t, "cards_river": r} for f, t, r, _ in test_cases]
    descriptions = [d for _, _, _, d in test_cases]

    df_test = pd.DataFrame(rows)
    df_encoded = encode_community_cards(df_test)

    cols_to_show = [
        "flop_flush_possible", "river_flush_possible",
        "flop_paired", "river_paired", "board_trips",
        "flop_connectedness", "straight_possible_river",
        "broadway_count_river", "river_card_rank",
        "river_completes_flush", "river_completes_straight"
    ]

    df_encoded.insert(0, "description", descriptions)
    print(df_encoded[["description"] + cols_to_show].to_string(index=False))