import pandas as pd
import numpy as np
import re

from board_card_features import encode_community_cards


INPUT_FILE = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_labelled.parquet"
OUTPUT_FILE = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_features.parquet"

# ---------------------------
# Load parquet file
# ---------------------------
df = pd.read_parquet(INPUT_FILE)

# ---------------------------
# Filter out rows without a bet_type
# ---------------------------
df = df[df['bet_type'].notnull()]

# ---------------------------
# Board strength features
# ---------------------------
df['river_board_strength'] = df['emhs_rule_id']
df['turn_board_strength'] = df['turn_emhs_rule_id']
df['flop_board_strength'] = df['flop_emhs_rule_id']

df['flop_to_turn_change'] = df['turn_board_strength'] - df['flop_board_strength']
df['turn_to_river_change'] = df['river_board_strength'] - df['turn_board_strength']

# ---------------------------
# More Board Features
# ---------------------------
# df = encode_community_cards(df)

# ---------------------------
# Positional features
# ---------------------------
df['villain_IP'] = (df['villain_position'] > df['hero_position']).astype(int)
df['relative_position'] = df['villain_position'] - df['hero_position']

# ---------------------------
# Stack features
# ---------------------------
df['hero_starting_stack_float'] = (
    df['hero_starting_stack'].astype(str).str.replace("'", "", regex=False).astype(float)
)
df['villain_starting_stack_float'] = (
    df['villain_starting_stack'].astype(str).str.replace("'", "", regex=False).astype(float)
)

df['hero_starting_stack_bb'] = df['hero_starting_stack_float'] / df['stakes']
df['villain_starting_stack_bb'] = df['villain_starting_stack_float'] / df['stakes']

# ---------------------------
# Pot size features
# ---------------------------
df['pot_flop_bb'] = df['pot_at_flop'] / df['stakes']
df['pot_turn_bb'] = df['pot_at_turn'] / df['stakes']
df['pot_river_bb'] = df['pot_at_river'] / df['stakes']
df['pot_showdown_bb'] = df['pot_at_showdown'] / df['stakes']

# ---------------------------
# Stake features
# ---------------------------
df['stake_log'] = np.log(df['stakes'])

stake_map = {0.25: 0, 0.5: 1, 1: 2, 2: 3, 4: 4, 6: 5, 10: 6}
df['stake_level'] = df['stakes'].map(stake_map)

# ---------------------------
# River bet features
# ---------------------------
def extract_last_bet(s):
    matches = re.findall(r"(?:bets?|all in)\s+([\d\.]+)", str(s))
    return float(matches[-1]) if matches else None

def is_villain_all_in(s):
    return int(bool(re.search(r"all in", str(s))))

df['river_bet_amount'] = df['villain_action_river'].apply(extract_last_bet)
df['river_all_in'] = df['villain_action_river'].apply(is_villain_all_in)
df['river_bet_bb'] = df['river_bet_amount'] / df['stakes']
df['river_bet_pot_percent'] = df['river_bet_bb'] / df['pot_river_bb']

# ---------------------------
# Label
# ---------------------------
df['is_bluff'] = (df['bet_type'] == 'bluff').astype(int)

# ---------------------------
# River bet bucket
# ---------------------------
bins = [0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 10.0]
labels = ['0-25%', '25-50%', '50-75%', '75-100%', '100-150%', '150-200%', '200%+']

df['bet_bucket'] = pd.cut(df['river_bet_pot_percent'], bins=bins, labels=labels)

# ---------------------------
# First-action features
# ---------------------------
def first_action(actions):
    try:
        actions = list(actions)
    except TypeError:
        return None

    if len(actions) == 0:
        return None

    action = str(actions[0]).lower()
    if 'check' in action:
        return 'check'
    elif 'bet' in action:
        return 'bet'
    elif 'call' in action:
        return 'call'
    elif 'fold' in action:
        return 'fold'
    else:
        return 'other'

df['first_action_preflop'] = df['villain_action_preflop'].apply(first_action)
df['first_action_flop'] = df['villain_action_flop'].apply(first_action)
df['first_action_turn'] = df['villain_action_turn'].apply(first_action)

# Map actions to numeric (aggressive=1, passive=0)
action_to_numeric = {
    'check': 0,
    'call': 1,
    'bet': 2,
    'raise': 3,
}

df['first_action_preflop_numeric'] = df['first_action_preflop'].map(action_to_numeric)
df['first_action_flop_numeric'] = df['first_action_flop'].map(action_to_numeric)
df['first_action_turn_numeric'] = df['first_action_turn'].map(action_to_numeric)

# ---------------------------
# Check Raises
# ---------------------------

def is_check_raise(actions) -> int:
    try:
        actions = list(actions)
    except TypeError:
        return 0

    if len(actions) < 2:
        return 0

    checked = False
    for action in actions:
        action_lower = str(action).lower()
        if 'check' in action_lower:
            checked = True
        elif checked and ('bet' in action_lower):
            return 1

    return 0


df["check_raise_flop"] = df['villain_action_flop'].apply(is_check_raise)
df["check_raise_turn"] = df['villain_action_turn'].apply(is_check_raise)


# ---------------------------
# Save engineered features to parquet
# ---------------------------
df.to_parquet(OUTPUT_FILE, index=False)
print(f"Feature-engineered parquet saved to: {OUTPUT_FILE}")