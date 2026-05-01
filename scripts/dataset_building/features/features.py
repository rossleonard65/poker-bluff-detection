import pandas as pd
import numpy as np
import re
import json

from board_card_features import encode_community_cards


INPUT_FILE = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_labelled.parquet"
OUTPUT_FILE = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_labelled_features.parquet"
FEATURE_LIST_LOCATION = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\full_feature_list.json"

# ---------------------------
# Load parquet file
# ---------------------------
original_df = pd.read_parquet(INPUT_FILE)

df = original_df.copy()

# ---------------------------
# Filter out rows without a bet_type
# ---------------------------
df = df[df['bet_type'].notnull()]


# ---------------------------
# Pot size features
# ---------------------------
df['pot_flop_bb'] = df['pot_at_flop'] / df['stakes']
df['pot_turn_bb'] = df['pot_at_turn'] / df['stakes']
df['pot_river_bb'] = df['pot_at_river'] / df['stakes']
df['pot_showdown_bb'] = df['pot_at_showdown'] / df['stakes']


# ---------------------------
# Stack features
# ---------------------------
df['hero_starting_stack_bb'] = df['hero_starting_stack'] / df['stakes']
df['villain_starting_stack_bb'] = df['villain_starting_stack'] / df['stakes']


# -------------------------------
# Player stacks at each street
# -------------------------------
def parse_player_contributions(action_arr):
    """
    Given a numpy array (or list/string) of actions for a single player on one street,
    e.g. ['call 0.25', 'raise 1.25'], return the total amount that player contributed.

    Raise/bet amounts are ABSOLUTE (total in for the street, not on top),
    so we track running commitment and only subtract the delta each time.

    Actions handled: bet, raise, call, check, fold (anything else = 0).
    """
    if action_arr is None:
        return 0.0

    # Normalise to a list of action strings
    if isinstance(action_arr, str):
        tokens = [action_arr.strip()]
    elif hasattr(action_arr, '__iter__'):
        tokens = [str(t).strip() for t in action_arr]
    else:
        return 0.0

    total = 0.0

    for token in tokens:
        token = token.strip("'\" ")
        if not token:
            continue

        parts = token.split()
        amount = float(parts[-1]) if len(parts) > 1 else 0.0

        total += amount

    return total

def add_stack_columns(df):
    """
    Adds stack columns for hero and villain at the start of each street.

    New columns:
        hero_flop_stack    villain_flop_stack    — after preflop action
        hero_turn_stack    villain_turn_stack    — after flop action
        hero_river_stack   villain_river_stack   — after turn action
        hero_eot_stack     villain_eot_stack     — after river action

    Required input columns:
        hero_starting_stack, villain_starting_stack
        hero_blinds_or_straddles, hero_ante
        villain_blinds_or_straddles, villain_ante
        hero_action_preflop, hero_action_flop, hero_action_turn, hero_action_river
        villain_action_preflop, villain_action_flop, villain_action_turn, villain_action_river
    """

    streets = ["preflop", "flop", "turn"]
    output_labels = ["flop", "turn", "river"]

    def safe_float(val):
        try:
            return float(val) if val is not None and val == val else 0.0
        except (TypeError, ValueError):
            return 0.0

    def compute_row(row):
        results = {}

        for role in ("hero", "villain"):
            stack = safe_float(row.get(f"{role}_starting_stack"))

            # Subtract pre-deal costs
            stack -= safe_float(row.get(f"{role}_blinds_or_straddles"))
            stack -= safe_float(row.get(f"{role}_ante"))

            for street, out_label in zip(streets, output_labels):
                action_arr = row.get(f"{role}_action_{street}")
                contributed = parse_player_contributions(action_arr)
                stack -= contributed
                results[f"{role}_{out_label}_stack"] = round(stack, 2)

        return pd.Series(results)

    new_cols = df.apply(compute_row, axis=1)
    df[new_cols.columns] = new_cols

    return df


df = add_stack_columns(df)

# Divide stacks by stakes to get them in Big Blinds
streets = ["flop", "turn", "river"]
for role in ["hero", "villain"]:
    for street in streets:
        street_stack = f"{role}_{street}_stack"
        
        df[f"{street_stack}_bb"] = (df[f"{street_stack}"] / df["stakes"]).round(2)


# -------------------------------
# Stack to Pot ratios
# -------------------------------

df[f"villain_stack_pot_ratio_river"] = (df[f"villain_river_stack_bb"] / df[f"pot_river_bb"]).round(2)
df[f"hero_stack_pot_ratio_river"] = (df[f"hero_river_stack_bb"] / df[f"pot_river_bb"]).round(2)


# -------------------------------
# Effective Bet Size on River
# -------------------------------
def get_effective_bet_amount(hero_action, river_bet_amount):

    hero_str = str(hero_action)
    
    # Look for a numeric value after 'call' or 'all in'
    match = re.search(r"(?:call|all in)\s+([\d.]+)", hero_str, re.IGNORECASE)
    
    if match:
        hero_amount = float(match.group(1))
        return min(hero_amount, river_bet_amount)
    
    return river_bet_amount

df["river_effective_bet_amount"] = df.apply(
    lambda row: get_effective_bet_amount(row["hero_action_river"], row["river_bet_amount"]),
    axis=1
)

# Divide by stakes to get in Big Blinds
df["river_effective_bet_amount_bb"] = (df["river_effective_bet_amount"] / df["stakes"]).round(2)


# -------------------------------
# Bet to pot ratio
# -------------------------------

df["river_bet_pot_ratio"] = (df["river_effective_bet_amount_bb"] / df["pot_river_bb"]).round(2)

df['overbet_river'] = (df["river_bet_pot_ratio"] >= 1).astype(int)


# -------------------------------
# Hero-villain stack ratio
# -------------------------------
df['villain_hero_starting_stack_ratio'] = (df["villain_starting_stack_bb"] / df["hero_starting_stack_bb"].clip(lower=1)).round(2) 
df['villain_hero_river_stack_ratio'] = (df["villain_river_stack_bb"] / df["hero_river_stack_bb"].clip(lower=1)).round(2)


# -------------------------------
# Positional
# -------------------------------
df['hero_is_bb'] = (df["hero_position"] == 2).astype(int)
df['villain_is_bb'] = (df["villain_position"] == 2).astype(int)

df['hero_is_dealer'] = (df["hero_position"] == df["player_count"]).astype(int)
df['villain_is_dealer'] = (df["villain_position"] == df["player_count"]).astype(int)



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
df = encode_community_cards(df)

# ---------------------------
# Positional features
# ---------------------------
df['villain_IP'] = (df['villain_position'] > df['hero_position']).astype(int)
df['relative_position'] = df['villain_position'] - df['hero_position']


# ---------------------------
# Stake features
# ---------------------------
df['stake_log'] = np.log(df['stakes'])

# ---------------------------
# River bet features
# ---------------------------
def extract_last_bet(s):
    matches = re.findall(r"(?:bet|raise|all in)\s+([\d\.]+)", str(s))
    return float(matches[-1]) if matches else None

def is_villain_all_in(s):
    return int(bool(re.search(r"all in", str(s))))

df['river_bet_amount'] = df['villain_action_river'].apply(extract_last_bet)
df['river_all_in'] = df['villain_action_river'].apply(is_villain_all_in)
df['river_bet_bb'] = df['river_bet_amount'] / df['stakes']

# Use pre-computed running-pot % directly (more accurate than recomputing from street-opening pot)
def extract_last_bet_pct(s):
    matches = re.findall(r"(?:bet|raise|all in)\s+([\d\.]+)", str(s))
    return float(matches[-1]) if matches else None

df['villain_river_bet_%pot'] = df['villain_action_river_%pot'].apply(extract_last_bet_pct)

# ---------------------------
# Label
# ---------------------------
df['old_is_bluff'] = (df['bet_type'] == 'bluff').astype(int)

# ---------------------------
# River bet bucket
# ---------------------------
bins = [0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 10.0]
labels = ['0-25%', '25-50%', '50-75%', '75-100%', '100-150%', '150-200%', '200%+']

df['bet_bucket'] = pd.cut(df['villain_river_bet_%pot'], bins=bins, labels=labels)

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
    elif 'raise' in action:
        return 'raise'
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

# Map actions to numeric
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
    """
    A check-raise requires the player to have checked and then subsequently
    raised (not bet — a raise means someone else bet first, then this player raised).
    """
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
        elif checked and 'raise' in action_lower:
            return 1

    return 0


df["check_raise_flop"] = df['villain_action_flop'].apply(is_check_raise)
df["check_raise_turn"] = df['villain_action_turn'].apply(is_check_raise)


# ---------------------------
# Aggressor features
# ---------------------------
STREETS_NO_SHOWDOWN = ['preflop', 'flop', 'turn', 'river']

# Binary flags: was villain/hero the aggressor on each street?
for street in STREETS_NO_SHOWDOWN:
    df[f'villain_is_{street}_aggressor'] = (df[f'aggressor_{street}'] == df['villain_id']).astype(int)
    df[f'hero_is_{street}_aggressor'] = (df[f'aggressor_{street}'] == df['hero_id']).astype(int)

# Villain aggression streak leading into the river:
# count of consecutive streets (preflop → flop → turn → river) where villain was aggressor
def aggression_streak(row):
    streak = 0
    for street in reversed(['preflop', 'flop', 'turn', 'river']):
        if row[f'villain_is_{street}_aggressor']:
            streak += 1
        else:
            break
    return streak

df['villain_aggression_streak'] = df.apply(aggression_streak, axis=1)

# Total streets where villain was aggressor (not necessarily consecutive)
df['villain_total_streets_as_aggressor'] = sum(
    df[f'villain_is_{street}_aggressor'] for street in STREETS_NO_SHOWDOWN
)


# ---------------------------
# Bet sizing features from %pot columns
# ---------------------------
def extract_bet_pct(actions):
    """Extract the last bet/raise/all-in amount from a %pot action list."""
    try:
        actions = list(actions)
    except TypeError:
        return np.nan
    for action in reversed(actions):
        action_str = str(action).lower()
        m = re.search(r"(?:bet|raise|all in)\s+([\d\.]+)", action_str)
        if m:
            return float(m.group(1))
    return np.nan

for street in ['flop', 'turn']:
    df[f'villain_{street}_bet_%pot'] = df[f'villain_action_{street}_%pot'].apply(extract_bet_pct)
    df[f'hero_{street}_bet_%pot'] = df[f'hero_action_{street}_%pot'].apply(extract_bet_pct)


# Bet size consistency: std deviation of villain's bet sizes across flop/turn/river (in %pot)
# A bluffer who suddenly overbet-shoves after small bets is a meaningful pattern
# Note - only using the LAST BET by a player on each street - other bets not included
df['villain_bet_size_consistency'] = df[[
    'villain_flop_bet_%pot',
    'villain_turn_bet_%pot',
    'villain_river_bet_%pot'
]].std(axis=1)

# Mean bet size across streets for villain and hero
df['villain_avg_bet_%pot'] = df[[
    'villain_flop_bet_%pot',
    'villain_turn_bet_%pot',
    'villain_river_bet_%pot'
]].mean(axis=1)

df['hero_avg_bet_%pot'] = df[[
    'hero_flop_bet_%pot',
    'hero_turn_bet_%pot',
]].mean(axis=1)


# ---------------------------
# Active player count features
# ---------------------------

# Field narrowing rate: how quickly did the field thin out?
# Negative = field narrowed faster; computed as change from preflop to river
df['field_narrowing_rate'] = df['active_player_count_river'] - df['active_player_count_preflop']


# ---------------------------
# Targeted null imputation
# ---------------------------

# Zero-fill: NaN means the action/event did not occur
ZERO_FILL_COLS = [
    # Bet percentage features — NaN means no bet occurred
    'villain_flop_bet_%pot', 'hero_flop_bet_%pot',
    'villain_turn_bet_%pot', 'hero_turn_bet_%pot',
    'villain_river_bet_%pot',
    'villain_avg_bet_%pot', 'hero_avg_bet_%pot',
    'villain_bet_size_consistency',

    # First action features — NaN means no action recorded
    'first_action_preflop_numeric',
    'first_action_flop_numeric',
    'first_action_turn_numeric',

    # Aggressor features — NaN means no aggression occurred
    'villain_aggression_streak',
    'villain_total_streets_as_aggressor',
    'villain_is_preflop_aggressor', 'hero_is_preflop_aggressor',
    'villain_is_flop_aggressor',    'hero_is_flop_aggressor',
    'villain_is_turn_aggressor',    'hero_is_turn_aggressor',
    'villain_is_river_aggressor',   'hero_is_river_aggressor',
    'check_raise_flop', 'check_raise_turn',
    'river_all_in',

    # Player stat features — NaN means insufficient sample opportunities
    'hero_AF', 'villain_AF',
    'hero_3bet_pct', 'villain_3bet_pct',
    'hero_4bet_pct', 'villain_4bet_pct',
    'hero_bb_defend_pct', 'villain_bb_defend_pct',
    'hero_steal_pct', 'villain_steal_pct',
    'hero_fold_to_steal', 'villain_fold_to_steal',
    'hero_cbet_flop_pct', 'villain_cbet_flop_pct',
    'hero_donk_bet_flop_pct', 'villain_donk_bet_flop_pct',
    'hero_cbet_turn_pct', 'villain_cbet_turn_pct',
    'hero_cbet_river_pct', 'villain_cbet_river_pct',
    'hero_fold_to_cbet_flop_pct', 'villain_fold_to_cbet_flop_pct',
    'hero_fold_to_cbet_turn_pct', 'villain_fold_to_cbet_turn_pct',
    'hero_check_raise_flop_pct', 'villain_check_raise_flop_pct',
]

# Only fill columns that actually exist in the dataframe
zero_fill_present = [c for c in ZERO_FILL_COLS if c in df.columns]
df[zero_fill_present] = df[zero_fill_present].fillna(0)

print(f"Zero-filled {len(zero_fill_present)} columns where NaN means no action occurred.")


# ---------------------------
# Save engineered features to parquet
# ---------------------------

new_column_count = len(df.columns) - len(original_df.columns)
print(f"Total feature columns added to data: {new_column_count}")

with open(FEATURE_LIST_LOCATION, "w") as f:
    json.dump(df.columns.tolist(), f, indent=4)

df.to_parquet(OUTPUT_FILE, index=False)
print(f"Feature-engineered parquet saved to: {OUTPUT_FILE}")