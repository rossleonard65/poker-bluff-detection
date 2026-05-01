"""
Monte Carlo River Bet Labeller — Parallelised
==============================================
Identical logic to monte_carlo_labeller.py but uses joblib to distribute
work across CPU cores. Designed for Windows (spawn-safe).

Key design decisions for Windows parallelism:
  - All logic lives in module-level functions (picklable by spawn workers)
  - _ALL_COMBOS_RANKED is built at import time so each worker has it ready
    without recomputing — spawn copies the parent's memory after import
  - Evaluator() is instantiated inside each worker function, not at module
    level, avoiding shared-state issues across processes
  - Work is chunked (CHUNK_SIZE rows per job) to keep inter-process
    communication overhead low relative to compute time
  - tqdm wraps the joblib iterator for a live progress bar

Usage:
  Update INPUT_PATH, OUTPUT_PATH and N_JOBS in CONFIG, then run:
    python monte_carlo_labeller_parallel.py
"""

import pandas as pd
import numpy as np
from treys import Card, Evaluator
from itertools import combinations
from collections import Counter
from joblib import Parallel, delayed
from tqdm import tqdm
from datetime import datetime

# =============================================================================
# CONFIG
# =============================================================================
N_SAMPLES   = 1500    # Monte Carlo samples per row
N_JOBS      = 7      # Workers — leave 1 core free for OS on 8-core machine
CHUNK_SIZE  = 1000   # Rows per job — sweet spot for overhead vs granularity

INPUT_PATH  = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\tabular\hv_labelled_features.parquet"
OUTPUT_PATH = r"C:\Users\rossl\Local Documents\College\Year 4\Final Year Project\2026-csc1108-bluff-detection\data\modelling\dynamic_labelled_data_MC1500.parquet"

# =============================================================================
# PREFLOP COMBO RANKING  (built once at import, shared across workers via spawn)
# =============================================================================
RANKS    = '23456789TJQKA'
SUITS    = 'shdc'
_ALL_DECK = [r + s for r in RANKS for s in SUITS]


def _chen_score(r1: str, r2: str, suited: bool) -> float:
    rank_val = {'2': 2, '3': 2.5, '4': 3, '5': 3.5, '6': 4, '7': 4.5,
                '8': 5, '9': 6, 'T': 7, 'J': 8, 'Q': 9, 'K': 10, 'A': 11}
    v1, v2 = rank_val[r1], rank_val[r2]
    if v1 < v2:
        v1, v2 = v2, v1
    if r1 == r2:
        return max(v1 * 2, 5)
    score = v1
    gap = abs(RANKS.index(r1) - RANKS.index(r2)) - 1
    score += {0: 1, 1: -1, 2: -2, 3: -4}.get(gap, -5)
    if suited:
        score += 2
    if max(RANKS.index(r1), RANKS.index(r2)) < 5:
        score += 1
    return score


_ALL_COMBOS_RANKED = sorted(
    [(c1, c2, _chen_score(c1[0], c2[0], c1[1] == c2[1]))
     for c1, c2 in combinations(_ALL_DECK, 2)],
    key=lambda x: -x[2]
)
_TOTAL_COMBOS = len(_ALL_COMBOS_RANKED)


# =============================================================================
# RANGE CONSTRUCTION
# =============================================================================

def get_preflop_range(vpip: float, pfr: float) -> list:
    
    if vpip <= 0:
        pct = 0.25
    else:
        gap = vpip - pfr  # absolute gap, always >= 0

        # Base range width from VPIP — continuous, capped at 60%
        base_pct = min(vpip / 100, 0.60)

        # Gap-based adjustment — grounded in poker literature
        # Small gap (0-5)  → TAG/Regular/LAG → no meaningful adjustment
        # Large gap (10+)  → Fish/Calling Station → significantly wider range
        # The source defines 10+ as a "significant weakness" / passive player
        # Cap expansion at gap=50 (extreme calling station) to avoid runaway ranges
        MAX_GAP      = 50.0
        MAX_EXPAND   = 0.06   # max expansion at extreme gap
        
        # Linear scaling from 0 adjustment at gap=5 to MAX_EXPAND at gap=MAX_GAP
        # Below gap of 5 — within normal TAG range, no adjustment needed
        effective_gap = max(gap - 5.0, 0.0)
        adjustment    = (effective_gap / (MAX_GAP - 5.0)) * MAX_EXPAND

        pct = float(np.clip(base_pct + adjustment, 0.10, 0.65))

    cutoff = int(_TOTAL_COMBOS * pct)
    return [(c1, c2) for c1, c2, _ in _ALL_COMBOS_RANKED[:cutoff]]



def remove_blocked(combos: list, blocked_cards: list) -> list:
    blocked = set(b.strip() for b in blocked_cards if b)
    return [(c1, c2) for c1, c2 in combos
            if c1 not in blocked and c2 not in blocked]


# =============================================================================
# STREET PARTICIPATION FILTER
# =============================================================================

def count_called_streets(row) -> int:
    hero_tag = f'p{int(row["hero_position"])} '
    calls = 0
    for street in ['full_action_flop', 'full_action_turn']:
        actions = row[street]
        if actions is None:
            continue
        for action in actions:
            if isinstance(action, str) and action.startswith(hero_tag):
                if 'call' in action or 'calls' in action:
                    calls += 1
                    break
    return calls


def apply_street_filter(combos: list, board: list,
                         n_streets: int, evaluator: Evaluator) -> list:
    """
    Evaluator is passed in explicitly so this function is safe to call
    from worker processes that each have their own Evaluator instance.
    """
    if n_streets == 0:
        return combos

    if n_streets >= 2:
        out = []
        for c1, c2 in combos:
            try:
                rc = evaluator.get_rank_class(
                    evaluator.evaluate(board, [Card.new(c1), Card.new(c2)]))
                if rc < 9:
                    out.append((c1, c2))
            except Exception:
                pass
        return out

    partial = board[:4]
    out = []
    for c1, c2 in combos:
        try:
            h = [Card.new(c1), Card.new(c2)]
            rc = evaluator.get_rank_class(evaluator.evaluate(partial, h))
            if rc < 9:
                out.append((c1, c2))
                continue
            all_cards = h + partial
            suits = [Card.get_suit_int(c) for c in all_cards]
            if max(Counter(suits).values()) >= 4:
                out.append((c1, c2))
                continue
            ranks = sorted(set(Card.get_rank_int(c) for c in all_cards))
            for low in range(9):
                if sum(1 for r in ranks if low <= r <= low + 4) >= 4:
                    out.append((c1, c2))
                    break
        except Exception:
            pass
    return out


# =============================================================================
# BOARD PARSING
# =============================================================================

def parse_board(row) -> list:
    f = row['cards_flop']
    return [
        Card.new(f[0:2]), Card.new(f[2:4]), Card.new(f[4:6]),
        Card.new(row['cards_turn']),
        Card.new(row['cards_river']),
    ]


def get_blocked_cards(row, c1: str, c2: str) -> list:
    f = row['cards_flop']
    return [f[0:2], f[2:4], f[4:6],
            row['cards_turn'], row['cards_river'], c1, c2]


# =============================================================================
# MONTE CARLO EQUITY
# =============================================================================

def compute_hs(villain_hole, board, hero_range, evaluator, n_samples=N_SAMPLES):
    if not hero_range:
        return None
    
    if len(hero_range) <= n_samples:
        sampled = hero_range  # full enumeration
    else:
        idxs = np.random.choice(len(hero_range), size=n_samples, replace=False)
        sampled = [hero_range[i] for i in idxs]
    
    v_rank = evaluator.evaluate(board, villain_hole)
    wins = ties = 0
    for c1, c2 in sampled:
        try:
            h_rank = evaluator.evaluate(board, [Card.new(c1), Card.new(c2)])
            if v_rank < h_rank:
                wins += 1
            elif v_rank == h_rank:
                ties += 1
        except Exception:
            pass
    return (wins + 0.5 * ties) / len(sampled)


def pot_odds_threshold(bet: float, pot: float) -> float:
    total = pot + bet
    return bet / total if total > 0 else 0.5


# =============================================================================
# ROW PROCESSOR
# =============================================================================

def process_row(row, evaluator: Evaluator, n_samples: int = N_SAMPLES) -> dict:
    """
    Process a single row. Evaluator is passed in from the chunk worker
    so it is not shared across processes.
    Returns a dict (faster than pd.Series for bulk collection).
    """
    empty = {'hs': None, 'threshold': None, 'new_is_bluff': None,
             'n_streets': None, 'range_size': None}
    try:
        vsd   = row['villain_action_showdown']
        vstr  = vsd[0] if hasattr(vsd, '__len__') else str(vsd)
        vcards = vstr.split()[-1]
        if '?' in vcards:
            return empty

        c1, c2       = vcards[:2], vcards[2:]
        villain_hole = [Card.new(c1), Card.new(c2)]
        board        = parse_board(row)
        blocked      = get_blocked_cards(row, c1, c2)

        vpip = float(row['hero_VPIP']) if pd.notna(row.get('hero_VPIP')) else 30.0
        pfr  = float(row['hero_PFR'])  if pd.notna(row.get('hero_PFR'))  else 10.0

        hero_range = get_preflop_range(vpip, pfr)
        hero_range = remove_blocked(hero_range, blocked)
        n_streets  = count_called_streets(row)
        hero_range = apply_street_filter(hero_range, board, n_streets, evaluator)

        hs = compute_hs(villain_hole, board, hero_range, evaluator, n_samples)
        if hs is None:
            return {**empty, 'n_streets': n_streets, 'range_size': 0}

        bet       = float(row['river_bet_amount'])
        pot       = float(row['pot_at_river'])
        threshold = pot_odds_threshold(bet, pot)
        
        if hs <= 0.3:
            label = 1
        
        elif hs >= 0.60:
            label = 0
            
        elif hs > threshold:
            label = 0
        
        else:
            label = 1

        return {
            'hs':           round(hs, 4),
            'threshold':    round(threshold, 4),
            'new_is_bluff': label,
            'n_streets':    n_streets,
            'range_size':   len(hero_range),
        }
    except Exception:
        return empty


# =============================================================================
# CHUNK WORKER  (one Evaluator per worker process)
# =============================================================================

def process_chunk(chunk_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """
    Processes a chunk of rows sequentially within a single worker process.
    Each worker creates its own Evaluator — no cross-process sharing.
    Returns a DataFrame of result columns with the original index preserved.
    """
    local_evaluator = Evaluator()
    results = [
        process_row(row, local_evaluator, n_samples)
        for _, row in chunk_df.iterrows()
    ]
    return pd.DataFrame(results, index=chunk_df.index)


# =============================================================================
# PARALLEL PIPELINE
# =============================================================================

def run_pipeline(input_path: str, output_path: str,
                 n_jobs: int = N_JOBS,
                 chunk_size: int = CHUNK_SIZE,
                 n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """
    Load parquet → label in parallel → save CSV.

    Parameters
    ----------
    input_path  : path to input .parquet
    output_path : path for output .parquet
    n_jobs      : number of parallel workers (default 7 for 8-core Windows)
    chunk_size  : rows per job (default 1000)
    n_samples   : Monte Carlo samples per row (default 300)
    """
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df):,} rows")
    print(f"Workers: {n_jobs}  |  Chunk size: {chunk_size}  |  "
          f"MC samples: {n_samples}\n")

    # Split into chunks
    chunks = [df.iloc[i: i + chunk_size]
              for i in range(0, len(df), chunk_size)]
    n_chunks = len(chunks)
    print(f"Processing {n_chunks} chunks across {n_jobs} workers...\n")

    # Parallel execution with tqdm progress bar over chunks
    results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(process_chunk)(chunk, n_samples)
        for chunk in tqdm(chunks, total=n_chunks,
                          desc="Chunks", unit="chunk")
    )

    # Reassemble — index is preserved so concat aligns correctly
    results_df = pd.concat(results).sort_index()
    df_out     = pd.concat([df, results_df], axis=1)

    df_out.to_parquet(output_path, index=False)
    print(f"\nSaved → {output_path}")

    valid = df_out[df_out['new_is_bluff'].notna()]
    print(f"\nLabelled:   {len(valid):,} / {len(df):,} rows")
    print(f"Value bets: {(valid['new_is_bluff']==0).sum():,}")
    print(f"Bluffs:     {(valid['new_is_bluff']==1).sum():,}")
    print(f"Bluff rate: {(valid['new_is_bluff']==1).mean():.1%}")

    return df_out


# =============================================================================
# ENTRY POINT  — required guard for Windows multiprocessing (spawn)
# =============================================================================

if __name__ == "__main__":
    start = datetime.now()

    run_pipeline(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        n_jobs=N_JOBS,
        chunk_size=CHUNK_SIZE,
        n_samples=N_SAMPLES,
    )

    print(f"\nTotal runtime: {datetime.now() - start}")