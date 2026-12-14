"""Generate synthetic first-session landmarks and future outcomes."""
from __future__ import annotations
import numpy as np
import pandas as pd

def simulate(n: int = 12000, seed: int = 31) -> pd.DataFrame:
    if n < 1000: raise ValueError('At least 1,000 players are required')
    rng = np.random.default_rng(seed)
    player = np.arange(n); join_day = player * 120 // n
    engagement = rng.normal(size=n)
    duration = np.clip(rng.exponential(np.exp(2.3 + .35*engagement)), .05, 60)
    # One row per player. Landmark features depend only on events up to that minute.
    data = {'player_id': player, 'join_day': join_day, 'first_session_minutes': duration}
    for minute in (5, 10):
        data[f'reached_{minute}'] = (duration >= minute).astype(int)
        # Same underlying engagement with independent, noisy event aggregates.
        data[f'actions_{minute}'] = rng.poisson(np.exp(1.2 + .35*engagement) * minute / 5)
        data[f'tutorial_{minute}'] = rng.binomial(1, 1/(1+np.exp(-(-.7 + .5*engagement + minute*.1))))
    # Define return and first purchase on D1–D7 inclusive; no D0 payments exist in this simulation.
    return_p = 1/(1+np.exp(-(-.05 + .8*engagement)))
    purchase_p = 1/(1+np.exp(-(-3.2 + .75*engagement + .15*(join_day>=90))))
    data['returned_d1_d7'] = rng.binomial(1, return_p)
    data['first_purchase_d1_d7'] = rng.binomial(1, purchase_p)
    return pd.DataFrame(data)
