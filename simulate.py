"""Synthetic onboarding and first real PvP match, all on registration day D0."""
from __future__ import annotations
import numpy as np
import pandas as pd

def simulate(n: int = 12000, seed: int = 31) -> pd.DataFrame:
    if n < 1000: raise ValueError('At least 1,000 players are required')
    rng=np.random.default_rng(seed); player=np.arange(n); join_day=player*120//n
    engagement=rng.normal(size=n); ability=rng.normal(size=n)
    sigmoid=lambda x:1/(1+np.exp(-x))
    onboarding=rng.binomial(1,sigmoid(1.2+.55*engagement))
    pvp=rng.binomial(1,sigmoid(.7+.55*engagement))*onboarding
    data={'player_id':player,'join_day':join_day,'reached_onboarding':onboarding,'reached_pvp':pvp,
          'actions_onboarding':rng.poisson(np.exp(1.4+.35*engagement)),
          'tutorial_success_onboarding':rng.binomial(1,sigmoid(-.2+.5*ability)),
          'actions_pvp':rng.poisson(np.exp(1.9+.3*engagement+.25*ability)),
          'win_pvp':rng.binomial(1,sigmoid(.4+.8*ability)),
          'returned_d1_d7':rng.binomial(1,sigmoid(-.05+.8*engagement)),
          'first_purchase_d1_d7':rng.binomial(1,sigmoid(-3.2+.75*engagement+.15*(join_day>=90)))}
    return pd.DataFrame(data)
