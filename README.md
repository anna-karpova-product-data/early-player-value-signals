# Early player value signals

**Product question:** what can a game team learn from the first minutes of a player's first session about later return and a first purchase? This synthetic research prototype evaluates two distinct scores at minute 5 and minute 10, then uses them to form segments for experimental hypotheses. A risk score is not an estimate of treatment response or proof of business impact.

## Landmark and outcome definitions

- Time zero is the first game launch; a player is eligible at minute 5 or 10 only if their first session is still active at that minute. The first-session duration is observed retrospectively **only to determine eligibility**, never used as a model feature.
- At each landmark, only synthetic action count and tutorial status for that moment are used. The synthetic snapshots are generated separately; they are not a replay of coherent timestamped events. The D0 first session is not itself counted as a return.
- **Churn:** no return session in D1–D7 UTC calendar days, relative to the first-launch date. **First payer:** at least one first real-money payment in D1–D7. The simulation assumes no D0 payments. Real scoring must exclude players who already paid before scoring from the first-purchase risk set, correctly handle D0 payments after scoring, refunds and currency.
- In this fictional dataset all D1–D7 labels are mature. For real snapshots, set an as-of cutoff and exclude players whose D7 outcome window is incomplete; do not label unknown outcomes as non-return or non-payment.
- A single row per player ensures player-disjoint partitions. Signup days 0–59 train, 60–89 validate, 90–119 test. A separate logistic model is fit for each target and landmark, with scaling fit on training only; validation selects regularization by average precision.

## Illustrative results

Seed 31; 12,000 synthetic players. Of all players, **59.7%** reach minute 5 and **36.2%** reach minute 10. Their D1–D7 return rates are 51.8% and 54.6%, respectively. These are descriptive, selected populations: the difference does not mean that keeping a player until minute 10 causes return. Players who leave before a landmark are not scored there.

| Test population | Future outcome | Prevalence / constant baseline AP | Model AP | Precision among top 20% |
|---|---|---:|---:|---:|
| Reached minute 5 | Churn | 47.3% | 0.549 | 58.3% |
| Reached minute 5 | First payer | 6.2% | 0.091 | 9.5% |
| Reached minute 10 | Churn | 45.9% | 0.544 | 58.1% |
| Reached minute 10 | First payer | 6.8% | 0.111 | 13.0% |

The cohorts are different, so comparing the two model rows does not isolate the benefit of five more minutes of data. A common-cohort comparison can answer a narrower question, but still excludes everyone who left before minute 10. Scores are evaluated on the later test period, not used for model selection.

For the five-minute first-payer model, the test bootstrap 95% interval is **0.068–0.129** for average precision and **6.7%–12.9%** for precision at 20% capacity. These 500 player-resampling intervals condition on the fitted model and observed test cohort; they do not capture retraining, tuning, or real-world uncertainty. Average precision and precision@K are prevalence-sensitive. Calibration bins, ROC-AUC, Brier score, sample sizes, intervals and the full curve are in [results/metrics.json](results/metrics.json). Small bins are unstable.

## Prioritization matrix

The report crosses churn and payment scores at thresholds equal to their respective training-set medians. Each test cell shows size and observed outcomes for descriptive quality checks. Scores and thresholds are computed without test labels. Cells are **hypothesis segments**, not uplift estimates: a person with high predicted churn and payment probability is not necessarily persuadable, and the simulated targets are correlated through generated engagement. Never withhold appropriate player experience solely on predicted spend.

## Product experiment

Randomize eligible players to a specific early onboarding change versus the current experience. Specify the eligibility landmark, randomization unit, primary return metric, sample size and analysis window in advance; monitor early exits, match completion, player experience and payment behavior as guardrails. Include all randomized players in the primary intention-to-treat analysis. Use a separate experiment or randomized treatment data to estimate uplift; neither prediction alone demonstrates incremental retention or revenue.

## Reproduce

Python 3.11+:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python evaluate.py --seed 31 --players 12000 --output results/metrics.json
python -m unittest discover -s tests -v
```

Data is generated locally and uses no player or company data. Dependencies are pinned; results can vary slightly by platform. Six tests cover landmark boundaries, eligibility, top-K, reproducible intervals, duplicate players and unknown labels. CI configuration is included. This is a research demonstration, not an operational scoring service: real use needs timestamped events, late-arrival handling, label maturity, privacy review, drift and calibration monitoring, fairness checks and external validation.

## Inspiration and related cases

The early-experience motivation comes from [Adam Carpenter's discussion of the first ten minutes](https://medium.com/googleplaydev/why-the-first-ten-minutes-is-crucial-if-you-want-to-keep-players-coming-back-to-your-mobile-game-4a89031b6308); it does not provide the payment model implemented here. Payment prediction is a separate synthetic extension. See also [Predicting your game's monetization future](https://medium.com/googleplaydev/predicting-your-games-monetization-future-ce176169b056). The related [D7 churn case](https://github.com/anna-karpova-product-data/player-churn-prediction) has a different scoring time and target window; [early skill prediction](https://github.com/anna-karpova-product-data/early-player-skill-prediction) addresses a different outcome.
