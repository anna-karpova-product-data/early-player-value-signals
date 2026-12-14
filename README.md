# Early player signals: onboarding and first PvP match

**Product question:** what can a game team learn about a newcomer's future return and first purchase after onboarding and after their first completed match against a real player? This synthetic research prototype builds separate churn and first-purchase scores at each milestone. Scores support hypotheses for experiments; they do not estimate treatment effect.

## Milestones and population

1. **Onboarding completion:** score players who completed onboarding, using only onboarding actions and tutorial performance known at that point. Players who leave during onboarding are counted in the funnel but are not scored at this landmark.
2. **First real PvP match completion:** score players who completed onboarding and then finished one match against another human. Use onboarding signals, first PvP actions and its win/loss result. A bot match is not PvP and is not used as a substitute. Players who leave before completing the PvP match are excluded from this landmark, not silently assigned a zero score.

The fictional simulator assumes both milestones happen on registration day D0, and that no D0 payments occur. It creates milestone-level synthetic aggregates, not a replay of event logs or an implemented matchmaking queue. For actual telemetry, validate event timestamps, human opponent type, completed match and feature availability. For players whose match occurs after D0, define outcome windows relative to scoring time and exclude already observed outcomes; otherwise labels could precede scoring. Exclude prior payers from the first-purchase risk set, and handle purchases after scoring, incomplete windows, refunds and currencies explicitly.

**Outcomes:** churn means no return session in D1–D7 UTC calendar days after registration; first payer means a first real-money purchase in D1–D7. The initial D0 activity is not a return. Both targets are fully observed by construction; real data must enforce an as-of cutoff and exclude immature labels. One synthetic snapshot per player, with signup days 0–59 for training, 60–89 for validation, 90–119 for test. Logistic regression regularization is selected on validation average precision; test labels do not drive selection. Scalers are fitted on training only.

## Demonstration results

The example contains 12,000 synthetic players. **75.9%** complete onboarding, and **51.5%** complete a first real PvP match. Return rates within these selected groups are 51.8% and 54.9%; their difference is descriptive and cannot establish that playing PvP caused retention.

| Scoring milestone | Future outcome | Test prevalence / constant baseline AP | Model AP | Precision at 20% |
|---|---|---:|---:|---:|
| Onboarding | Churn | 47.4% | 0.563 | 58.1% |
| Onboarding | First payer | 6.3% | 0.101 | 10.3% |
| First PvP | Churn | 44.3% | 0.548 | 56.4% |
| First PvP | First payer | 6.3% | 0.104 | 11.2% |

The populations differ; comparing rows does not isolate the impact of extra PvP information. A comparison among those who reach PvP would answer a narrower question and still exclude early leavers. Average precision depends on prevalence. The [metrics report](results/metrics.json) includes ROC-AUC, Brier score, calibration bins, sample sizes and 95% player-bootstrap intervals for average precision and precision@20%. Intervals condition on the fitted model and test cohort; they exclude retraining and model selection uncertainty. Small bins are unstable.

## Prioritization and experimentation

The report crosses the two risk scores using training-set median thresholds. Test cell sizes and observed outcomes are descriptive checks, not estimates of uplift or willingness to pay. Use these segments to formulate hypotheses without assuming that high-risk players will respond to an intervention.

A suitable follow-up is to randomize eligible players to a specific onboarding or first-PvP experience against the current experience. Prespecify the randomization unit, eligibility, follow-up, sample size and primary return metric; monitor early exits, match completion, win-rate extremes and player experience. Analyze everyone randomized. Payment behavior can be a guardrail or a separately defined outcome. Establish incremental effects experimentally before adopting a policy.

## Reproduce

Python 3.11+:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python evaluate.py --seed 31 --players 12000 --output results/metrics.json
python -m unittest discover -s tests -v
```

Data is generated locally from explicit fictional assumptions; no employer data or internal results are used. Dependencies are pinned. Six tests cover feature availability, milestone eligibility, top-K, bootstrap reproducibility, duplicate players and unknown labels. This is a research prototype, not an operational scoring service. Real use requires event-level validation, late-event handling, label maturity, privacy review, calibration and drift monitoring, fairness evaluation and external validation.

## Context

[Adam Carpenter's article](https://medium.com/googleplaydev/why-the-first-ten-minutes-is-crucial-if-you-want-to-keep-players-coming-back-to-your-mobile-game-4a89031b6308) motivated the focus on early player experience; its time-based discussion does not provide the models here. The prediction of payment is a separate extension. Related projects: [D7 churn prediction](https://github.com/anna-karpova-product-data/player-churn-prediction) and [early player skill prediction](https://github.com/anna-karpova-product-data/early-player-skill-prediction).
