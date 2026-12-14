# Threshold sweep: accuracy vs cost

![Accuracy vs cost per decision](pareto.png)

Reproduce: `python -m eval.sweep --out docs/pareto.png` (fixed seed 7, 2000 bootstrap resamples,
no API calls). It reads the recorded decisions of two independent runs of each model.

## Setup

- Task: classify a photo as normal or defective (VisA dataset, 4 item types).
- Cheap agent: Claude Haiku 5.5. Strong verifier: Claude Sonnet 5.5. Same prompt (v2), images
  downscaled to 1,000 px, thinking off.
- Router: if the cheap agent's `p_defective` is below `lo` accept "normal"; at or above `hi` accept
  "defective"; in between, escalate to the verifier.
- 54 threshold pairs (`lo` x `hi`). Thresholds are **chosen on 96 calibration images** and reported
  on **600 held-out images** (300 normal, 300 defective). Intervals are 95% bootstrap over images.

## Results

| Strategy | Accuracy | Cost per 1,000 decisions | Escalated |
|---|---|---|---|
| Haiku alone | 78.8% [75.6, 81.9] | $0.14 | 0% |
| **Router, lo=0.2 / hi=0.5 (chosen on calibration)** | **86.0% [83.4, 88.6]** | **$0.99** | **30%** |
| Router, lo=0.15 / hi=0.5 | 86.8% [84.1, 89.3] | $1.29 | 41% |
| Sonnet alone | 86.6% [83.8, 89.3] | $2.87 | 100% |

- The chosen router **costs 35% of Sonnet alone** and its accuracy is statistically
  indistinguishable from it: -0.6 points, paired 95% interval [-2.0, +0.8].
- It is **+7.2 points better than Haiku alone** (interval [+5.2, +9.5]) for about 7x the cost of
  Haiku, which is still 3x cheaper than Sonnet.
- It beats a random mix: escalating a random 30% of pieces would give about 81%; routing gives 86%
  (+4.9 points).

## Recommendation

Use **lo = 0.2, hi = 0.5**. The cheap agent's probability is a good ranking signal (AUC 0.89), but
it is overconfident in the "normal" direction: it often misses defects with `p` around 0.2. A low
`lo` therefore sends anything with even a mild suspicion to the verifier, while `hi = 0.5` lets the
cheap agent keep the clear-cut defects. If a missed defect is expensive, lower `lo` to 0.15: it escalates
11 points more of the pieces (41% vs 30%) for about $0.30 more per 1,000 decisions; the measured
accuracy difference is within the noise.

## Caveats

- 600 evaluation images and 4 item types: intervals are about +-2.7 points, so differences below
  3 points between policies are not established. Many threshold pairs give identical results because
  few probabilities fall between 0.5 and 0.6.
- Thresholds were picked on only 96 calibration images; the choice is not stable to small changes.
- Run-to-run noise is small in aggregate (accuracy moved 0.2 points between two runs) but
  individual labels flip (3.8% for Haiku, 1.5% for Sonnet between runs).
- The best absolute accuracy seen is Sonnet alone with prompt v1 (88.7%). The router keeps the
  prompt-v2 numbers; combining the prompts is untested.
- Costs are API list prices in USD at the time of the experiment, tokens measured per call.
