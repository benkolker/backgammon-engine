# Benchmarks

All numbers measured on the development laptop (i7-1355U, 16 GB, no GPU),
often while a training run used most cores, so speeds are conservative.
Raw records: `logs/benchmarks.jsonl`, `logs/error_rates.jsonl`,
`logs/throughput.jsonl`, `models/<run>/log.jsonl`.

## Methodology

* **Head-to-head**: cubeless money games unless marked cubeful. Games are
  played in pairs with identical dice and seats swapped (duplicate dice). The
  95% CI is 1.96 x standard error over **pair means**. "ppg" = points per
  game for the first-named player. A result is called a win/loss only if the
  CI excludes 0.
* **Open Sage** (`bgsage` 2.2.20261202) is the external reference. Its level
  names follow XG: `sage:1ply` = static evaluation (gnubg/our "0-ply"),
  `sage:2ply` = one roll of lookahead (our "1-ply"), `sage:3ply` = our "2-ply".
* **Error rate**: `tools/error_rate.py`. Fixed test set of positions from
  Open Sage self-play (seed 2026). For each unforced decision, equity loss of
  our play vs the reference's best, both scored by Open Sage at the reference
  level, cubeless. Reported in millipoints per decision (mppd);
  "PR-like" = 500 x mean loss. **Limitations**: measures disagreement with
  one reference engine; the reference is not perfect; Open Sage's own lower
  levels look artificially good against it because they share its network
  (its static level scores 2.1 mppd vs its own 2-ply). Not comparable to XG
  PR values.
* **Gating during training**: candidate vs current run champion, 20,000
  pairs (40,000 games), 0-ply, promotion only if the lower CI bound > 0.

## Throughput (single thread unless noted)

| Measure | Value | Notes |
|---|---|---|
| Legal move generation | 8,200 positions/s from Python; ~30k/s in a tight loop | measured with training running |
| Static evaluations (net, 200-128-5) | 78,900 /s | sparse forward pass |
| Move decisions, 0-ply | 425 /s | |
| Move decisions, 1-ply | 19.6 /s | ~50 ms each |
| Move decisions, 2-ply | 0.31 /s | ~3 s each; filter K=4 |
| TD self-play training, h=128 | 600-1,000 games/s, 10-12 threads | Hogwild; laptop throttles |
| TD exact-Bellman training | 4.6 games/s on 2 threads (shared CPU) | ~21x cost per move |
| Open Sage static | ~0.2 ms/decision | for comparison |

## Training run `td_h128` (200-128-5, TD(0), sampled Bellman)

| Games | vs heuristic (ppg, 4k games) | vs previous champion (ppg, 40k games) | Promoted |
|---|---|---|---|
| 0.5 M | +1.017 ± 0.037 | first | yes |
| 1.0 M | +1.053 ± 0.038 | +0.031 ± 0.013 | yes |
| 1.5 M | +1.040 ± 0.038 | +0.014 ± 0.012 | yes |
| 2.0 M | +1.079 ± 0.037 | +0.014 ± 0.011 | yes |
| 2.5 M | +1.101 ± 0.036 | +0.011 ± 0.011 | yes (barely) |
| 3.0 M | +1.093 ± 0.037 | +0.006 ± 0.011 | no |
| 3.5 M | +1.110 ± 0.038 | +0.006 ± 0.011 | no |

Interpretation: fast early learning, diminishing returns after ~2 M games
for a 128-unit network, consistent with TD-Gammon-era reports of small nets
plateauing. Next step tested: a wider network (below).

## Against Open Sage

| Our player | Opponent | Games | Result (ppg, 95% CI) | Verdict |
|---|---|---|---|---|
| 100k-game smoke model, 0-ply | sage:1ply | 400 | -0.395 ± 0.126 | loss |
| td_h128 2.5 M, 0-ply | sage:1ply | 3,000 | -0.124 ± 0.045 | loss |
| td_h128 2.5 M, 1-ply | sage:1ply | 1,200 | -0.068 ± 0.069 | inconclusive |

## Search depth (td_h128 4 M checkpoint)

| Comparison | Games | Result |
|---|---|---|
| 1-ply vs 0-ply, same net (two seeds pooled) | 3,200 | +0.090 ± 0.044 ppg: 1-ply better |
| Error vs sage:3ply, 0 / 1 / 2-ply (same 200 positions) | 200 decisions | 11.5 / 9.1 / 7.0 mppd (CI ±4): monotone improvement, wide CIs |

## Cube decisions (cube-only test)

Same checker play on both sides (td_h128 4 M, 0-ply); A uses our Janowski
cube, B uses Open Sage's static cube decisions. Cubeful money, no Jacoby.

| Games | Result (A, ppg) | Verdict |
|---|---|---|
| 3,000 (seed 0) | -0.026 ± 0.064 | inconclusive |
| 10,000 (seed 5) | -0.030 ± 0.036 | inconclusive |
| pooled 13,000 | ~ -0.029 ± 0.031 | no significant difference from Open Sage's cube |

## Error rate vs Open Sage 3-ply (1,000 decisions, fixed checkpoint)

| Player | mppd | PR-like | errors > 0.02 | blunders > 0.08 |
|---|---|---|---|---|
| Open Sage static (calibration, same-family bias) | 2.7 ± 0.6 | 1.3 | 4.5% | 0.4% |
| td_h128 4 M, 0-ply | 11.4 ± 1.9 | 5.7 | 16.0% | 4.0% |
| td_h128 4 M, 1-ply | 5.9 ± 1.2 | 3.0 | 9.4% | 1.5% |

## Error rate vs Open Sage (preliminary, 300 decisions)

| Player | Reference | mppd | PR-like |
|---|---|---|---|
| Open Sage static (calibration) | sage:2ply | 2.1 ± 0.8 | 1.0 |
| td_h128 champion (~0.5-1 M games), 0-ply | sage:2ply | 14.4 ± 4.3 | 7.2 |
| td_h128 champion (~1 M games), 1-ply | sage:2ply | 8.0 ± 2.8 | 4.0 |

(The champion file changed during these two runs; to be redone on numbered checkpoints.)

## Leaderboard (default model = `models/champion.npz`)

| Rank | Model | Evidence |
|---|---|---|
| 1 | td_h256/g010000000 (= models/champion.npz) | beat td_h256 4 M by +0.0123 ± 0.0039 ppg (300k games, 0-ply, 2026-12-05); the run's own 40k-game gates from 4.5 M to 10 M were all within ±0.012 (not promoted there) |
| 2 | td_h256/g004000000 (backup `models/champion_h256_g4M.npz`) | beat td_h128 4 M by +0.017 ± 0.010 ppg (50k games, 0-ply) |
| 3 | td_h128/g004000000 | beat 2.5 M champion +0.012 ± 0.011 (40k games) |
| 4 | td_h128/g002500000 | earlier champion |
