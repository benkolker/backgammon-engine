# Benchmarks

## 2026-12-09: search depth, race network, hand-made features (champion F unchanged)

Cubeless money games, duplicate dice, 95% intervals, seed 20261209 (F's own results use the
same record format; games in logs/compete/depth_*.jsonl, not tracked).

| Match (F plays first) | F's result | Pairs |
|---|---|---|
| F 0-ply vs Open Sage 1-ply (12-08 baseline) | -0.072 +/- 0.012 ppg | 20,000 |
| F 1-ply vs Open Sage 1-ply | -0.021 +/- 0.028 ppg (cannot be told from even) | 4,000 |
| F 0-ply vs GNU 0-ply (12-08 baseline) | -0.059 +/- 0.031 ppg | 3,000 |
| F 1-ply vs GNU 0-ply | +0.003 +/- 0.032 ppg (even) | 3,000 |
| F 0-ply vs GNU 1-ply | -0.068 +/- 0.039 ppg (1,987 of 2,000 pairs; stopped early) | 1,987 |

Not run: F 1-ply vs GNU 1-ply, and F pruned or full 2-ply vs Open Sage (stopped on request before
they started). So most of the 0-ply gap is search depth: one ply of lookahead brings F level
with both opponents' static play, but not with their 1-ply.

Speed of F, this machine (tools/perf.py, 10 cores): 0-ply 0.28 ms per move, 1-ply 2.7 ms,
2-ply 155 ms (top 8 plays within 0.20, 4 replies deep) or 124 ms with the pruned variant
`champion@2f` (top 5 within 0.12, 3 replies; only 20% faster). The GUI, CLI, `assist` and API
default to 1-ply; hints use at least 1-ply; `stats` and game review default to 0-ply.
Practical choice: 1-ply for play and live advice, 2-ply for a position you are studying.

### Round 1 post-mortem (no label bug)
Teacher labels were checked: column order (win, win g, win bg, lose g, lose bg), side on roll,
cumulative, cubeless; they reproduce Open Sage's own cubeless equity within 0.003 (tests/test_distill.py).
The hand-written gradient matches finite differences. What the logs show: the fine-tuning rate
(1e-3, Adam) moved F's weights by about 14% for a validation-loss change of 1e-4, so Round 1 added
noise. The default is now 1e-4. Pure-race positions were 11% of the data.

### Experiment 1: separate race network (not promoted)
Race net trained on 250,000 non-contact positions outside the bearoff tables (half from F's games, half
random races, balanced by pip count), labelled by Open Sage 3-ply; 20,000 validation positions. Combined
file = F's contact network + this race network (models/exp_race/combined.npz, not tracked).

| | F | combined |
|---|---|---|
| Equity error on the validation set (mixed) | 0.056 | 0.028 |
| Equity error on 4,000 real self-play races | 0.0205 | 0.0203 |
| Checker error in races vs GNU 2-ply | 1.89 mp | 2.99 mp |
| Head to head vs F, 100,000 pairs | | -0.0052 +/- 0.0007 ppg |

Fails every check. F already matches the teacher on real races, so there was nothing to gain; the
improvement was on my random positions only. Note the 0-ply arena does not use the bearoff tables.

### Experiment 2: 34 hand-made contact inputs (not promoted)
Inputs 200..233 (escape counts and pips, made points, primes, containment, blots, direct and indirect
shots, home and deep checkers, mutual and one-sided contact, crash flags; bgengine/encoding.py).
A widened F with zero weights on them plays exactly like F (head to head 0.0000, 3,000 pairs).
- Supervised, 1.15 M contact positions with Open Sage 3-ply labels, rate 2e-4, 20 epochs: equity error
  on validation 0.0415 -> 0.0375; checker error 8.55 vs 8.72 mp; head to head vs F -0.0222 +/- 0.0052 ppg
  (100,000 pairs). Fails. As in Round 1, a closer fit to the teacher's labels did not give stronger play.
- TD self-play from the widened F (configs/td_features.json): halted on request at 550,000 of 1,500,000
  games (about 175-450 games/s while other jobs ran); never evaluated, so there is no result. Not promoted.

### Handoff
tools/colab_train.py trains on a GPU with the engine's own encoder and writes a .npz bgengine loads as
it is (see its header for the steps). Expect little from more distillation alone: all three supervised
attempts were weaker than F in play. TD self-play with the new inputs is the untested route and needs
bgengine/td.py (it already uses the new encoder) on a CPU or a port of it.
## 2026-12-08: champion F baseline (tools/baseline.ps1, seed 20261208)

Duplicate dice, 95% intervals, F at 0-ply unless noted. Games in logs/compete/.

| Opponent and format | F's result | Pairs |
|---|---|---|
| Open Sage 1-ply, money, cubeless | -0.072 ± 0.012 ppg | 20,000 |
| Open Sage 1-ply, money, cube + Jacoby | -0.136 ± 0.032 ppg | 20,000 |
| F 1-ply vs Open Sage 1-ply, money | -0.074 ± 0.051 ppg | 8,000 |
| Open Sage 1-ply, 1 / 3 / 5 points | 46.4 ± 0.9 / 45.6 ± 1.2 / 47.0 ± 1.2 % | 5,000 / 3,000 / 3,000 |
| Open Sage 1-ply, 7 / 9 / 11 points | 45.0 ± 1.2 / 45.5 ± 1.5 / 43.3 ± 1.5 % | 3,000 / 2,000 / 2,000 |
| gnubg 0-ply, money, cubeless | -0.059 ± 0.031 ppg | 3,000 |
| gnubg 0-ply, money | -0.116 ± 0.088 ppg | 2,000 |
| gnubg 0-ply, 7 points | 45.0 ± 2.7 % | 600 |
| F 1-ply vs gnubg 2-ply, money | -0.17 ± 0.33 ppg (too small to say) | 160 |

Cube: replacing F's cube decisions with Open Sage's changes 7-point results by
+0.07 ± 0.98% (6,000 matches), so the gap is checker play. An earlier 320-match
GNU experiment suggested early doubling; that did not hold up, and three tuned
doubling rules did not help.

Checker error vs gnubg 2-ply (8,000 held-out decisions, tools/error_by_type.py):
8.7 millipoints at 0-ply, 4.9 at 1-ply. Largest: positions with all own checkers
escaped but contact remaining (15.2, a third of all error).

### Training round: none promoted

| Candidate (30 epochs from F) | vs F, 200,000 cubeless games | Error 0-ply |
|---|---|---|
| A: control, old 1-ply labels | -0.0034 ± 0.0048 ppg | 8.42 |
| B: Open Sage 3-ply labels | -0.0097 ± 0.0050 ppg | 8.45 |
| C: 3-ply + 300k weak-area positions | -0.0069 ± 0.0050 ppg | 8.40 |

B and C are significantly weaker than F; A cannot be told apart from it. Lower
error against gnubg did not mean stronger play. Race error rose from 1.9 to
2.7-3.3; an untested guess is that the supervised pass undoes part of F's
self-play tune. Candidates are in models/deep_*.

### Board images with dice and cube (tools/board_dataset.py measure, 2026-12-08)
Test images are separate from the calibration images. gnubg: GNU Backgammon's own PNG export
(positions with tall stacks, bar, bear-off, cubes 1-64, dice). GUI: real screenshots of this
program's window. Correct = checkers, dice and cube all right.

| Set | Images | Correct | Read without warning | Wrong without warning |
|---|---|---|---|---|
| gnubg size 4, 5, 6 (calibrated) | 300 | 300 | | |
| gnubg size 7 (never calibrated) | 100 | 83 | | |
| gnubg all | 400 | 383 | 302 | 0 |
| GUI screenshots | 200 | 200 | 174 | 0 |

Calibration used 1,812 gnubg and about 600 GUI images. The images and positions are generated
by us and one renderer per profile, so this shows the method works, not that it works on any
other program; an uncalibrated image size is already worse.

### Board recognition, first version (tools/vision_accuracy.py)
720 positions on 12 generated board variants: 627 read exactly (99.3% of points).
432 readings had no warning and none of those was wrong; the rest warn, mostly
for stacks taller than five. These boards are drawn by our own script, so treat
this as an upper bound: no real program has been measured.

## 2026-12-08: Stage 2 decision changes (model F unchanged)

New decisions against the previous ones, same network, 0-ply, paired dice with
seats swapped, 95% intervals. Records: logs/stage2.jsonl, script:
logs/stage2_bench_script.py.

| Change | Result | Games, seeds | Verdict |
|---|---|---|---|
| Jacoby-aware checker play and double decision | +0.035 ± 0.011 points per game (money, Jacoby) | 100,000, 900000-949999 | better |
| Tie-break by money equity at match scores | 50.02% ± 0.06% of 1-point matches | 30,000, 900000-914999 | no measurable difference |

The "old" player restores cubeless checker play and the old centred-cube double
rule. Take decisions are identical for both players.

Jacoby no-double equity against gnubg 1.08.003 0-ply on 1,500 positions (both
formulas fed gnubg's probabilities): mean error 0.049 before, 0.016 after
(825 positions with over 20% gammons: 0.070, 0.018).

Speed of F after Stage 2: 0-ply 0.35 ms, 1-ply 2.5 ms, 2-ply 0.38 s per
decision, peak 179 MB (single run; earlier 0.27 ms, 2.5 ms, 0.2-0.35 s).

## 2026-12-07/08: expert distillation (current results)

**Current champion: model F** (`models/champion.npz`, SHA256 9B58702D90DF8174...), promoted 2026-12-08.
Below, "champion" means the previous champion and "candidate" means F.

"champion" = `models/champion.npz` as of 12-05 (archived copy in models/archive).
"candidate" = `models/production_candidate/model.npz` (model F). Cubeless unless said.
All intervals are 95%. Raw records: logs/*.jsonl.

### Models

| Model | Lineage | Hidden / params / file | Epochs, train time | Val loss / equity MAE | vs champion (200k games) |
|---|---|---|---|---|---|
| champion | TD self-play 10 M | 256 / 52,741 / 213 kB | - | - | - |
| A distill_h256 | champion + Open Sage labels (1.08 M) | same | 40, 13 min | .20029 / .0375 | +0.031 +/- 0.005 |
| B multi_h256 | champion + Sage/gnubg/wildbg targets | same | 40, 11 min | .20044 / .0378 | +0.032 +/- 0.005 |
| C multiwb_h256 | B data + wildbg rollouts (1.57 M) | same | 40, 7 min | .20063 / .0384 | +0.035 +/- 0.005 |
| D multiwb_h384 | A widened, C data | 384 / 79,109 / 318 kB | 40, 11 min | .20043 / .0353 | +0.043 +/- 0.005 |
| E control_h256 | A, C data | 256 | 40, 9 min | .20048 / .0360 | +0.044 +/- 0.005 |
| F candidate | E + 600k TD self-play games | 256 | ~15 min | - | +0.051 +/- 0.005 |

Validation labels differ between A (Sage only) and B-E (weighted teachers where
available), so val columns are only roughly comparable. D vs E head to head:
+0.002 +/- 0.004, so the larger network showed **no** advantage; D's lead over C
came from starting at A. F vs E: +0.006 +/- 0.005.

### Final validation of the candidate (fresh seeds and positions)

At equal depth the candidate is still clearly weaker than Open Sage; it is not elite.
E and F are roughly equal (fresh 1-ply error: E 4.6, F 5.1, within noise).
Validation ran before the incremental-evaluation speed-up, which chose identical moves on 640 positions.

| Test | champion | candidate |
|---|---|---|
| Head to head, 400,000 games, 0-ply | | +0.0488 +/- 0.0037 ppg |
| Head to head, 6,000 games, 1-ply | | +0.066 +/- 0.030 ppg |
| vs gnubg 0-ply, 6,000 games | -0.093 +/- 0.031 | -0.047 +/- 0.031 |
| vs Open Sage static, 20,000 games | -0.103 +/- 0.017 | -0.058 +/- 0.017 |
| UNEQUAL DEPTH: candidate 1-ply vs Open Sage static, 6,000 games | | -0.015 +/- 0.031 (level) |
| Checker error vs gnubg 2-ply, 0-ply (4,000, mppd) | 12.0 +/- 1.2 | 8.4 +/- 0.9 |
| Checker error vs gnubg 2-ply, 1-ply | 7.1 +/- 0.8 | 5.1 +/- 0.6 |
| Cube error vs Sage 2-ply, money (3,600, millipoints) | 2.9 +/- 1.0 | 1.6 +/- 0.7 |
| Cube error vs Sage 2-ply, match (8,400) | 3.3 +/- 0.7 | 1.9 +/- 0.4 |

Matches with full cube and Crawford, 0-ply, 6,000 per length, candidate vs champion:

| Length | Wins-losses | Win rate | Elo |
|---|---|---|---|
| 1 | 3123-2877 | 52.1 +/- 1.2% | +14 |
| 3 | 3146-2854 | 52.4 +/- 1.2% | +17 |
| 5 | 3144-2856 | 52.4 +/- 1.2% | +17 |
| 7 | 3213-2787 | 53.6 +/- 1.2% | +25 |

The earlier round robin (champion, A-D; 1,000 matches per cell) is in
logs/tournament.jsonl. Its 40 cells were mostly inconclusive: 1,000 matches
cannot resolve a 2% edge, and a few "significant" cells are expected by chance.

### Cube formulas alone (Sage's probabilities fed into our cube code, match play)

Old code 3.36 millipoints per decision, current code 0.16 (2,100 decisions).
Post-Crawford is covered by unit tests only, not by a reference benchmark.

### Teachers

Mean absolute equity difference on 10,000 held-out positions: Sage-gnubg 0.028,
Sage-wildbg 0.051, gnubg-wildbg 0.048; spread above 0.10 on 17% of them
(33% in the 200,000 training positions, half of which were picked as hard).

### Speed (i7-1355U, candidate)

Static evaluation 290-370k/s on one thread; move choice 0.27 ms (0-ply),
2.5 ms mean / 6.7 ms p95 (1-ply), about 0.2-0.35 s (2-ply, noisy: the laptop
throttles). About 10 logical processors busy during search; peak RAM 180 MB.
Incremental first-layer evaluation: 1-ply 1.3-1.4x faster, identical moves on
600 positions; no reliable 2-ply gain.

---

_Older results (to 2026-12-05) follow._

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

## Leaderboard before 2026-12-08 (historical; F is now the default model)

| Rank | Model | Evidence |
|---|---|---|
| 1 | td_h256/g010000000 (= models/champion.npz) | beat td_h256 4 M by +0.0123 ± 0.0039 ppg (300k games, 0-ply, 2026-12-05); the run's own 40k-game gates from 4.5 M to 10 M were all within ±0.012 (not promoted there) |
| 2 | td_h256/g004000000 (backup `models/champion_h256_g4M.npz`) | beat td_h128 4 M by +0.017 ± 0.010 ppg (50k games, 0-ply) |
| 3 | td_h128/g004000000 | beat 2.5 M champion +0.012 ± 0.011 (40k games) |
| 4 | td_h128/g002500000 | earlier champion |

