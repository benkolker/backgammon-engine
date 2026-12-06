# Experiment log

Newest first. Each entry: weakness, change, evidence, decision.

## E8: Phone app applied the bot's move to the wrong side (2026-12-06)

- **Bug:** the web app stored the bot's chosen position with the sides swapped, so the bot moved the human's checkers. It was live in the first published version. The JS engine parity tests didn't catch it because they test engine functions, not the page's glue code.
- **Fix:** corrected the assignment. Added a page-level test (Playwright) that plays bot turns through the real page and checks only the bot's checkers moved: 23/23 correct.

## E7: Distillation from gnubg (2026-12-06)

- **Weakness:** the TD net's winning chances were off by 7.3 points on average vs gnubg (2,000 positions), so its cube decisions were poor (see E6).
- **Change:** supervised training on gnubg 0-ply labels: 500k positions from gnubg self-play with 10% random moves, 30 epochs, 128 hidden.
- **Result:** P(win) error 2.5 points. Cube decisions agree with gnubg's on 94.1% of positions (TD net 87.4%). vs gnubg 0-ply: cubeless −0.265 ± 0.057 ppg (TD net −0.578), with cube −0.512 ± 0.147 (TD net −2.465). vs the TD net with cube: +1.179 ± 0.578.
- **Decision:** keep; it is the default Colab mode. Labels from gnubg 2-ply are next (costs ~110 labels/s per core).

## E6: Cube benchmarks (2026-12-06)

- Same TD net with vs without cube logic, cube on: +0.418 ± 0.025 ppg. The cube logic is worth points between equal players.
- TD net vs gnubg 0-ply with cube: −2.465 ± 0.491 (cubeless −0.578). The cube magnifies probability errors; diagnosis in E7.
- Heuristic bot (never doubles, always takes) vs gnubg 0-ply with cube: −1.724 ± 0.097.

## E5: Cube game dice bug (2026-12-06)

- **Bug:** in cube games, a player who could not double (cube owned by the other side or at 64) did not reroll, so they replayed the previous dice. Found when a benchmark game never ended. A first result (+0.501 for cube logic) was produced with the bug and discarded.
- **Fix:** always reroll. Regression tests: cube games with non-doubling bots reproduce the cubeless game exactly, and games with an owned cube finish.

## E4: Cube math vs gnubg (2026-12-06)

- **Check:** fed gnubg's own 0-ply probabilities into our Janowski cube code and compared with gnubg's 0-ply cube decisions on 3,000 positions (cube centred and owned).
- **Result:** double/no-double agreement 95.7%, take/pass 99.6% (x_race 0.68). x_race 0.8: 95.5% / 99.1%; 0.9: 95.2% / 98.7%.
- **Decision:** x = 0.68 for contact and race. Remaining gap: gnubg's position-class refinements.

## E3 — TD learning rate (2026-12-04)

- **Question:** which learning rate for the 80-hidden-unit TD(0) net?
- **Setup:** three runs, same seed, lr 0.1 / 0.03 / 0.01. 10k-game snapshots benchmarked against HeuristicBot, 300 duplicate-dice pairs (600 games) each.
- **Result:** lr 0.1 +0.282 ± 0.115 ppg; lr 0.03 +0.128 ± 0.108; lr 0.01 −0.257 ± 0.119.
- **Decision:** stopped lr 0.01 at 12k games (clearly behind; compute is scarce). Continue 0.1 and 0.03.

## E2 — Duplicate-dice benchmarking (2026-12-04)

- **Change:** each benchmark pair replays the same seeded dice with seats swapped.
- **Effect:** heuristic vs gnubg 0-ply, 4,000 games: ±0.036 ppg (95% CI). Plain independent games typically need several times more games for that precision.
- **Decision:** keep as the standard harness.

## E1 — Move generation correctness (2026-12-04)

- **Check:** our legal-move sets vs gnubg's on 4,500 positions from real games, plus all 21 opening rolls.
- **Result:** identical. Two hand-written test cases initially failed; the expectations were wrong (the opponent's checkers sat on my 1-point, blocking 5/1 and 7/1). The tests were fixed; the engine was unchanged.
