# Development roadmap

Each phase ends with tests, a benchmark against the previous version, and a keep/revert decision recorded in EXPERIMENT_LOG.md.

| Phase | Goal | Exit test |
| --- | --- | --- |
| 1. Rules core (done) | Correct rules, position IDs, baselines, benchmark harness | Move generation identical to gnubg on thousands of positions |
| 2. First neural evaluator (in progress) | TD(λ) self-play MLP (TD-Gammon-sized, numpy) with 5 outputs (win, gammon, backgammon, both sides) | Beats HeuristicBot clearly; measured vs gnubg 0-ply |
| 3. Speed | Rust move generator + batched inference via PyO3; Python stays the oracle | Same move sets as Python; ≥20× self-play throughput |
| 4. Bigger nets | PureTD-style MLP (200 inputs, [512,512,256,256]), contact/race split, checkpoints and held-out positions | Beats phase-2 net and gnubg 0-ply with CI excluding 0 |
| 5. Search | 1- and 2-ply expectimax with pruning, position cache | Beats same net at 0-ply; time per move recorded |
| 6. Bear-off databases | One-sided 15×6 and two-sided 6×6, exact | Matches gnubg bearoff equities |
| 7a. Money cube (done) | Janowski cubeful equity; double/take/pass/too good; cube in games, benchmarks, phone app | Matches gnubg cube decisions given gnubg's probabilities (95.7% / 99.6%) |
| 7b. Match play | MET, Crawford/post-Crawford, score-dependent gammon values; Jacoby and beavers for money | Cube error vs gnubg at sample scores |
| 7c. Learned cube | Cubeful output trained directly (PureTD-style) | Beats Janowski cube head to head |
| 8. Rollouts | Truncated, quasi-random, variance-reduced | Agreement with gnubg rollouts on benchmark positions |
| 9. Package and API | Python package, JSON API, local analysis UI | Install from clean checkout passes tests |

## Backlog (ranked)

1. Distill from gnubg 2-ply labels on Colab, then TD fine-tune: better probabilities improve both checker play and cube.
2. Match play (7b).
3. Rust move generator, for large-scale self-play.

## Where heavy jobs run

Training and large benchmarks run in Google Colab (`colab/train_and_benchmark.ipynb`) on a many-core runtime, saving to Google Drive and optionally pushing results to the `colab-results` branch. Coding sessions write code and tests and read results; they don't wait on long jobs.
