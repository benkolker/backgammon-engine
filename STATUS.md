# Status

Last update 2026-12-09. Details: DEVELOPMENT_STATUS.md (state, commits, commands), BENCHMARKS.md
(results), ROADMAP.md (done and remaining).

- Champion: model F, `models/champion.npz`, SHA-256 9B58702D90DF8174EF56A2925F24D5897F4FA0AE451D8886E63784AEC712E37F
  (unchanged; backup models/archive/champion_F_20261208_003233.npz is identical).
- Strength: F 1-ply is level with Open Sage 1-ply (-0.021 +/- 0.028 ppg) and GNU 0-ply (+0.003 +/- 0.032),
  cubeless; F 0-ply is still behind both (-0.072, -0.059) and behind GNU 1-ply (-0.068 +/- 0.039).
  Speed: 0-ply 0.28 ms, 1-ply 2.7 ms, 2-ply about 155 ms per move.
- Tried and not promoted: a separate race network (-0.0052 ppg vs F), 34 hand-made contact inputs trained
  by distillation (-0.0222 ppg). TD training with the new inputs was halted at 550,000 of 1.5 M games
  (not evaluated); GPU handoff is tools/colab_train.py.
- Not done: F 1-ply vs GNU 1-ply and 2-ply vs Open Sage benchmarks; recognition of a third-party program.
- Nothing is pushed; branch stage2-dev.
