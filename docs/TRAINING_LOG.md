# Training log

## T1: local TD(0), 80 hidden units (2026-12-04)

| Run | lr | Games reached | Notes |
| --- | --- | --- | --- |
| td80_lr0.1 | 0.1 | 14k+ (still running locally) | 10k snapshot beats HeuristicBot +0.282 ± 0.115 ppg |
| td80_lr0.03 | 0.03 | 16k+ (still running locally) | 10k snapshot +0.128 ± 0.108 vs HeuristicBot |
| td80_lr0.01 | 0.01 | 12k, stopped | 10k snapshot −0.257 ± 0.119 vs HeuristicBot |

- Machine: 4-core cloud container, about 15–18 games/s per run.
- Code commit: 35a100c. Snapshots are not in git; they live in the container and will be lost when it is recycled.

## Next: Colab grid (T2)

`colab/train_and_benchmark.ipynb` runs `colab_run.py train`: one run per core over a 12-config grid (hidden 80/128/160/200; lr 0.05–0.2 decaying linearly to 0.01–0.02; seeds 1–2), resumable, saving to Google Drive. It then runs `colab_run.py evaluate`, which uses each run's newest snapshot.
