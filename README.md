# bgbot: a local backgammon analysis and practice engine

Suggests moves for any position, plays against you in the terminal, and plays other bots for benchmarking. It runs entirely on your machine. It is not built to play real people on apps or websites; there is no screen reading or input automation.

**Status (v0.1):** rules core verified against GNU Backgammon, baseline bots, benchmark harness, first TD-trained neural net in progress. Not yet strong: see [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pytest
pip install gnubg        # optional: reference opponent + cross-check tests
pytest -q
```

## Use

```bash
python -m bgbot hint --dice 31                          # start position
python -m bgbot hint --pos 4HPwATDgc/ABMA --dice 64 --bot gnubg2
python -m bgbot play --bot heuristic                    # play in the terminal
python -m bgbot bench heuristic gnubg0 --pairs 2000     # head-to-head with 95% CI
python train_td.py myrun --games 100000 --lr 0.1        # train a net
python -m bgbot bench net:models/myrun/g0100000.npz heuristic
```

Positions use GNU Backgammon position IDs. Moves use standard notation (`24/18 13/11`, `bar/22`, `6/off`).

## Docs

[Audit](docs/ENGINE_AUDIT.md) · [Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/DEVELOPMENT_ROADMAP.md) · [Benchmarks](docs/BENCHMARKS.md) · [Experiments](docs/EXPERIMENT_LOG.md) · [Training](docs/TRAINING_LOG.md) · [Limitations](docs/KNOWN_LIMITATIONS.md)
