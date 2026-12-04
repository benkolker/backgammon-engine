# Engine audit

**Date:** 2026-12-04

## Starting point

No earlier code existed. On 2026-12-04 the session was empty, no GitHub repo held a backgammon project, and no local folder was shared. The project starts from scratch, guided by the research doc "Backgammon: Research and Bot Build Plan" (claude.ai artifact).

## Current architecture (v0.1)

| Component | File | State |
| --- | --- | --- |
| Board representation | `bgbot/board.py` | Two 25-int tuples, both seen from the side to move; gnubg-compatible layout |
| Legal move generation | `bgbot/board.py` | Full rules: bar entry, hits, max dice usage, larger-die rule, bear-off. Deduplicated by resulting position |
| Dice handling | `bgbot/game.py` | Seeded `random.Random`; dice consumed independently of moves (enables duplicate-dice benchmarks) |
| Position input/output | `bgbot/posid.py` | gnubg Position ID encode/decode |
| Evaluation | `bgbot/bots.py` | Hand-written linear heuristic only. No neural net yet |
| Search | none | 0-ply only |
| Cube / match play | none | Games are cubeless; gammons and backgammons are scored |
| Benchmarks | `bgbot/bench.py` | Duplicate-dice pairs, multiprocessing, 95% CI, JSONL log |
| Interfaces | `bgbot/cli.py` | `hint`, `bench`, `play` (terminal) |
| External reference | `GnubgBot` | gnubg 1.1.0a17 Python bindings, any ply |

## Tests

23 tests, all passing. They include:

- Hand-built rule cases with exact expected move sets: forced larger die, must use both dice, dancing, bar entry first, bear-off with higher dice, no bear-off with a checker outside, scoring.
- Move generation compared with GNU Backgammon on 4,500 positions from real games and all 21 opening rolls: identical sets of resulting positions.
- Position IDs match gnubg on 500 positions, and round-trip.

## Known bugs

None open. Two early test expectations were wrong; the engine was right. Both were fixed (see EXPERIMENT_LOG).

## Bottlenecks

Pure-Python move generation runs about 5,700–7,900 moves/s, roughly 100 games/s per core (measured on this 4-core container). That is fine for testing and benchmarks. It is about 1,000× too slow for PureTD-scale self-play (~250M games).

## Highest-value next steps

1. A neural-net evaluator trained by TD self-play: the core of every strong engine.
2. Rust move generator plus batched inference, once the training loop exists to profile.
3. 1- and 2-ply search with pruning, then cube decisions.
