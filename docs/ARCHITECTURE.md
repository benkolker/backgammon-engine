# Architecture

```
bgbot/
  board.py   positions, rules, legal moves, scoring          (no dependencies)
  posid.py   gnubg Position ID format
  game.py    game loop, opening roll, Bot protocol
  bots.py    RandomBot, HeuristicBot, GnubgBot (optional reference)
  bench.py   duplicate-dice head-to-head benchmarks with CIs
  cli.py     bgbot hint | bench | play
tests/       rule tests + gnubg cross-checks (skipped if gnubg missing)
docs/        audit, roadmap, benchmarks, logs, limitations
```

## Conventions

- **Position** = `(me, opp)`, each a 25-tuple: index `i` = own point `i+1`, index 24 = bar. Always from the side to move. My point `p` is the opponent's `25-p`. gnubg's board tuple is `(opp, me)` in the same layout.
- **Move** = tuple of `(from, to)` steps; 25 = bar, 0 = off. Canonical order: highest `from` first.
- **Bot protocol**: `choose(pos, dice, moves) -> index`, where `moves` comes from `legal_moves`. The engine owns the rules, so a bot can never play an illegal move.
- **Results** are cubeless points for seat 0 (±1/2/3) until the cube lands.

## Design rules

- The decision engine stays separate from any interface (CLI now, GUI later).
- The engine runs locally with no network access and no LLM. There is no screen reading or input automation; it is not built to play people on apps or sites.
- gnubg (GPL-3) is an optional external reference only. No gnubg code is copied into `bgbot`.
- Performance work moves only measured hot paths to compiled code (planned: Rust via PyO3), keeping the Python rules as the reference implementation and test oracle.
