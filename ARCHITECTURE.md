# Architecture

## Technology choice

Measured, not assumed (see BENCHMARKS.md "Throughput"):

* No C/C++/Rust compiler and no CUDA on this machine, so a compiled core in
  Rust/C++ or GPU training was not an option without installing large
  toolchains. **Python + Numba** gives compiled-speed loops (move generation
  ~30k calls/s from Python, much faster inside Numba) with no toolchain.
* PyTorch is not used: for a 200x128 network evaluated one position at a time
  inside move loops, a hand-written sparse forward pass in Numba is faster than
  framework dispatch, and online TD needs per-move updates. This keeps
  dependencies to numpy/numba/scipy.
* Training runs every game inside Numba with lock-free shared weights across
  threads (Hogwild), so all 12 hardware threads are used.

## Modules (`bgengine/`)

| Module | Responsibility |
|---|---|
| `board.py` | 26-int8 position from the side to move; flip, pip counts, contact test |
| `movegen.py` | Complete legal play generation (BFS over dice, dedup by resulting position, max-dice and higher-die rules) |
| `rules.py` | Game end, single/gammon/backgammon, money scoring incl. Jacoby, dice check |
| `session.py` | Saved matches: autonomous play, pause/resume, replayed and validated on load |
| `encoding.py` | 200-unit sparse input encoding |
| `nn.py` | Network (200 -> H sigmoid -> 5 sigmoid), sparse forward pass, save/load (atomic) |
| `td.py` | TD(0) self-play training, parallel Hogwild |
| `arena.py` | Fast Numba head-to-head (0-ply nets, heuristic, random) used for gating |
| `bearoff.py` | One-sided (15 checkers) and two-sided exact (<= 6 checkers) databases |
| `search.py` | 0/1/2-ply expectiminimax with move filter, rollouts |
| `cube.py` | Janowski cubeful equity, money and match cube decisions |
| `met.py` | Match equity table generated from a random-walk cube model |
| `game.py` | Game/match state machine: dice, cube, Crawford, scoring |
| `engine.py` | Facade: evaluate, analyze_move, cube, rollout, explanations |
| `explain.py` | Heuristic feature descriptions for explanations (clearly labelled) |
| `bot.py` | Engine as a player in `Game` |
| `posid.py` | gnubg Position ID and plain-text import/export |
| `cli.py`, `tui.py` | Command-line interface, terminal play |
| `gui.py` | tkinter board: human vs engine, hints, cube, undo, history, position analysis |
| `benchmark.py` | Multiprocess duplicate-dice matches incl. Open Sage opponent |

Tools: `tools/train.py` (checkpointing, resume, champion gating),
`tools/build_bearoff.py`, `tools/error_rate.py`, `tools/crosscheck_bgsage.py`,
`tools/gui_screenshot.py`.

## Data flow

```
self-play (td.py, N threads) --updates--> shared weights --every chunk--> models/<run>/latest.npz
        every eval_every games: checkpoint -> arena vs run champion (duplicate dice)
        promote only if ahead by > 95% CI half-width -> models/<run>/champion.npz
manual promotion after benchmarks -> models/champion.npz (default model)

query (CLI/GUI) -> Engine: legal_moves -> eval_afters(ply) -> [network | bearoff DB | terminal]
                         -> cube: onroll eval (ply) -> Janowski / MET -> decision
```

## Key decisions and trade-offs

1. **Position representation**: always from the side on roll; flipping is a
   cheap array reversal. Same layout as Open Sage, which let us cross-check
   move generation directly.
2. **Plays are distinct resulting positions**, the only correct notion of
   "different move" for evaluation; one representative checker sequence is
   kept for display.
3. **Network outputs** 5 cumulative probabilities (win, win g, win bg, lose g,
   lose bg) with consistency enforced at evaluation. Equity derived from them.
4. **Cubeless network + Janowski cube** rather than a learned cubeful network:
   training a cubeful net needs cube-aware self-play and far more games. The
   Janowski conversion is a well-understood baseline. Limitation: cube
   efficiency x is heuristic (0.68 contact, 0.6-0.8 race).
5. **Match play cube decisions** are an approximation: dead-cube MWC from the
   MET plus a Janowski live-cube correction scaled into MWC. Checker play in
   match play uses cubeless money equity (no score-dependent gammon
   weighting yet).
6. **Bearoff**: exact two-sided DB where small; one-sided approximation
   otherwise. Replaces the network in all no-contact home-board positions.
7. **Search**: gnubg ply naming. 1-ply is the default for analysis/play;
   2-ply is available but slow on this CPU (seconds per move).
8. **Champion safety**: checkpoints are never overwritten (atomic writes,
   numbered files); the champion file is replaced only after a statistically
   significant head-to-head win.

## Known limitations

* Explanations: equities/probabilities are measured; the verbal notes are
  feature descriptions, not the network's reasons.
* No learned cubeful evaluation; no score-aware checker play in matches.
* Rollouts are cubeless and use 0-ply players.
* gnubg Position ID player order unverified.

## Update 2026-12-08

Added `expert.py` (datasets), `gnubg.py` and `wildbg.py` (teachers). Match cube
decisions now compute take and cash points for the score, recursively. Checker
play in matches was already score-aware at the root (the limitation text
above is out of date); inner search nodes still use money equity.
