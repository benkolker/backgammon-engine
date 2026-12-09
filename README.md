# bgengine: a local backgammon engine built from scratch

Rules engine, TD-trained neural evaluator, expectiminimax search, exact
bearoff databases, doubling-cube and match-play logic, a command-line tool
and a graphical board. Runs offline on a CPU-only laptop.

Measured strength and its limits are in [BENCHMARKS.md](BENCHMARKS.md). In
short: the engine plays solid, legal, reasonable backgammon and beats simple
baselines by a wide margin. It is **clearly weaker than Open Sage**, a
near-state-of-the-art open engine. It is not an elite engine.

## Install (Windows, PowerShell)

```powershell
cd C:\Users\ben\backgammon-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\build_bearoff.py     # ~3 min, writes data/bearoff.npz (if missing)
.\.venv\Scripts\python.exe -m pytest -q               # ~1-2 min, first run compiles Numba code
```

The default model is `models/champion.npz`. The first command each session
takes 10-30 s while Numba loads or compiles its cache.

## Play

```powershell
.\.venv\Scripts\python.exe -m bgengine gui                 # graphical board
.\.venv\Scripts\python.exe -m bgengine play --ply 1        # terminal, money game
.\.venv\Scripts\python.exe -m bgengine play --match 7      # terminal, 7-point match
```

GUI: click a checker, then its destination; legal destinations are
highlighted. Right-click moves a checker by the larger die. Buttons: Roll,
Double, Undo step, Undo turn, Hint (ranked plays with equities and
probabilities), Cube? (double/take/pass analysis), plus an engine-strength
selector (0/1/2-ply) and match length. Paste a Position ID and press
Analyze to study a position without replaying a game.

Terminal games are saved after every action under `games/`; press `q` to pause and
use `play --save <file>` to resume. The GUI resumes its latest unfinished game.
Match lengths run from 1 to 25 points.

## Engine against engine

```powershell
.\.venv\Scripts\python.exe -m bgengine run --save games\m7.json --match 7 --ply 1
```

Run the same command again to resume. `--model-b` gives the second player another
checkpoint, `--games N` plays a money session, `--max-steps N` pauses early.

## Tournaments

```powershell
.\.venv\Scripts\python.exe -m bgengine compete --b sage@1ply --match 7 --pairs 2000 --out logs\compete\sage_7pt.jsonl
```

Players: `champion[@ply]` or any checkpoint path, `gnubg@N`, `sage@1ply|3ply`,
`heuristic`, `random`. Every pair uses the same dice with seats swapped. Run the
same command again to resume. `--cubeless`, `--no-jacoby` and `--seed` select the
rules and dice; money play is the default (`--match 0`). gnubg is slow here
(about 20 s of CPU per 7-point match at 0-ply when batched poorly; use at least a
few hundred pairs so calls batch well).

## Analyze

```powershell
# rank plays for a roll (1-ply), with explanation
.\.venv\Scripts\python.exe -m bgengine analyze --pos 4HPwATDgc/ABMA --dice 3 1 --ply 1
# cube decision, money (Jacoby) or match play
.\.venv\Scripts\python.exe -m bgengine cube --pos <ID> --jacoby
.\.venv\Scripts\python.exe -m bgengine cube --pos <ID> --match 7 --score 4 2 --cube 2 --owner me
# list every legal play
.\.venv\Scripts\python.exe -m bgengine moves --pos <ID> --dice 6 6
# Monte Carlo rollout of the top plays
.\.venv\Scripts\python.exe -m bgengine rollout --pos <ID> --dice 4 3 --trials 1296
# import/export formats, MET
.\.venv\Scripts\python.exe -m bgengine export --pos <ID>
.\.venv\Scripts\python.exe -m bgengine met -n 9
```

Positions: a GNU Backgammon Position ID, or 26 comma-separated integers in
bgengine's layout (see `bgengine/board.py`), always from the view of the
player on roll. Position IDs have been checked against GNU Backgammon itself.

Output shows **measured** numbers (equity, win/gammon/backgammon chances) and
separately labelled **heuristic commentary** (blots, points, primes) that
describes the positions; the commentary is not the network's reasoning.

## Statistics and screenshots

```powershell
.\.venv\Scripts\python.exe -m bgengine stats
```

`--pos` also accepts an XGID, which sets the cube, score and dice.

### Reading boards from images

`see IMAGE --profile gnubg` reads checkers, dice and cube from a PNG and prints an XGID
(the player on roll is at the bottom). Profiles: `gnubg` (GNU Backgammon's PNG export, any
size it was calibrated for) and `gui` (this program's window). The score, match length,
Crawford and Jacoby are not on a board; give them with `--length`, `--score MINE THEIRS`,
`--crawford`, `--no-jacoby`. Anything unclear is printed as a WARNING.

To add another program, put screenshots in a folder with a `labels.json` mapping each file
to its XGID (position, cube and dice as seen, the player at the bottom on roll), write a
layout JSON (copy `LAYOUTS` in `bgengine/boardread.py`: board rectangle and the boxes of
the dice, cube, bar and trays as fractions of the image) and run:

```powershell
.\.venv\Scripts\python.exe -m bgengine calibrate-board --layout my.json --labels shots --out my.npz
.\.venv\Scripts\python.exe -m bgengine see now.png --profile my.npz
```

### Live advice from another window

```powershell
.\.venv\Scripts\python.exe -m pip install mss
.\.venv\Scripts\python.exe -m bgengine assist --profile gui --window bgengine
```

It reads the pixels of a visible window every second and shows the cube decision (before the
roll) or the best plays (after it) in its own separate window. It never clicks, types or draws
over the other program. Web browsers and backgammon-cash are refused. Use it only in programs
where assistance is allowed. The window must be visible and not covered; Windows only.
`--board X Y W H` gives the board area when it cannot be found by shape.

The older `see IMAGE --calibrate start.png --rect ...` (checkers only, flat generated boards)
still works.

## Train and benchmark

```powershell
.\.venv\Scripts\python.exe tools\train.py --config configs\td_h128.json      # resumes automatically
.\.venv\Scripts\python.exe -m bgengine bench --a models/champion.npz:1 --b heuristic --pairs 500
.\.venv\Scripts\python.exe -m pip install bgsage                               # optional reference engine
.\.venv\Scripts\python.exe -m bgengine bench --a models/champion.npz:0 --b sage:1ply --pairs 2000
.\.venv\Scripts\python.exe tools\error_rate.py --model models/champion.npz --ply 1 --n 1000 --ref 3ply
```

Training writes `models/<run>/latest.npz` every chunk, numbered checkpoints,
and `champion.npz` only when a candidate beats the run's champion with 95%
confidence. Copy a run's champion to `models/champion.npz` only after
benchmarks (see BENCHMARKS.md, leaderboard).

## Local analysis API

`python -m bgengine serve` starts a JSON API on 127.0.0.1:8765 (legal moves,
move analysis, cube decisions, evaluation, format conversion). See
[API.md](API.md).

## Online platforms

Backgammon-Cash.com's Terms of Service prohibit bots, AI and "backgammon
helper applications", forbid even its own analysis tool during live
contests, and offer no API. bgengine therefore has **no** integration with
it, and must not be used during live play there. See
[PLATFORM_POLICY.md](PLATFORM_POLICY.md).

## Documents

* [ARCHITECTURE.md](ARCHITECTURE.md): design, modules, decisions
* [RESEARCH_NOTES.md](RESEARCH_NOTES.md): sources, what was verified, open questions
* [BENCHMARKS.md](BENCHMARKS.md): every measurement with sample sizes and CIs
* [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md): current state and how to resume
* [LICENSES.md](LICENSES.md): dependencies and obligations

Scope: local play, analysis, research and engine-vs-engine testing only. No
integration with online gaming platforms.

## Expert training (2026-12)

See TRAINING.md, BENCHMARKS.md, ROADMAP.md and CHANGELOG.md.
