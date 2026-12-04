# Development status

_Last updated: 2026-12-04 (session 1)_

## Resume after a context reset: read this first

```powershell
cd C:\Users\ben\backgammon-engine
.\.venv\Scripts\python.exe -m pytest -q                       # all tests should pass
Get-Content models\td_h128\log.jsonl -Tail 5                  # training progress
Get-Content logs\benchmarks.jsonl; Get-Content logs\error_rates.jsonl
git log --oneline | Select-Object -First 10
```

Training resumes automatically from `models/<run>/latest.npz`:

```powershell
.\.venv\Scripts\python.exe tools\train.py --config configs\td_h128.json
```

Only one training process should run at a time (it uses 10 threads). Check
with `Get-Process python` before starting one.

## Stage summary

| Stage | State |
|---|---|
| 1 Environment and research | done (RESEARCH_NOTES.md; gnu.org unreachable, see known issues) |
| 2 Rules engine | done; 52 movegen tests + 0 mismatches vs Open Sage on 20,000 positions |
| 3 Baseline engine | done (heuristic and random baselines, CLI) |
| 4 Neural evaluator + TD | done; main run `models/td_h128` in progress |
| 5 Search, cube, race/bearoff | done (0/1/2-ply, rollouts, Janowski cube, MET, bearoff DBs) |
| 6 Strength optimisation | in progress (see BENCHMARKS.md) |
| 7 Application | done (CLI, terminal play, tkinter GUI, Position ID import/export) |
| 8 Final validation | partly done (see below) |

## Current model

* Default model: `models/champion.npz` = `models/td_h128/checkpoints/g004000000.npz`.
* Run `models/td_h128` (200-128-5, TD(0) sampled Bellman): **paused at 4.0 M
  games** (promotions shrinking to ~+0.01 ppg per 0.5 M). Resume with
  `tools/train.py --config configs/td_h128.json`.
* Run `models/td_h256` (widened 200-256-5, initialised from the h128 4 M
  champion with `tools/widen.py`, function-preserving): **running**, 4 M games
  planned (`configs/td_h256_widened.json`).

## Platform integration

Backgammon-Cash.com: reviewed 2026-12-04, integration **not permitted** (ToS
bans bots, AI, helper applications; no API). Nothing platform-specific is
built. See PLATFORM_POLICY.md. Local API: API.md.

## Known issues / open items

1. **gnubg Position ID player order unverified**: start position round-trips and
   matches gnubg's `4HPwATDgc/ABMA`, but asymmetric positions may import
   mirrored if our guess of the order is wrong. gnu.org timed out all session.
   Fix: compare with any position ID exported by gnubg; flip `SWAP_ORDER` in
   `posid.py` if needed.
2. Match play cube decisions are an approximation (see ARCHITECTURE.md).
3. Cube efficiency values are heuristic, not fitted.
4. Rollouts are cubeless with 0-ply players.
5. Explanations are feature descriptions, not causal reasons (labelled as such).
6. GUI not tested at high-DPI scaling >150%; window may be large.
7. `tools/error_rate.py` results logged before 13:36 on 2026-12-04 refer to a
   `champion.npz` that changed during the measurement; superseded by later
   runs on numbered checkpoints.

## Next actions

1. When the main run finishes: benchmark checkpoints (vs heuristic, vs
   Open Sage static, error rate vs Open Sage 3-ply), update leaderboard,
   copy the best to `models/champion.npz`.
2. Exact-Bellman fine-tuning experiment from the best checkpoint
   (`configs/td_h128_exact.json`), compare head-to-head.
3. Architecture comparison: wider (256) network with the same game budget.
4. Search-depth comparison: 0-ply vs 1-ply vs 2-ply head-to-head.
5. Cubeful money benchmark vs Open Sage; short match series.
