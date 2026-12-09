# Development status

This file is STATUS and NEXT_STEPS. RESULTS = BENCHMARKS.md. PROGRESS_LOG = CHANGELOG.md.

## CURRENT STATE (2026-12-09) - read this first

2026-12-09: search-depth benchmark (F at 1-ply is level with Open Sage 1-ply and GNU 0-ply), race
network and 34-input contact network both failed the pipeline, TD with the new inputs halted
at 550k/1.5M games, tools/colab_train.py added; champion F unchanged. See STATUS.md and BENCHMARKS.md.

## State as of 2026-12-08, evening

Branch `stage2-dev` (master untouched, no remote, nothing pushed). Commits: d3d8391
baseline, 658985e and 06bbb11 Stage 2, 1ebd001 Stage 3, 7a89ecc baseline tools,
0aba806 results and game review, 386dc8a XGID and editor, 3975c93 first board
recognition, cd16a36/02d53ff pipeline, then dice/cube recognition and `assist`.

Done: Stage 2 rules and saved games; Stage 3 tournaments; strength baseline and one
training round (nothing promoted); analyzer, XGID, board editor, hint arrows, practice
statistics; train-test-promote pipeline; board reading (checkers, dice, cube) from gnubg
exports and our own window, and a read-only live advisor window (`assist`).

Not done: recognition of any third-party program (its screenshots are needed; the
calibration tools exist); scheduled training; tournament error metrics; style opponents.
Strength is unchanged: F is still significantly weaker than gnubg 0-ply and Open Sage 1-ply.

- Engine vs engine: `python -m bgengine run --save games\x.json --match 7` (same command resumes).
- Tournaments: `python -m bgengine compete --b sage@1ply --pairs 1000 --out logs\compete\x.jsonl`.
- Practice statistics: `python -m bgengine stats`. Board images: `python -m bgengine see IMG --profile gnubg`; live: `python -m bgengine assist --profile gui --window bgengine` (needs `pip install mss`).
- Open: gnubg scores a resigned gammon under Jacoby as 2; we score 1.
- Open: search below the root still uses money equity in match play.
- Open: `tools/gui_screenshot.py` leaves a game file the GUI will resume.
- Open: the GUI is tested only by program, not by hand.

- **Current champion: model F** = `models/champion.npz`, promoted 2026-12-08 with
  the owner's approval (SHA256 9B58702D90DF8174EF56A2925F24D5897F4FA0AE451D8886E63784AEC712E37F).
  Unchanged since; hash re-verified 2026-12-08 evening.
- Previous champion: `models/archive/champion_before_F_20261208_002910.npz` and
  `models/archive/champion_20261207_pre_distill.npz` (both SHA256 21E7FEDD10CE8637...).
- Roll back (two commands):
  `Copy-Item models\archive\champion_before_F_20261208_002910.npz models\champion.npz -Force`
  `Set-ItemProperty models\champion.npz IsReadOnly $false`
- External pieces: GNU Backgammon in %LOCALAPPDATA%\Programs\gnubg; wildbg data in
  %USERPROFILE%\Downloads\bgengine-deps\wildbg. Git in C:\Program Files\Git.

### Files
| What | Where |
|---|---|
| Current champion F (active) | models/champion.npz (9B58702D90DF8174...) |
| Previous champion backups | models/archive/*.npz (21E7FEDD10CE8637...) |
| Read-only archive of it | models/archive/champion_20261207_pre_distill.npz |
| Candidate F (read-only) | models/production_candidate/model.npz (9B58702D90DF8174...) |
| F's training run and checkpoints | models/td_finetune_e/ (latest.npz, checkpoints/) |
| A, B, C, D, E | models/distill_h256, multi_h256, multiwb_h256, multiwb_h384, control_h256 (each best.npz, latest.npz, log.jsonl) |
| Datasets | data/expert/sage1, data/expert/multi, data/expert/multi_wb |
| Benchmark records | logs/*.jsonl |

### Known issues, updated
Position ID player order: **resolved**; an asymmetric position gives the same ID
in gnubg 1.08.003 and in posid.py. (Older notes below are out of date on this.)

### Next steps
1. (done) F promoted.
2. Owner: screenshots and capture-library decision for recognition.
3. ROADMAP.md item 2 (race network or richer inputs).

---
_Older notes below (2026-12-05)._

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

* Default model: `models/champion.npz` = `models/td_h256/checkpoints/g010000000.npz` (promoted 2026-12-05,
  +0.0123 ± 0.0039 ppg vs the 4 M h256 model over 300k games). Previous: `models/champion_h256_g4M.npz`.
* Run `models/td_h128` (200-128-5, TD(0) sampled Bellman): **paused at 4.0 M
  games** (promotions shrinking to ~+0.01 ppg per 0.5 M). Resume with
  `tools/train.py --config configs/td_h128.json`.
* Run `models/td_h256` (widened 200-256-5, initialised from the h128 4 M
  champion with `tools/widen.py`, function-preserving): **finished at 10 M games**
  (`configs/td_h256_widened.json`). Gains after 4 M were small (~+0.012 ppg over 6 M games):
  sampled-target TD at this size has largely plateaued.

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

## Next actions (session 1 ended at the usage limit, 2026-12-04 ~15:05)

1. The `td_h256` run may still be running in the background or may have been
   interrupted; check `Get-Process python` and `models/td_h256/log.jsonl`.
   If stopped, resume with `tools/train.py --config configs/td_h256_widened.json`.
2. Compare the h256 run champion vs `models/td_h128/checkpoints/g004000000.npz`
   head-to-head (`bench --a ...:0 --b ...:0 --pairs 5000`) and vs sage:1ply;
   promote to `models/champion.npz` only if significantly better.
3. Exact-Bellman fine-tune (`configs/td_h128_exact.json`, set `init_from` to
   the best model), compare head-to-head.
4. Full cubeful money benchmark, our 1-ply vs sage:1ply; short match series.
5. Re-run `tools/error_rate.py --n 1000 --ref 3ply` for the final model at 0/1-ply.
6. Fill the final strength summary in README/BENCHMARKS.

Done this session after the first status: depth comparison (1-ply > 0-ply,
+0.090 ± 0.044), cube-only test vs Open Sage (no significant difference),
error rates on 1,000 positions, local API, platform policy review.
