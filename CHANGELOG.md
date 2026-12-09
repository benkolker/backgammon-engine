# Changelog / progress log

## 2026-12-08, Stage 3 onwards
- Board reading with dice, cube and bar/tray checks from labelled screenshots (`boardread.py`, profiles `gnubg`, `gui`); `calibrate-board`; `see --profile`.
- `assist`: read-only live window reading with advice in a separate window (needs `mss`); browsers and backgammon-cash refused.
- `tools/board_dataset.py`: labelled gnubg-export and GUI-screenshot sets with accuracy per category.
- `tools/pipeline.py`: train, three checks, promotion with backup and restore; `gate.py` no longer promotes.
- `compete`: resumable duplicate-dice tournaments against gnubg and Open Sage.
- GUI analyzer takes dice, score, cube and Crawford; hint draws arrows; position editor.
- `stats` (and a GUI button): checker and cube error from saved games, judged by the champion.
- XGID import and export; `--pos` XGIDs also set cube, score and dice.
- `see`: checker positions from a PNG screenshot of a flat board (generated boards only so far).
- Training round with 3-ply labels: no candidate stronger than F, none promoted.
- Fixed: recognition calibration failed when a checker colour was close to the board colour.

## 2026-12-08, Stage 2
- Jacoby is on by default for money games in the terminal, GUI and `run` (`--no-jacoby` / checkbox).
- Players can resign in the terminal (x) and GUI (button); the engine accepts only offers it cannot beat.
- `run` saves per game and on pause: 25-point match 29.3 s to 1.5 s.
- Fixed: resignation under Jacoby with an unturned cube now scores 1 (gnubg 1.08.003 scores a resigned gammon 2; deliberate difference).
- Fixed: matches of 16-25 points crashed (match equity table now 25 points); longer ones are rejected.
- Fixed: impossible dice, positions, scores and cube values are rejected.
- Fixed: Jacoby cube equity; money checker play under Jacoby is now cubeful.
- Fixed: GUI and terminal hints now use the same score and cube context as the engine's own moves.
- Added: tie-break by money equity, resignation of dead-lost races, beavers.
- Added: saved resumable sessions (session.py), `run` command, `play --save`, GUI autosave and resume, AGENTS.md.

## 2026-12-08
- **Promoted model F to champion** (models/champion.npz, SHA256 9B58702D90DF8174...). Previous champion backed up in models/archive/. A first promotion attempt stopped on a script naming bug and restored the old champion before the successful run.

## 2026-12-07 to 12-08
- Fixed: Visual C++ runtime missing after a restart (engine could not start).
- Fixed: match cube used money take points and credited dead redoubles; now recursive score-based take points.
- Fixed: money double decision ignored the effect of a beaver.
- Verified: gnubg Position ID player order (regression test added).
- Added: Open Sage, GNU Backgammon and wildbg teachers; expert dataset tools; distillation trainer; gate, tournament, benchmark and speed tools; Colab notebook.
- Fixed during integration: wildbg encoder misread the opponent's bar.
- Trained challengers A-F; candidate F in models/production_candidate (not promoted).
- Faster 1-ply search through incremental first-layer evaluation.
- Installed: GNU Backgammon 1.08.003, VC++ runtime, onnxruntime; downloaded wildbg training data.
