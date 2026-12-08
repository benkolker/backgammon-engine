# Changelog / progress log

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
