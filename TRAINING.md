# Training

Teachers: Open Sage (`bgsage`, MPL-2.0), GNU Backgammon (gnubg-cli), wildbg
(nets and rollouts, CC0 repository; needs onnxruntime).

## Reproduce the candidate model

```powershell
.\.venv\Scripts\python.exe tools\expert_data.py --n 1200000 --move-fraction 0.005 --seed 11 --out data\expert\sage1
.\.venv\Scripts\python.exe tools\distill.py --data data\expert\sage1 --init models\archive\champion_20261207_pre_distill.npz --out models\distill_h256 --epochs 40
.\.venv\Scripts\python.exe tools\multi_teacher.py --base data\expert\sage1 --out data\expert\multi --gnubg 200000
.\.venv\Scripts\python.exe tools\merge_datasets.py --out data\expert\multi_wb data\expert\multi data\expert\multi\rollouts
.\.venv\Scripts\python.exe tools\distill.py --data data\expert\multi_wb --init models\distill_h256\best.npz --out models\control_h256 --epochs 40
.\.venv\Scripts\python.exe tools\train.py --config configs\td_finetune_e.json
```

## Judge and promote

`tools\pipeline.py --candidate X` (or `--data D --out models\new` to train first)
runs the three checks; add `--promote`, with the owner's approval, to replace the
champion. It archives the old one and restores it if the new file fails.
`tools\gate.py` is the quick head-to-head only. Also `fresh_error.py`,
`tournament.py`, `gnubg_bench.py`, `cube_error.py`.

Stage 2 (2026-12-08) changed no training code or model. The match equity table
now covers 25 points (`data/met25.npz`, identical to the 15-point one up to 15).

## Colab

`tools\make_colab_bundle.py`, upload the zip to Google Drive, open
`notebooks/colab_training.ipynb`. Modes: distill, difficult, cube, selfplay.
**Not yet run on Colab.** It uses Open Sage as the only teacher, and the
PyTorch path of distill.py has not been executed (no torch on this PC). The GPU
only helps the supervised modes.

## What worked

Distillation (+0.031 ppg), a second distillation round (about +0.013), a short
low-rate self-play fine-tune (+0.006). A larger network did not help.
Adding gnubg and wildbg labels made no clear difference over Sage alone.
The difficult and cube weighting modes were not tried.

## Deeper labels (2026-12-08, no gain)

`tools\run_deep.ps1` relabels the Sage set with 3-ply, adds 300,000 positions from
weak position types, and trains control, 3-ply and 3-ply-plus-weak candidates.
Wall clock on the laptop: about 2 h 15 min (labels about 1 h, extra positions about
40 min, three trainings about 40 min). No candidate beat F (BENCHMARKS.md).
