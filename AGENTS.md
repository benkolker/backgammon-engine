# Instructions for coding agents

Read DEVELOPMENT_STATUS.md first.

- `models/champion.npz` (model F) changes only with the owner's explicit approval
  and a statistically significant strength gain. Experiments save elsewhere.
- Never delete models, datasets, backups or `snapshots/`.
- Ask before installing software or dependencies, purchases, or touching external accounts.
- No CUDA, no compilers. Python + NumPy + Numba on a 10-core laptop.
- No bots, scraping, assistance or overlays for backgammon-cash.com (PLATFORM_POLICY.md).
- Do not push to GitHub; never force-push.
- Tests: `.\.venv\Scripts\python.exe -m pytest -q`. Report only results you ran.
- Moves come from the engine, never from a language model.
- One stage at a time; the stage order is in ROADMAP.md.
