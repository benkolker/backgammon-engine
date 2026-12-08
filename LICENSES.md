# Licenses and third-party material

bgengine's own code, data files and model weights were written or generated
in this repository from scratch. No third-party source code, weights,
match-equity tables or bearoff databases have been copied into it.

## Runtime dependencies (installed from PyPI into `.venv`, not vendored)

| Package | Version tested | License | Used for | Obligations |
|---|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause | arrays | keep notice if redistributed |
| numba | 0.68.1 | BSD-2-Clause | JIT compilation of hot loops | keep notice if redistributed |
| llvmlite (numba dep.) | matching | BSD-2-Clause (+ LLVM Apache-2.0 w/ exceptions) | numba backend | keep notices |
| scipy | latest | BSD-3-Clause | BLAS bindings required by numba's `np.dot` | keep notice |
| tkinter / Tcl/Tk | bundled with CPython 3.12 | PSF / Tcl license (BSD-style) | GUI | none beyond notices |
| pytest | 9.x | MIT | tests only | none (dev only) |

## Optional benchmark/reference dependency

| Package | Version | License | Use |
|---|---|---|---|
| bgsage (Open Sage) | 2.2.20261202 | MPL-2.0 (covers its code, weights in `models/` and bearoff data) | External reference opponent in `bgengine/benchmark.py` and cross-check of legal move generation in `tools/crosscheck_bgsage.py` |

We only *call* bgsage through its public Python API at runtime. MPL-2.0 is a
file-level copyleft: it imposes obligations only if bgsage's files are
modified or redistributed. We do neither; bgsage is installed by the user
with `pip install bgsage` and is not required for play, analysis or training.

## Engines and works consulted but not used

| Work | License | How it was used |
|---|---|---|
| GNU Backgammon | GPL-3.0-or-later | Not installed or copied. Its documentation's naming conventions (0-ply/1-ply/2-ply, Position ID format) were followed. Its match equity tables and weights were **not** used: we generate our own MET (`bgengine/met.py`). Position ID format is an interoperability format, implemented from its description. |
| PureTD (A. Strehl, arXiv:2608.15146) | Paper CC BY 4.0; code stated as MIT at github.com/alexstrehl/puretd (repository not opened) | Ideas only (TD(0) with sampled Bellman targets, 196-unit encoding similar to Tesauro's). No code or weights used. |
| wildbg (C. Wenderdel) | Apache-2.0 OR MIT | Not used (needs Rust toolchain, not available here). |
| eXtreme Gammon | Proprietary | Not used. Only public descriptions mentioned. |
| Tesauro's TD-Gammon papers | papers | Input-encoding idea (truncated unary counts per point). |
| Janowski, "Take-points in money games" (1993) | paper | Cubeful equity model, implemented from the formulas. |

If you redistribute bgengine, include this file and the BSD notices of
numpy/numba/llvmlite/scipy.

## Added 2026-12-07

| Item | License | Use |
|---|---|---|
| GNU Backgammon 1.08.003 | GPL-3.0-or-later | installed separately, run as an external program for labels and benchmarks (supersedes "not installed" above) |
| wildbg training data and nets | CC0-1.0 | training data and teacher (supersedes "not used" above) |
| wildbg input layout | MIT or Apache-2.0 | reimplemented in bgengine/wildbg.py |
| onnxruntime 1.32.0 | MIT | runs wildbg's nets |
| bgsage outputs | MPL-2.0 engine | now also used to label training positions |
