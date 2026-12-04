# Research notes

Status legend: **[verified]** read in the primary source this session;
**[secondary]** from a search-result summary or a page we could only partly
read; **[recalled]** from background knowledge, not re-checked this session;
**[ours]** measured in this repository.

## Hardware constraint that drives everything [ours]

Intel i7-1355U laptop (2 performance + 8 efficiency cores, 12 threads), 16 GB
RAM, Intel Iris Xe integrated graphics (no CUDA), no C/C++/Rust compiler,
Python 3.12. Any approach whose published recipe needs a discrete GPU for
days is out of reach; the engine must train and run well on CPU.

## PureTD (Strehl, arXiv:2608.15146, v1 Aug 2026, v4 Nov 2026)

* [secondary, HTML of the paper partly read] Cubeless net: 196 inputs (per-point
  truncated-unary encoding from the side to move), 4 hidden ReLU layers
  [512, 512, 256, 256], ~562k params, 5 sigmoid outputs. Cubeful variant: 200
  inputs (+4 cube features), one linear equity output.
* Training: rounds of 1,000 self-play games then one Adam epoch; sampled-Bellman
  targets first, then exact-Bellman (average over the 21 rolls). λ = 0.
* Throughput reported on a Zen 5 CPU + consumer GPU: ~3,800-4,000 games/s
  (sampled), 750-880 games/s (exact). From-scratch cubeful cost ~250 M games,
  "about 70 wall-clock hours".
* Self-reported results (95% CIs, 10^6-10^7 games): cubeful PureTD (no search)
  beats gnubg 0-ply by +85 mEq/game and gnubg 1-ply by +27, loses to gnubg
  2-ply by 21; beats Open Sage at its static level by +24. These are the
  authors' numbers in the authors' harness; **we could not reproduce them**
  (see below).
* Code/weights stated as MIT-licensed at github.com/alexstrehl/puretd; we did not
  open the repository and used none of it.

**Suitability here.** Our measured CPU-only throughput for a 200x128 network
is ~600-1,000 self-play games/s with 10-12 threads. A [512,512,256,256] net
costs roughly 40x more per evaluation, i.e. ~20 games/s: 250 M games would take
~140 days. PureTD's *method* (TD(0), sampled Bellman targets, no search) is
what we use; its *scale* is not reproducible on this machine.

## TD-Gammon and TD(λ) [recalled]

Tesauro (1992, 1995): a single-hidden-layer network (40-160 hidden units)
trained by TD(λ) self-play reached strong human level; later versions added
2-ply/3-ply search. Plateaus after ~1.5 M games were reported for small nets.
We use TD(0) (λ = 0): with afterstate-style bootstrapping and many games it is
simpler, parallelises lock-free, and PureTD reports λ = 0 works well at scale.
Hogwild-style lock-free parallel SGD (Recht et al., 2011) [recalled] is used to
train with all cores.

## Sampled vs exact Bellman targets

* Sampled: target = value after the best play for the one roll actually thrown.
  Cost: one move generation + N evaluations per move. **Implemented** (`td.py`).
* Exact: target = average over all 21 rolls of the best play's value. ~21x
  the evaluation cost per position; lower-variance targets. PureTD uses it in
  a second phase. **Not yet implemented** as a training mode; the 1-ply search
  (`search.onroll1`) computes exactly this quantity and could supply targets
  (see DEVELOPMENT_STATUS.md next actions).

## GNU Backgammon [recalled; gnu.org was unreachable from this machine during the session]

Neural nets (contact, crashed, race) with ~250 inputs including hand-crafted
features, n-ply search with move filters, one- and two-sided bearoff
databases, Janowski-style cube handling generalised to match play, Kazaross-XG2
MET. GPL-3.0: we copy nothing. Its ply naming (0-ply = static) is used here.
Position ID format: implemented from memory of the documented algorithm; the
starting-position ID `4HPwATDgc/ABMA` round-trips in tests; **the order of the
two players in the bit string is unverified** (could not reach the manual).

## Open Sage (bgsage, PyPI) [secondary + ours]

MPL-2.0 covering code, weights and bearoff data. pip-installable Windows wheel;
Python API (`BgBotAnalyzer.checker_play`, `cube_action`, `possible_moves`).
Claims rough parity with eXtreme Gammon (author's test, sample size not seen).
Uses XG-style ply naming: its "1ply" is the static evaluation (= gnubg/our
0-ply). Same 26-element board layout as ours (verified by agreement of move
generation on 20,000 positions). **We use it only as an external benchmark
opponent and reference evaluator.**

## wildbg [secondary]

Rust, Apache-2.0 OR MIT, alpha. HTTP API via `cargo run` or Docker. Not usable
here without a Rust toolchain or Docker; not benchmarked.

## eXtreme Gammon [recalled]

Proprietary; neural nets + search + rollouts; widely regarded as among the
strongest. No technical details used. Its PR (Performance Rating) = mean
equity error per unforced decision x 500 relative to XG's own analysis.

## Expectiminimax, filters, rollouts [recalled + ours]

Backgammon search = chance nodes over 21 rolls with max over plays. Branching
(~21 x ~20 per ply) makes >2 ply expensive; standard practice is move filters
(prune to the best K plays at lower ply). Implemented: 0/1/2-ply with a K-best
filter. Rollouts: Monte Carlo play-outs with a fixed policy; variance reduced by
stratifying the first roll over the 36 combinations. Implemented (cubeless).

## Bearoff databases [ours]

One-sided (all 54,264 positions of <= 15 checkers on 6 points): distribution of
rolls to finish, minimising expected rolls; plus rolls-to-first-checker-off for
gammon estimates. Two-sided exact (<= 6 checkers per side, 853,776 pairs):
cubeless win probability by full expectimax. One-sided vs exact differ by
< 3% win probability on random test positions (test `test_bearoff.py`).

## Match equity tables

Published tables (Woolsey, Kazaross-XG2, Rockwell-Kazaross) are compiled data;
the gnubg-shipped files are GPL. We **generate** our own MET with a documented
random-walk cube model (`met.py`). Sample entries vs commonly quoted published
values [recalled]: 2a-3a ours 59.7% (published ~60%), 2a-4a 67.4% (~67-68%),
3a-4a 57.6% (~57.5%), Crawford 1a-2a 69.5% (~68.5-69%). Good enough for cube
decisions; not authoritative.

## Cubeful vs cubeless evaluation

* Janowski (1993) cube efficiency model: implemented for money play; extended
  approximately to match play in MWC space.
* Direct cubeful prediction (PureTD cubeful net, gnubg/XG cubeful n-ply): would
  need a cube-aware network and training; **not implemented**. PureTD reports
  its learned cube beating a Janowski baseline by +14.6 mEq/game (one heuristic
  baseline, authors' harness).

## Measuring strength: PR and mEMG

PR/error-rate figures depend on the reference engine and its settings. An
engine stronger than the reference is penalised where it is right; engines of
the same family as the reference look artificially good (we see this: Open
Sage's own static player scores 2.1 mppd against Open Sage 2-ply, ours ~14).
Head-to-head equity with duplicate dice over many games is the primary metric
here; error rates are a secondary diagnostic.

## Unresolved questions

1. Exact gnubg Position ID player order (manual unreachable).
2. Whether a 2-hidden-layer CPU-sized network would beat a wider single layer
   at equal training time on this machine.
3. How much exact-Bellman (1-ply) targets would add after sampled training.
4. Calibration of cube efficiency x and of the MET model's gammon rate.
