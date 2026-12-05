"""Benchmark harness: head-to-head matches between players, with duplicate dice.

    python -m bgengine bench --a MODEL[:ply] --b OPPONENT --pairs N [--cubeful] [--workers W]

Players (strings):
    path/to/model.npz[:ply]   our engine (ply 0, 1 or 2; default 0)
    heuristic | random        built-in baselines
    sage[:level]              Open Sage (bgsage) at an eval level: 1ply (static,
                              XG naming), 2ply, 3ply ... (default 1ply)

Each pair plays two games with the same dice sequence, seats swapped, which
removes much of the luck. Results are reported as points per game for A with
a 95% confidence interval computed over pair means. Cubeless by default;
--cubeful enables the doubling cube (money, Jacoby off, no beavers).
Results are appended to logs/benchmarks.jsonl.
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class EnginePlayer:
    def __init__(self, spec, cubeful=False):
        from .engine import Engine
        path, _, ply = spec.partition(":")
        self.engine = Engine(path)
        self.ply = int(ply) if ply else 0
        self.cubeful = cubeful
        self.name = f"{os.path.basename(path)}:{self.ply}ply"

    def choose(self, b, d1, d2):
        return self.engine.best_move(b, d1, d2, ply=self.ply).board

    def double(self, b, cs):
        _, d = self.engine.cube(b, cs, ply=self.ply)
        return d.double

    def take(self, b_doubler, cs):
        _, d = self.engine.cube(b_doubler, cs, ply=self.ply)
        return d.take


class SimplePlayer:
    def __init__(self, kind):
        self.kind = kind
        self.name = kind
        self.rng = np.random.default_rng(0)

    def choose(self, b, d1, d2):
        from .movegen import legal_moves
        from .arena import heuristic_score
        from .rules import game_result
        boards, _ = legal_moves(b, d1, d2)
        if self.kind == "random":
            return boards[self.rng.integers(len(boards))]
        sc = [1000.0 * game_result(x) if game_result(x) else heuristic_score(x) for x in boards]
        return boards[int(np.argmax(sc))]

    def double(self, b, cs):
        return False

    def take(self, b, cs):
        return True


class SagePlayer:
    def __init__(self, spec, cubeful=False):
        import bgsage
        level = spec.partition(":")[2] or "1ply"
        self.a = bgsage.BgBotAnalyzer(eval_level=level, cubeful=cubeful, parallel_threads=1)
        self.name = f"sage:{level}"
        self.cubeful = cubeful

    def choose(self, b, d1, d2):
        r = self.a.checker_play([int(x) for x in b], d1, d2)
        return np.array(r.moves[0].board, dtype=np.int8)

    def _owner(self, cs):
        from .cube import CENTER, ME
        return "centered" if cs.owner == CENTER else ("player" if cs.owner == ME else "opponent")

    def double(self, b, cs):
        r = self.a.cube_action([int(x) for x in b], cube_value=cs.value, cube_owner=self._owner(cs), jacoby=False,
                               beaver=False)
        return bool(r.should_double)

    def take(self, b_doubler, cs):
        r = self.a.cube_action([int(x) for x in b_doubler], cube_value=cs.value, cube_owner=self._owner(cs),
                               jacoby=False, beaver=False)
        return bool(r.should_take)


class NoisyPlayer:
    """Simulated human: Open Sage static (XG "1ply") equities plus Gaussian noise of
    standard deviation `sigma` (equity units), then the best noisy play is chosen.
    Same idea as GNU Backgammon's noisy skill levels. spec 'human:SIGMA'."""
    def __init__(self, spec, cubeful=False):
        import bgsage
        self.sigma = float(spec.partition(":")[2] or 0.04)
        self.a = bgsage.BgBotAnalyzer(eval_level="1ply", cubeful=False, parallel_threads=1, filter_max_moves=999)
        self.rng = np.random.default_rng()
        self.name = f"human:{self.sigma:g}"
        self.last_loss = 0.0

    def choose(self, b, d1, d2):
        ms = self.a.checker_play([int(x) for x in b], d1, d2).moves
        eq = np.array([m.equity for m in ms])
        i = int(np.argmax(eq + self.rng.normal(0, self.sigma, len(eq))))
        self.last_loss = float(eq.max() - eq[i])
        return np.array(ms[i].board, dtype=np.int8)


class HybridPlayer:
    """Checker play from one player, cube decisions from another:
    spec 'CHECKER@CUBE', e.g. 'models/champion.npz:0@sage:1ply'."""

    def __init__(self, spec, cubeful):
        a, b = spec.split("@", 1)
        self.checker, self.cuber = make_player(a, cubeful), make_player(b, cubeful)
        self.name = f"{self.checker.name}+cube({self.cuber.name})"

    def choose(self, b, d1, d2):
        return self.checker.choose(b, d1, d2)

    def double(self, b, cs):
        return self.cuber.double(b, cs)

    def take(self, b, cs):
        return self.cuber.take(b, cs)


def make_player(spec, cubeful):
    if "@" in spec:
        return HybridPlayer(spec, cubeful)
    if spec in ("heuristic", "random"):
        return SimplePlayer(spec)
    if spec.startswith("human"):
        return NoisyPlayer(spec, cubeful)
    if spec.startswith("sage"):
        return SagePlayer(spec, cubeful)
    return EnginePlayer(spec, cubeful)


def play_one(pa, pb, dice, a_first, cubeful):
    """Returns points for A."""
    from .board import start_position, flip
    from .cube import CubeState, CENTER, ME, OPP
    from .rules import game_result
    b = start_position()
    players = (pa, pb)
    turn = 0 if a_first else 1
    cube, owner = 1, None
    t = 0
    first = True
    while t < len(dice):
        me = players[turn]
        if cubeful and not first and (owner is None or owner == turn) and cube < 64:
            cs = CubeState(value=cube, owner=CENTER if owner is None else ME)
            if me.double(b, cs):
                if players[1 - turn].take(b, cs):
                    cube *= 2
                    owner = 1 - turn
                else:
                    return cube if turn == 0 else -cube
        first = False
        d1, d2 = dice[t]
        t += 1
        nb = me.choose(b, int(d1), int(d2))
        r = game_result(nb)
        if r:
            pts = r * cube
            return pts if turn == 0 else -pts
        b = flip(nb)
        turn = 1 - turn
    return 0


_PA = _PB = None
_CUBEFUL = False


def _init(a, b, cubeful):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    global _PA, _PB, _CUBEFUL
    _PA, _PB, _CUBEFUL = make_player(a, cubeful), make_player(b, cubeful), cubeful


def _pair(seed):
    rng = np.random.default_rng(seed)
    dice = rng.integers(1, 7, size=(1500, 2))
    while dice[0, 0] == dice[0, 1]:
        dice[0, 1] = rng.integers(1, 7)
    return (play_one(_PA, _PB, dice, True, _CUBEFUL), play_one(_PA, _PB, dice, False, _CUBEFUL))


def run(a, b, pairs, seed=0, workers=None, cubeful=False):
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=pairs).tolist()
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    t = time.time()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    with Pool(workers, initializer=_init, initargs=(a, b, cubeful)) as pool:
        res = np.array(pool.map(_pair, seeds, chunksize=max(1, pairs // (workers * 8))), dtype=float)
    dt = time.time() - t
    pm = res.mean(axis=1)
    n = len(pm)
    se = pm.std(ddof=1) / math.sqrt(n)
    out = {"a": a, "b": b, "pairs": n, "games": 2 * n, "cubeful": cubeful,
           "ppg": float(pm.mean()), "ci95": float(1.96 * se),
           "win_rate": float((res > 0).mean()), "seconds": round(dt, 1), "seed": seed,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "benchmarks.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bgengine bench")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--cubeful", action="store_true")
    args = ap.parse_args(argv)
    r = run(args.a, args.b, args.pairs, args.seed, args.workers, args.cubeful)
    print(f"{r['a']} vs {r['b']}: {r['ppg']:+.4f} ppg ± {r['ci95']:.4f} (95% CI), "
          f"win {100*r['win_rate']:.1f}%, {r['games']} games, {'cubeful' if r['cubeful'] else 'cubeless'}, "
          f"{r['seconds']} s")


if __name__ == "__main__":
    main()
