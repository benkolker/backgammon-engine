"""Duplicate-dice tournaments between engines, resumable, with confidence intervals.

Players: a checkpoint path or "champion" (add @0/@1/@2 for the search depth),
"gnubg@N", "sage@1ply|2ply|3ply", "random", "heuristic".

Pair i is two games (or two matches) on the same dice with the seats swapped;
intervals are computed over pairs. Each finished pair is appended to a JSONL file
whose first line records the settings and model hashes, so an interrupted run
continues where it stopped. Many games are advanced side by side, so a player
that is slow to start (gnubg) can answer many decisions in one call.
"""
import hashlib
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from .cube import CENTER, ME, OPP
from .game import Game, MatchState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ players
class Local:
    def __init__(self, path, ply):
        from .bot import Bot
        from .engine import Engine
        fast = str(ply).endswith("f")          # "2f": 2-ply on the 5 best plays within 0.12, 3 replies deep
        ply = int(str(ply).rstrip("f"))
        self.bot = Bot(Engine(path, prune_k=3 if fast else 4), ply=ply, cube_ply=min(ply, 1),
                       keep=5 if fast else 8, margin=0.12 if fast else 0.20)

    def moves(self, games):
        return [self.bot.choose(g).board for g in games]

    def doubles(self, games):
        return [bool(self.bot.wants_to_double(g)[0]) for g in games]

    def answers(self, games):
        return [self.bot.respond(g) for g in games]


class Baseline:
    """Random or heuristic checker play; never doubles, always takes."""
    def __init__(self, name):
        from .benchmark import make_player
        self.p = make_player(name, False)

    def moves(self, games):
        return [self.p.choose(g.board, *g.dice) for g in games]

    def doubles(self, games):
        return [False] * len(games)

    def answers(self, games):
        return ["take"] * len(games)


def _context(g):
    """Score and cube from the view of the player on roll."""
    cs = g.cube_state(g.turn)
    return dict(away1=cs.my_away, away2=cs.opp_away, is_crawford=cs.crawford, cube_value=cs.value,
                cube_owner={CENTER: "centered", ME: "player", OPP: "opponent"}[cs.owner], jacoby=cs.jacoby)


def _board(g):
    return [int(x) for x in g.board]


class Sage:
    def __init__(self, level, cubeful):
        import bgsage
        self.a = bgsage.BgBotAnalyzer(eval_level=level, cubeful=cubeful, parallel_threads=1)

    def moves(self, games):
        return [np.array(self.a.checker_play(_board(g), *g.dice, beaver=False, **_context(g)).moves[0].board,
                         np.int8) for g in games]

    def doubles(self, games):
        return [bool(self.a.cube_action(_board(g), beaver=False, **_context(g)).should_double) for g in games]

    def answers(self, games):
        return ["take" if self.a.cube_action(_board(g), beaver=False, **_context(g)).should_take else "drop"
                for g in games]


class GnubgPlayer:
    def __init__(self, plies):
        from .gnubg import Gnubg
        self.g = Gnubg(plies, workers=1)

    @staticmethod
    def _query(g):
        return dict(_context(g), board=_board(g))

    def moves(self, games):
        ranked = self.g.rank([(self._query(g), *g.dice) for g in games], keep=1)
        if not all(ranked):
            raise RuntimeError("gnubg returned no move for a position with a choice")
        return [r[0][0] for r in ranked]

    def doubles(self, games):
        return [r.get("should_double", False) for r in self.g.evaluate([self._query(g) for g in games])]

    def answers(self, games):
        out = []
        for r in self.g.evaluate([self._query(g) for g in games]):
            out.append("take" if r.get("should_take", True) else "drop")
        return out


def resolve(spec):
    """(kind, argument, level) for a player spec; checks that files exist."""
    name, _, level = spec.partition("@")
    if name == "gnubg":
        return "gnubg", None, int(level or 0)
    if name == "sage":
        return "sage", None, level or "1ply"
    if name in ("random", "heuristic"):
        return "baseline", name, None
    path = os.path.join(ROOT, "models", "champion.npz") if name == "champion" else name
    if not os.path.exists(path):
        raise ValueError(f"unknown player or missing model file: {spec}")
    return "local", os.path.abspath(path), level or "0"


def make(spec, cubeful=True):
    kind, arg, level = resolve(spec)
    if kind == "local":
        return Local(arg, level)
    if kind == "sage":
        return Sage(level, cubeful)
    if kind == "gnubg":
        return GnubgPlayer(level)
    return Baseline(arg)


# ------------------------------------------------------------------ playing
class _Table:
    """One side of a pair: a game, or all the games of a match."""
    def __init__(self, cfg, pair, seat_a):
        self.cfg, self.pair, self.a = cfg, pair, seat_a
        self.match = MatchState(length=cfg["length"], jacoby=cfg["jacoby"] and cfg["cube"], beavers=False)
        self.games = []             # [A won, kind, points]
        self.count = {"doubles_a": 0, "doubles_b": 0, "drops_a": 0, "drops_b": 0}
        self.done = False
        self._new_game()

    def _new_game(self):
        self.g = Game(self.match, seed=f"{self.cfg['seed']}:{self.pair}:{len(self.games)}")
        self.asked = False

    def side(self, p):
        return "a" if p == self.a else "b"

    def advance(self):
        """Do everything that needs no decision. Returns (player side, question) or None when done."""
        while True:
            g = self.g
            if g.winner is not None:
                self.games.append([int(g.winner == self.a), g.result_kind, g.points])
                if not self.match.length or self.match.over:
                    self.done = True
                    return None
                self._new_game()
                continue
            if g.pending_double:
                return self.side(1 - g.turn), "answers"
            if g.dice is None:
                if self.cfg["cube"] and not self.asked and g.may_double() and not self._dead_cube():
                    return self.side(g.turn), "doubles"
                g.roll()
                self.asked = False
                continue
            boards, _ = g.legal()
            if len(boards) == 1:
                g.play(boards[0])
                continue
            return self.side(g.turn), "moves"

    def _dead_cube(self):
        return bool(self.match.length) and self.g.cube_value >= self.match.away(self.g.turn)

    def apply(self, question, answer):
        g = self.g
        if question == "moves":
            g.play(answer)
        elif question == "doubles":
            self.asked = True
            if answer:
                self.count["doubles_" + self.side(g.turn)] += 1
                g.double()
        else:
            if answer == "drop":
                self.count["drops_" + self.side(1 - g.turn)] += 1
            getattr(g, answer)()

    def result(self):
        if self.match.length:
            a_won = int(self.match.score[self.a] >= self.match.length)
        else:
            a_won = self.games[0][0]
        net = sum(pts if won else -pts for won, _, pts in self.games)
        return dict(a_won=a_won, net=net, games=self.games, **self.count)


def play_pairs(players, cfg, pairs):
    """players = {"a": ..., "b": ...}. Returns one record per pair."""
    tables = [_Table(cfg, i, seat) for i in pairs for seat in (0, 1)]
    while True:
        asks = {}
        for t in tables:
            if not t.done:
                q = t.advance()
                if q:
                    asks.setdefault(q, []).append(t)
        if not asks:
            break
        for (side, question), group in asks.items():
            for t, answer in zip(group, getattr(players[side], question)([t.g for t in group])):
                t.apply(question, answer)
    return [{"pair": i, "legs": [tables[2 * k].result(), tables[2 * k + 1].result()]}
            for k, i in enumerate(pairs)]


_PLAYERS = {}


def _worker(job):
    cfg, pairs = job
    for side in "ab":
        key = (cfg[side]["spec"], cfg["cube"])
        if key not in _PLAYERS:
            _PLAYERS[key] = make(*key)
    return play_pairs({s: _PLAYERS[cfg[s]["spec"], cfg["cube"]] for s in "ab"}, cfg, pairs)


# ------------------------------------------------------------------ runs and summaries
def _identity(spec):
    kind, arg, level = resolve(spec)
    info = {"spec": spec, "kind": kind, "level": level}
    if kind == "local":
        with open(arg, "rb") as f:
            info["sha256"] = hashlib.sha256(f.read()).hexdigest().upper()
    return info


def load(path):
    """(config, {pair: record}). A half-written last line is ignored."""
    cfg, done = None, {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "config" in r:
                    cfg = r["config"]
                else:
                    done[r["pair"]] = r
    return cfg, done


def run(path, a, b, pairs, length=0, cube=True, jacoby=True, seed=1, workers=8, chunk=None, progress=None):
    cfg = {"a": _identity(a), "b": _identity(b), "length": length, "cube": bool(cube or length),
           "jacoby": bool(jacoby and cube and not length), "seed": seed}
    old, done = load(path)
    if old is not None and old != cfg:
        raise ValueError(f"{path} belongs to a different tournament (settings or model files differ)")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    todo = [i for i in range(pairs) if i not in done]
    chunk = chunk or max(1, min(100, -(-len(todo) // max(1, workers))))   # big chunks batch gnubg calls
    jobs = [(cfg, todo[i:i + chunk]) for i in range(0, len(todo), chunk)]
    os.environ["NUMBA_NUM_THREADS"] = "1"       # read by the worker processes
    with open(path, "a+", encoding="utf-8") as f:
        if old is None:
            f.write(json.dumps({"config": cfg, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        elif f.tell():
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                f.write("\n")
        pool = Pool(workers) if workers > 1 and jobs else None
        try:
            for records in (pool.imap_unordered(_worker, jobs) if pool else map(_worker, jobs)):
                for r in records:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
                    done[r["pair"]] = r
                f.flush()
                if progress:
                    progress(len(done), pairs)
        finally:
            if pool:
                pool.terminate()
    return summarize(cfg, [done[i] for i in sorted(done) if i < pairs])


def summarize(cfg, records):
    n = len(records)
    legs = [leg for r in records for leg in r["legs"]]
    games = [g for leg in legs for g in leg["games"]]
    money = not cfg["length"]
    if money:
        x = np.array([sum(leg["net"] for leg in r["legs"]) / 2 for r in records], float)
        null = 0.0
    else:
        x = np.array([sum(leg["a_won"] for leg in r["legs"]) / 2 for r in records], float)
        null = 0.5
    mean = float(x.mean())
    ci = 1.96 * float(x.std(ddof=1)) / math.sqrt(n) if n > 1 else float("inf")
    out = {"a": cfg["a"]["spec"], "b": cfg["b"]["spec"], "length": cfg["length"], "cube": cfg["cube"],
           "jacoby": cfg["jacoby"], "seed": cfg["seed"], "pairs": n, "games": len(games),
           "metric": "a_points_per_game" if money else "a_match_win_rate",
           "value": round(mean, 4), "ci95": round(ci, 4), "significant": bool(abs(mean - null) > ci)}
    for side, won in (("a", 1), ("b", 0)):
        mine = [g for g in games if g[0] == won]
        out[side + "_game_win_rate"] = round(len(mine) / len(games), 4)
        out[side + "_gammon_rate"] = round(sum(g[1] == 2 for g in mine) / len(games), 4)
        out[side + "_backgammon_rate"] = round(sum(g[1] == 3 for g in mine) / len(games), 4)
        out[side + "_doubles"] = sum(leg["doubles_" + side] for leg in legs)
        out[side + "_drops"] = sum(leg["drops_" + side] for leg in legs)
    return out

