"""Expert-labelled positions: teacher adapters, dataset format, checks, splits.

Dataset = one .npz per split. All boards are 26-int8 from the side on roll.

  board (n,26)  game (n,)  dice (n,2)
  away1, away2, crawford, cube_value, cube_owner (0 centred, 1 on roll)
  probs (n,5)   win, win g, win bg, lose g, lose bg (teacher)
  equity (n,)   cubeless money equity implied by probs
  eq_nd, eq_dt, eq_dp, should_double, should_take   teacher cube action
  mwc (n,)      cubeless match-winning chance from our MET (nan for money)
  disagreement  |teacher equity - student equity|
  cand_row, cand_board, cand_probs, cand_equity     ranked legal plays for the
                subset of rows where they were collected (rank order = file order)
  gap (n,)      teacher's best minus second-best play (nan if not collected);
                small gap = hard checker decision
  meta          JSON: teacher identity, settings, seed

Teachers give no confidence figure for static evaluations, so none is stored.
"""
import json
import os

import numpy as np

from .board import start_position, flip
from .movegen import legal_moves
from .nn import equity
from .rules import game_result

SCORES = [(0, 0)] * 6 + [(5, 5), (3, 5), (5, 3), (2, 4), (4, 2), (7, 7), (2, 2), (3, 3), (7, 4), (4, 7)]
SPLITS = ("train", "val", "test")


def _vec(p):
    return [p.win, p.gammon_win, p.backgammon_win, p.gammon_loss, p.backgammon_loss]


class SageTeacher:
    """Open Sage (MPL-2.0), called through its public API. Levels use XG naming."""

    def __init__(self, level="1ply"):
        import bgsage
        self.sg, self.level = bgsage, level
        self.name = f"bgsage {getattr(bgsage, '__version__', '')} {level}".replace("  ", " ")
        self._moves = bgsage.BgBotAnalyzer(eval_level=level, cubeful=False)

    def evaluate(self, queries):
        out = [None] * len(queries)
        for match in (False, True):  # money and match cannot share a batch
            ids = [i for i, q in enumerate(queries) if bool(q["away1"]) == match]
            if not ids:
                continue
            res = self.sg.batch_evaluate([queries[i] for i in ids], eval_level=self.level,
                                         jacoby=False, beaver=False)
            for i, r in zip(ids, res):
                out[i] = (_vec(r.probs), r.equity_nd, r.equity_dt, r.equity_dp,
                          r.should_double, r.should_take)
        return out

    def rank(self, b, d1, d2):
        r = self._moves.checker_play([int(x) for x in b], d1, d2)
        return [(np.array(m.board, np.int8), _vec(m.probs), m.cubeless_equity) for m in r.moves]


class GnubgTeacher(SageTeacher):
    """GNU Backgammon, if the user has installed it (set GNUBG_CLI). Uses the
    adapter shipped with bgsage. NOT TESTED here: gnubg was not installed.
    That adapter supports money cube actions only."""

    def __init__(self, level="1ply"):
        import bgsage.gnubg as g
        exe = g.resolve_gnubg_cli()  # raises with instructions if missing
        self.level, self.name = level, f"{g.gnubg_version(exe)} {level}"
        self._moves = g.GnuBgAnalyzer(eval_level=level)

    def evaluate(self, queries):
        out = []
        for q in queries:
            if q["away1"]:
                raise ValueError("gnubg teacher: money positions only (use --money-only)")
            r = self._moves.cube_action(q["board"], q["cube_value"], q["cube_owner"],
                                        jacoby=False, beaver=False)
            out.append((_vec(r.probs), r.equity_nd, r.equity_dt, r.equity_dp,
                        r.should_double, r.should_take))
        return out


TEACHERS = {"sage": SageTeacher, "gnubg": GnubgTeacher}


def sample_positions(engine, n, seed=0, explore=0.12, side_prob=0.6):
    """Positions from the student's own games (0-ply, with some random second and
    third choices for variety), plus random non-chosen afterstates, which are
    what search actually has to evaluate. Returns (boards, game ids, dice)."""
    rng = np.random.default_rng(seed)
    seen, boards, games, dice = set(), [], [], []
    b, game = start_position(), 0

    def add(x):
        key = x.tobytes()
        if key not in seen and len(boards) < n:
            seen.add(key)
            boards.append(x.copy())
            games.append(game)
            dice.append((int(rng.integers(1, 7)), int(rng.integers(1, 7))))

    stale = 0
    while len(boards) < n and stale < 100000:
        before = len(boards)
        add(b)
        d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        cands = engine.analyze_move(b, d1, d2, ply=0)
        pick = 0
        if len(cands) > 1 and rng.random() < explore:
            pick = int(rng.integers(1, min(4, len(cands))))
        if len(cands) > 1 and rng.random() < side_prob:
            side = cands[int(rng.integers(len(cands)))].board
            if not game_result(side):
                add(flip(side))
        nb = cands[pick].board
        if game_result(nb):
            b, game = start_position(), game + 1
        else:
            b = flip(nb)
        stale = stale + 1 if len(boards) == before else 0
    return np.array(boards, np.int8), np.array(games, np.int64), np.array(dice, np.int8)


def build(teacher, engine, n, seed=0, move_fraction=0.05, money_only=False, chunk=20000, log=print):
    boards, games, dice = sample_positions(engine, n, seed)
    n = len(boards)
    rng = np.random.default_rng(seed + 1)
    scores = np.array([(0, 0) if money_only else SCORES[rng.integers(len(SCORES))] for _ in range(n)])
    value = np.ones(n, np.int64)
    owner = np.zeros(n, np.int64)
    turned = (rng.random(n) < 0.3) & ((scores[:, 0] == 0) | (scores[:, 0] > 2))
    value[turned], owner[turned] = 2, 1
    log(f"{n} unique positions from {games.max() + 1} games; labelling with {teacher.name}")
    labels = []
    for s in range(0, n, chunk):
        q = [{"board": boards[i].tolist(), "cube_value": int(value[i]),
              "cube_owner": "player" if owner[i] else "centered", "away1": int(scores[i, 0]),
              "away2": int(scores[i, 1]), "is_crawford": False} for i in range(s, min(n, s + chunk))]
        labels += teacher.evaluate(q)
        log(f"  labelled {len(labels)}/{n}")
    probs = np.array([x[0] for x in labels], np.float32)
    d = {"board": boards, "game": games, "dice": dice,
         "away1": scores[:, 0].astype(np.int16), "away2": scores[:, 1].astype(np.int16),
         "crawford": np.zeros(n, bool), "cube_value": value.astype(np.int16), "cube_owner": owner.astype(np.int8),
         "probs": probs, "equity": np.array([equity(p.astype(np.float64)) for p in probs], np.float32),
         "eq_nd": np.array([x[1] for x in labels], np.float32), "eq_dt": np.array([x[2] for x in labels], np.float32),
         "eq_dp": np.array([x[3] for x in labels], np.float32),
         "should_double": np.array([x[4] for x in labels], bool),
         "should_take": np.array([x[5] for x in labels], bool)}
    mine = np.array([equity(p) for p in engine.net.eval(boards)])
    d["disagreement"] = np.abs(d["equity"] - mine).astype(np.float32)
    d["mwc"] = _mwc(d)
    d["gap"] = np.full(n, np.nan, np.float32)
    crow, cb, cp, ce = [], [], [], []
    for i in np.flatnonzero(rng.random(n) < move_fraction):
        ranked = teacher.rank(boards[i], int(dice[i, 0]), int(dice[i, 1]))
        if len(ranked) > 1:
            d["gap"][i] = ranked[0][2] - ranked[1][2]
        for brd, p, e in ranked:
            crow.append(i)
            cb.append(brd)
            cp.append(p)
            ce.append(e)
    d["cand_row"] = np.array(crow, np.int64)
    d["cand_board"] = np.array(cb, np.int8).reshape(-1, 26)
    d["cand_probs"] = np.array(cp, np.float32).reshape(-1, 5)
    d["cand_equity"] = np.array(ce, np.float32)
    d["meta"] = np.array(json.dumps({"teacher": teacher.name, "level": teacher.level, "seed": seed,
                                     "jacoby": False, "beaver": False, "student": os.path.basename(engine.model_path)}))
    return d


def _mwc(d):
    from .engine import Engine
    from .cube import CubeState
    out = np.full(len(d["board"]), np.nan, np.float32)
    fns = {}
    for i in np.flatnonzero(d["away1"] > 0):
        key = (int(d["away1"][i]), int(d["away2"][i]), int(d["cube_value"][i]))
        if key not in fns:
            fns[key] = Engine.score_fn(CubeState(value=key[2], match_length=max(key[:2]),
                                                 my_away=key[0], opp_away=key[1]))
        out[i] = (fns[key](d["probs"][i]) + 1) / 2
    return out


def validate(d):
    """Return a list of problems (empty = clean)."""
    bad = []
    b = d["board"].astype(np.int64)
    n = len(b)
    mine = np.where(b[:, 1:25] > 0, b[:, 1:25], 0).sum(1) + b[:, 25]
    theirs = np.where(b[:, 1:25] < 0, -b[:, 1:25], 0).sum(1) + b[:, 0]
    if ((mine > 15) | (theirs > 15) | (mine < 1) | (theirs < 1) | (b[:, 0] < 0) | (b[:, 25] < 0)).any():
        bad.append("impossible checker counts")
    p = d["probs"]
    eps = 1e-3
    if not np.isfinite(p).all() or (p < -eps).any() or (p > 1 + eps).any():
        bad.append("probabilities outside [0,1]")
    if ((p[:, 1] > p[:, 0] + eps) | (p[:, 2] > p[:, 1] + eps)
            | (p[:, 3] > 1 - p[:, 0] + eps) | (p[:, 4] > p[:, 3] + eps)).any():
        bad.append("inconsistent gammon/backgammon probabilities")
    keys = {(d["board"][i].tobytes()) for i in range(n)}
    if len(keys) != n:
        bad.append(f"{n - len(keys)} duplicate positions")
    return bad


def split(d, val=0.05, test=0.05):
    """Split by game, so positions of one game never straddle two splits."""
    h = (d["game"].astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    u = h.astype(np.float64) / 2**32
    masks = {"test": u < test, "val": (u >= test) & (u < test + val), "train": u >= test + val}
    out = {}
    for name, m in masks.items():
        rows = np.flatnonzero(m)
        new_row = np.full(len(m), -1, np.int64)
        new_row[rows] = np.arange(len(rows))
        keep = m[d["cand_row"]]
        part = {}
        for k, v in d.items():
            if k == "meta":
                part[k] = v
            elif k == "cand_row":
                part[k] = new_row[v[keep]]
            elif k.startswith("cand_"):
                part[k] = v[keep]
            else:
                part[k] = v[rows]
        out[name] = part
    return out


def disagreement_report(d, top=5):
    from .posid import to_position_id
    x = d["disagreement"]
    order = np.argsort(-x)[:top]
    return {"positions": len(x), "mean": round(float(x.mean()), 4),
            "share_over_0.10": round(float((x > 0.10).mean()), 4),
            "worst": [{"position_id": to_position_id(d["board"][i]), "teacher_equity": round(float(d["equity"][i]), 3),
                       "gap": round(float(x[i]), 3)} for i in order]}
