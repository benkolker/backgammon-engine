"""New Stage 2 decisions against the previous ones, same model F, paired dice, 0-ply."""
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, r"C:\Users\ben\backgammon-engine")
sys.dont_write_bytecode = True

import numpy as np

from bgengine.bot import Bot
from bgengine.cube import CENTER, money_cubeful, cube_efficiency
from bgengine.engine import Engine
from bgengine.game import Game, MatchState
from bgengine.movegen import legal_moves
from bgengine.search import eval_afters

_E = None


class OldMoney(Bot):
    """Before Stage 2: cubeless checker play; Jacoby ignored gammons even in the take/cash points."""
    def choose(self, g):
        return self.engine.best_move(g.board_for(g.turn), g.dice[0], g.dice[1], ply=0)

    def wants_to_double(self, g):
        if not g.may_double():
            return False, None
        b = g.board_for(g.turn)
        p, d = self.engine.cube(b, g.cube_state(g.turn), ply=0)
        if g.cube_owner is None:
            plain = p.copy(); plain[1:] = 0
            nd = money_cubeful(plain, CENTER, cube_efficiency(b))
            return bool(min(d.dt, d.dp) > nd), d
        return d.double, d


class OldTies(Bot):
    """Before Stage 2: match plays sorted by match equity alone."""
    def choose(self, g):
        score = self.engine.score_fn(g.cube_state(g.turn))
        b = g.board_for(g.turn)
        boards, _ = legal_moves(b, *g.dice)
        p = eval_afters(self.engine.ctx, boards, 0, 4)
        i = max(range(len(boards)), key=lambda k: score(p[k]))
        return type("P", (), {"board": boards[i], "text": ""})()


def pair(job):
    global _E
    _E = _E or Engine()
    mode, seed = job
    new = Bot(_E, ply=0, cube_ply=0)
    old = (OldMoney if mode == "jacoby" else OldTies)(_E, ply=0, cube_ply=0)
    net = bg = 0
    for seat, bots in enumerate(((new, old), (old, new))):
        g = Game(MatchState(length=0, jacoby=True) if mode == "jacoby" else MatchState(length=1), seed=seed)
        while g.winner is None:
            bots[g.turn].play_turn(g, bots[1 - g.turn])
        won = g.winner == seat
        net += (g.points if won else -g.points) if mode == "jacoby" else int(won)
        bg += g.result_kind == 3
    return net / 2, bg


if __name__ == "__main__":
    os.environ["NUMBA_NUM_THREADS"] = "1"
    with Pool(8) as pool:
        for mode, n in (("ties", 15000), ("jacoby", 50000)):
            r = np.array(pool.map(pair, [(mode, 900000 + i) for i in range(n)], chunksize=25), float)
            mean, ci = r[:, 0].mean(), 1.96 * r[:, 0].std(ddof=1) / math.sqrt(n)
            label = "1-point win rate" if mode == "ties" else "money points per game, Jacoby"
            print(f"{mode}: new vs old {label} {mean:+.4f} ± {ci:.4f} over {2 * n} games; "
                  f"backgammon share {r[:, 1].sum() / (2 * n):.3f}", flush=True)
