"""High-level engine API used by the CLI, GUI and benchmarks."""
import os
from dataclasses import dataclass

import numpy as np

from .bearoff import Bearoff, is_bearoff
from .board import flip, pip_counts, is_contact
from .cube import CubeState, CENTER, cube_decision, cube_efficiency, money_cubeful
from .movegen import legal_moves, move_to_str
from .nn import Net, equity, NOUT
from .rules import check_dice
from .search import eval_afters, onroll_ply, rollout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "champion.npz")


@dataclass
class Candidate:
    board: np.ndarray       # resulting position, mover's view
    move: np.ndarray        # (4,2) from/to
    probs: np.ndarray       # mover's outcome probabilities
    equity: float           # cubeless money equity
    ply: int
    text: str


def hit_marks(b, mv):
    """Move text with '*' on hits, computed by replaying the move."""
    bb = np.array(b, dtype=np.int16)
    parts = []
    for k in range(mv.shape[0]):
        s, t = int(mv[k, 0]), int(mv[k, 1])
        if s < 0:
            break
        hit = t >= 1 and bb[t] == -1
        bb[s] -= 1
        if t >= 1:
            if bb[t] == -1:
                bb[t] = 0
                bb[0] += 1
            bb[t] += 1
        parts.append(f"{'bar' if s == 25 else s}/{'off' if t == 0 else t}{'*' if hit else ''}")
    if not parts:
        return "(no legal move)"
    # compress repeated identical steps like 13/7 13/7 -> 13/7(2)
    out = []
    for p in parts:
        if out and out[-1][0] == p:
            out[-1][1] += 1
        else:
            out.append([p, 1])
    return " ".join(p if n == 1 else f"{p}({n})" for p, n in out)


class Engine:
    def __init__(self, model_path=None, use_bearoff=True, prune_k=4):
        path = model_path or DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(f"model not found: {path}. Train one (tools/train.py) "
                                    f"or pass --model.")
        self.net = Net.load(path)
        self.model_path = path
        bo = Bearoff.get() if use_bearoff else None
        self.bearoff = bo
        if bo is None:
            dummy_k = np.array([-1], dtype=np.int64)
            z1 = np.zeros((1, 40)); z2 = np.zeros((1, 1))
            self.ctx = (self.net.W1, self.net.b1, self.net.W2, self.net.b2, dummy_k, z1, z1, dummy_k, z2, False,
                        *self.net.parts[4:])
        else:
            self.ctx = (self.net.W1, self.net.b1, self.net.W2, self.net.b2, bo.keys1, bo.dist, bo.gdist,
                        bo.keys2, bo.V, True, *self.net.parts[4:])
        self.prune_k = prune_k

    # -------------------------------------------------------------- evaluation
    def evaluate(self, b, ply=0):
        """Cubeless probabilities for the player on roll (before rolling)."""
        out = np.zeros(NOUT)
        onroll_ply(self.ctx, np.asarray(b, dtype=np.int8), ply, self.prune_k, out)
        return out

    @staticmethod
    def score_fn(cs: CubeState = None, b=None):
        """How plays are ranked. Money: cubeless equity, except under Jacoby with
        a centred cube, where gammons only count if the cube is turned later and
        the cubeful (Janowski) equity is used. Match: match-winning
        chance with the cube dead at its current value, so gammons are weighted
        by what they are worth at this score (reported as 2*MWC-1 so that
        larger is better on the same scale)."""
        if cs is not None and not cs.is_match and cs.jacoby and cs.owner == CENTER:
            x = 0.68 if b is None else cube_efficiency(b)
            # after the play the opponent is on roll
            return lambda p: -float(money_cubeful((1 - p[0], p[3], p[4], p[1], p[2]), CENTER, x, True))
        if cs is None or not cs.is_match:
            return lambda p: float(equity(p))
        from .met import default_met
        met = default_met()
        a, bb, v = cs.my_away, cs.opp_away, cs.value
        cg, pc = cs.crawford, cs.post_crawford
        vals = [met.after_game(a, bb, k * v, 0, cg, pc) for k in (1, 2, 3)] + \
               [met.after_game(a, bb, 0, k * v, cg, pc) for k in (1, 2, 3)]

        def f(p):
            mwc = ((p[0] - p[1]) * vals[0] + (p[1] - p[2]) * vals[1] + p[2] * vals[2]
                   + (1 - p[0] - p[3]) * vals[3] + (p[3] - p[4]) * vals[4] + p[4] * vals[5])
            return 2.0 * mwc - 1.0
        return f

    def analyze_move(self, b, d1, d2, ply=1, keep=8, margin=0.20, cube_state=None):
        """Rank all legal plays. Every play gets a 0-ply score; the best `keep`
        (within `margin` of the best) are re-scored at `ply`. In match play
        (cube_state with a match length) plays are ranked by match equity."""
        check_dice(d1, d2)
        b = np.asarray(b, dtype=np.int8)
        score = self.score_fn(cube_state, b)
        boards, moves = legal_moves(b, d1, d2)
        p0 = eval_afters(self.ctx, boards, 0, self.prune_k)
        cands = [Candidate(boards[i], moves[i], p0[i], score(p0[i]), 0, hit_marks(b, moves[i]))
                 for i in range(len(boards))]
        # At some match scores many plays are worth exactly the same (e.g. a lost
        # 1-point game); break those ties by money equity instead of by noise.
        def rank(c):
            return (-round(c.equity, 4), -float(equity(c.probs)))
        cands.sort(key=rank)
        if ply > 0 and len(cands) > 1:
            top = [c for c in cands[:keep] if c.equity >= cands[0].equity - margin]
            pts = eval_afters(self.ctx, np.stack([c.board for c in top]), ply, self.prune_k)
            for c, p in zip(top, pts):
                c.probs, c.equity, c.ply = p, score(p), ply
            rest = cands[len(top):]
            cands = sorted(top, key=rank) + rest
        return cands

    def best_move(self, b, d1, d2, ply=1, cube_state=None):
        return self.analyze_move(b, d1, d2, ply=ply, cube_state=cube_state)[0]

    def cube(self, b, cs: CubeState, ply=1):
        p = self.evaluate(b, ply)
        return p, cube_decision(p, cs, np.asarray(b, dtype=np.int8))

    def rollout_play(self, b_after, trials=1296, truncate=0, seed=1):
        mean, se, eq, eq_se = rollout(self.ctx, np.asarray(b_after, dtype=np.int8), trials, truncate, seed)
        return mean, se, eq, eq_se

    def report(self, b, cs: CubeState, dice=None, ply=1):
        """Text analysis of a position for the player on roll: the three best
        plays when dice are given, otherwise the cube decision."""
        if dice:
            cands = self.analyze_move(b, dice[0], dice[1], ply=ply, cube_state=cs)
            unit = ("match equity (2*MWC-1)" if cs.is_match else
                    "cubeful Jacoby equity" if cs.jacoby and cs.owner == CENTER else "cubeless money equity")
            return f"Roll {dice[0]}-{dice[1]}, {len(cands)} legal plays; {unit}, {ply}-ply\n" \
                   + self.explain(b, cands, n=3)
        p, d = self.cube(b, cs, ply=ply)
        take = "take" if d.take else "pass"
        return "\n".join([
            f"Cube decision before rolling, {ply}-ply",
            f"win {100*p[0]:.1f}%  gammon {100*p[1]:.1f}%  bg {100*p[2]:.1f}%",
            f"lose gammon {100*p[3]:.1f}%  lose bg {100*p[4]:.1f}%", "",
            f"No double   {d.nd:+.4f} {d.units}", f"Double/take {d.dt:+.4f}", f"Double/pass {d.dp:+.4f}", "",
            f"=> {d.action}; if doubled the opponent should {take}",
            *("note: " + n for n in d.notes),
            "Estimate: Janowski cube model on the network's probabilities, not a rollout."])

    # ------------------------------------------------------------ explanations
    def explain(self, b, cands, n=5):
        """Plain-language commentary. Numbers are measured by the evaluator; the
        verbal notes are heuristic descriptions of the resulting positions."""
        from .explain import describe_difference
        lines = []
        best = cands[0]
        for i, c in enumerate(cands[:n]):
            d = c.equity - best.equity
            p = c.probs
            lines.append(f"{i+1:>2}. {c.text:<28} eq {c.equity:+.3f} ({d:+.3f})  "
                         f"win {100*p[0]:.1f}% g {100*p[1]:.1f}% bg {100*p[2]:.1f}% | "
                         f"lose g {100*p[3]:.1f}% bg {100*p[4]:.1f}%  [{c.ply}-ply]")
        lines.append("")
        lines.append("Measured: equities and probabilities above come from the network"
                     + (" + exact bearoff database" if self.bearoff is not None else "") + ".")
        lines.append("Commentary (heuristic, describes the positions, not the evaluator's reasons):")
        lines.extend("  " + s for s in describe_difference(b, best, cands[1:n]))
        return "\n".join(lines)
