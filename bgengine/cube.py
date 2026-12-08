"""Doubling-cube decisions: cubeless probabilities -> cubeful equity.

Money play uses Janowski's model (R. Janowski, "Take-points in money games",
1993): cubeful equity = x * live-cube equity + (1 - x) * dead-cube equity,
with x the cube efficiency. Live-cube equity is piecewise linear in the win
probability between the take point and the cash point, both computed from
the average value of a win W and of a loss L (which carry the gammon rates).

Match play applies the same model in match-winning-chance (MWC) space. Take
and cash points are computed for the actual score, recursively over cube
levels, from the match equity table; a side that already needs no more than
the cube value gets no value from turning it. Cube efficiency x is still the
same heuristic as in money play.

All probabilities are for the player on roll, before rolling.
"""
from dataclasses import dataclass, field

import numpy as np

from .board import is_contact, pip_counts
from .met import MAXN

CENTER, ME, OPP = 0, 1, 2
MAX_MATCH = MAXN


@dataclass
class CubeState:
    value: int = 1
    owner: int = CENTER          # CENTER, ME (player on roll), OPP
    jacoby: bool = False         # money only
    beavers: bool = False        # money only
    max_cube: int = 64
    # match play: None = money game
    match_length: int = 0
    my_away: int = 0
    opp_away: int = 0
    crawford: bool = False       # this game is the Crawford game
    post_crawford: bool = False

    def __post_init__(self):
        if self.value < 1 or self.value & (self.value - 1):
            raise ValueError("cube value must be 1, 2, 4, ...")
        if self.owner not in (CENTER, ME, OPP):
            raise ValueError("unknown cube owner")
        if self.match_length:
            if not 1 <= self.match_length <= MAX_MATCH:
                raise ValueError(f"match length must be 1 to {MAX_MATCH}")
            if not (1 <= self.my_away <= self.match_length and 1 <= self.opp_away <= self.match_length):
                raise ValueError("match score must be below the match length")

    @property
    def is_match(self):
        return self.match_length > 0


def cube_efficiency(b):
    """Heuristic cube efficiency x (documented, not learned): 0.68 in contact
    positions (the commonly quoted value); in races it rises with pip count
    from 0.60 (short races) to 0.80 (long races)."""
    if is_contact(b):
        return 0.68
    mp, op = pip_counts(b)
    avg = 0.5 * (mp + op)
    return float(min(0.80, max(0.60, 0.60 + 0.20 * (avg - 20) / 80)))


def _wl(p):
    w = max(p[0], 1e-9)
    l = max(1.0 - p[0], 1e-9)
    W = (p[0] + p[1] + p[2]) / w
    L = (1.0 - p[0] + p[3] + p[4]) / l
    return W, L


def money_cubeful(p, owner, x, jacoby=False):
    """Janowski cubeful equity (normalised to cube=1) for the player on roll.

    With the Jacoby rule and a centred cube, gammons count only after a double:
    the dead-cube part has none, and a game that ends or is passed without the
    cube moving is worth 1 (take and cash points still see the gammon rates)."""
    W, L = _wl(p)
    pw = p[0]
    jacoby = jacoby and owner == CENTER
    dead = 2 * pw - 1 if jacoby else pw * (W + L) - L
    tp = (L - 0.5) / (W + L + 0.5)
    cp = (L + 1.0) / (W + L + 0.5)
    if owner == CENTER:
        if pw <= tp:
            live = -1.0 if jacoby else -L + (-1.0 + L) * pw / tp
        elif pw < cp:
            live = -1.0 + 2.0 * (pw - tp) / (cp - tp)
        else:
            live = 1.0 if jacoby else 1.0 + (W - 1.0) * (pw - cp) / (1.0 - cp)
    elif owner == ME:
        # only I can double: I cash at cp; below that no opponent cube threat
        if pw < cp:
            live = -L + (1.0 + L) * pw / cp
        else:
            live = 1.0 + (W - 1.0) * (pw - cp) / (1.0 - cp)
    else:
        # only the opponent can double: they cash me out at my take point tp
        if pw <= tp:
            live = -L + (-1.0 + L) * pw / tp
        else:
            live = -1.0 + (W + 1.0) * (pw - tp) / (1.0 - tp)
    return x * live + (1.0 - x) * dead


@dataclass
class CubeDecision:
    action: str                   # "no double", "double/take", "double/pass", "too good", ...
    nd: float                     # equity (money: points at current cube; match: MWC)
    dt: float
    dp: float
    take: bool
    double: bool
    beaver: bool = False
    units: str = "equity"
    notes: list = field(default_factory=list)


def live_owner(cube, owner, my_away, opp_away, crawford=False):
    """Who can still gain by turning the cube in a match. A side that needs no
    more than the current cube value has nothing to gain, so its access is
    ignored. Returns CENTER, ME, OPP, or None when the cube is dead."""
    if crawford:
        return None
    me = owner in (CENTER, ME) and cube < my_away
    opp = owner in (CENTER, OPP) and cube < opp_away
    if me and opp:
        return CENTER
    if me:
        return ME
    return OPP if opp else None


def can_double(cs: CubeState):
    if cs.owner == OPP:
        return False
    if cs.value >= cs.max_cube:
        return False
    if cs.is_match:
        if cs.crawford:
            return False

        # a dead cube (doubling cannot help) is still legal; we let the numbers decide
    return True


def money_decision(p, cs: CubeState, x):
    v = cs.value
    pj = np.array(p, dtype=float)
    nd = v * money_cubeful(pj, cs.owner, x, cs.jacoby)
    dt = 2 * v * money_cubeful(pj, OPP, x)
    dp = float(v)
    take = dt < dp
    beaver = bool(cs.beavers and take and dt < 0)
    # a beaver doubles the stake again and leaves the taker holding the cube
    dbl_val = min(2 * dt if beaver else dt, dp)
    double = can_double(cs) and dbl_val > nd
    notes = [f"cube efficiency x={x:.2f}"]
    if not can_double(cs):
        action = "cannot double"
    elif double:
        action = "double/take" if take else "double/pass"
    elif nd > dp and dp < dt:
        action = "too good to double"
    else:
        action = "no double"
    if beaver:
        notes.append("opponent can beaver (their equity after taking is positive)")
    return CubeDecision(action, nd, dt, dp, take, double, beaver, "points", notes)


def match_decision(p, cs: CubeState, met, x):
    """Cube decision in match play, in match-winning chances for the player on roll."""
    a, b, v = cs.my_away, cs.opp_away, cs.value
    cg, pc = cs.crawford, cs.post_crawford

    def mwc_after(me_pts, opp_pts):
        return met.after_game(a, b, me_pts, opp_pts, cg, pc)

    def dead_mwc(pp, cube):
        win1 = pp[0] - pp[1]
        wg = pp[1] - pp[2]
        wb = pp[2]
        l1 = 1 - pp[0] - pp[3]
        lg = pp[3] - pp[4]
        lb = pp[4]
        return (win1 * mwc_after(cube, 0) + wg * mwc_after(2 * cube, 0) + wb * mwc_after(3 * cube, 0)
                + l1 * mwc_after(0, cube) + lg * mwc_after(0, 2 * cube) + lb * mwc_after(0, 3 * cube))

    def live_curve(pp, cube, owner):
        """Fully live cube: MWC as a piecewise-linear function of the win
        probability, as (xs, ys) knots. Each side's cash point is where the other
        side, holding the cube at twice the value, is indifferent to passing, so
        the take points follow from the score, level by level."""
        pw = max(pp[0], 1e-9)
        pl = max(1 - pp[0], 1e-9)
        win_val = ((pp[0] - pp[1]) * mwc_after(cube, 0) + (pp[1] - pp[2]) * mwc_after(2 * cube, 0)
                   + pp[2] * mwc_after(3 * cube, 0)) / pw
        lose_val = ((1 - pp[0] - pp[3]) * mwc_after(0, cube) + (pp[3] - pp[4]) * mwc_after(0, 2 * cube)
                    + pp[4] * mwc_after(0, 3 * cube)) / pl
        usable = live_owner(cube, owner, a, b, cs.crawford)
        lo_x = hi_x = None
        if usable in (CENTER, OPP):   # opponent may double: where do I pass?
            xs, ys = live_curve(pp, 2 * cube, ME)
            lo_x = float(np.interp(mwc_after(0, cube), ys, xs))
        if usable in (CENTER, ME):    # I may double: where does the opponent pass?
            xs, ys = live_curve(pp, 2 * cube, OPP)
            hi_x = float(np.interp(mwc_after(cube, 0), ys, xs))
        if lo_x is not None and hi_x is not None and lo_x > hi_x:
            lo_x = hi_x = 0.5 * (lo_x + hi_x)
        xs, ys = [0.0], [lose_val]
        if lo_x is not None:
            xs.append(lo_x)
            ys.append(mwc_after(0, cube))
        if hi_x is not None:
            xs.append(hi_x)
            ys.append(mwc_after(cube, 0))
        xs.append(1.0)
        ys.append(win_val)
        return xs, np.maximum.accumulate(ys)

    def cubeful(pp, cube, owner):
        dead = dead_mwc(pp, cube)
        if live_owner(cube, owner, a, b, cs.crawford) is None:
            return dead
        xs, ys = live_curve(pp, cube, owner)
        return x * float(np.interp(pp[0], xs, ys)) + (1.0 - x) * dead
    pj = np.array(p, dtype=float)
    nd = cubeful(pj, v, cs.owner)
    dp = mwc_after(v, 0)
    dt = cubeful(pj, 2 * v, OPP)
    ok = can_double(cs) and not cs.crawford
    take = dt < dp
    double = ok and min(dt, dp) > nd
    if cs.crawford:
        action = "no cube (Crawford game)"
    elif not ok:
        action = "cannot double"
    elif double:
        action = "double/take" if take else "double/pass"
    elif nd > dp and dp < dt:
        action = "too good to double"
    else:
        action = "no double"
    return CubeDecision(action, nd, dt, dp, take, double, False, "MWC",
                        [f"score {a}-away vs {b}-away, cube {v}", f"cube efficiency x={x:.2f}"])


def cube_decision(p, cs: CubeState, b, met=None):
    x = cube_efficiency(b)
    if cs.is_match:
        from .met import default_met
        return match_decision(p, cs, met or default_met(), x)
    return money_decision(p, cs, x)


def take_decision(p_doubler, cs: CubeState, b_doubler, met=None):
    """Should the player being doubled take? p_doubler is from the doubler's view."""
    d = cube_decision(p_doubler, cs, b_doubler, met)
    return d.take, d
