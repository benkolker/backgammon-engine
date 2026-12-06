"""Doubling cube for money play: cubeful equity and cube decisions.

Method: Rick Janowski's model (1993), as used by GNU Backgammon. The net's
cubeless probabilities give the average size of a win (W) and of a loss (L).
Cubeful equity is a mix of

* the *dead-cube* equity ``p*(W+L) - L`` (nobody can double again), and
* the *live-cube* equity, a piecewise-linear function of the winning chance
  ``p`` with corners at the take point and the cash point,

weighted by the cube efficiency ``x`` (0 = dead cube, 1 = fully live cube;
about 0.68 in contact positions, higher in races).

All equities are for the player on roll, per unit of the current cube value.
Owners: ``CENTER``, ``ME`` (player on roll), ``OPP``.

Not covered yet: match play (MET-based), Jacoby rule, beavers.
"""
from __future__ import annotations

from dataclasses import dataclass

CENTER, ME, OPP = -1, 0, 1

X_CONTACT = 0.68
X_RACE = 0.68   # best agreement with gnubg in docs/EXPERIMENT_LOG.md E4


def win_loss_values(probs) -> tuple[float, float, float]:
    """Return (p, W, L): winning chance and average cubeless size of a win/loss.

    ``probs`` = [win, win gammon (incl. bg), win bg, lose gammon (incl. bg), lose bg].
    """
    p, wg, wbg, lg, lbg = (float(v) for v in probs[:5])
    p = min(max(p, 1e-6), 1 - 1e-6)
    q = 1 - p
    W = (p + wg + wbg) / p
    L = (q + lg + lbg) / q
    return p, W, L


def take_point(W: float, L: float) -> float:
    """Live-cube take point of the player who is doubled (their winning chance)."""
    return (L - 0.5) / (W + L + 0.5)


def live_equity(p: float, W: float, L: float, owner: int) -> float:
    tp = take_point(W, L)                    # my take point
    cp = 1 - take_point(L, W)                # where the opponent's take point is reached: my cash point
    if owner == ME:                           # (0,-L) -> (cp, +1) -> (1, W)
        if p < cp:
            return -L + (1 + L) * p / cp
        return 1 + (W - 1) * (p - cp) / (1 - cp)
    if owner == OPP:                          # (0,-L) -> (tp,-1) -> (1, W)
        if p < tp:
            return -L + (L - 1) * p / tp
        return -1 + (W + 1) * (p - tp) / (1 - tp)
    # centred: (0,-L) -> (tp,-1) -> (cp,+1) -> (1,W)
    if p < tp:
        return -L + (L - 1) * p / tp
    if p < cp:
        return -1 + 2 * (p - tp) / (cp - tp)
    return 1 + (W - 1) * (p - cp) / (1 - cp)


def cubeful_equity(probs, owner: int, x: float = X_CONTACT) -> float:
    p, W, L = win_loss_values(probs)
    dead = p * (W + L) - L
    return x * live_equity(p, W, L, owner) + (1 - x) * dead


@dataclass
class CubeDecision:
    no_double: float
    double_take: float
    double_pass: float          # always +1
    should_double: bool
    should_take: bool           # what the opponent should do if doubled

    @property
    def text(self) -> str:
        if self.should_double:
            return "Double, take" if self.should_take else "Double, pass"
        if self.double_take > self.double_pass:   # opponent would pass a double
            return "Too good to double, pass" if self.no_double > 1 else "No double, pass"
        return "No double, take"


def decide(probs, owner: int, x: float = X_CONTACT) -> CubeDecision:
    """Cube decision for the player on roll (who must own or share the cube)."""
    nd = cubeful_equity(probs, owner, x)
    dt = 2 * cubeful_equity(probs, OPP, x)
    dp = 1.0
    take = dt <= dp
    return CubeDecision(nd, dt, dp, should_double=min(dt, dp) > nd, should_take=take)


def efficiency(is_race: bool) -> float:
    return X_RACE if is_race else X_CONTACT
