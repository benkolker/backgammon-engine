"""Heuristic position descriptions used to annotate engine choices.

These describe *features* of positions (blots, points made, hits, pip count,
home-board strength). They are not the network's reasoning; the engine's
choice is made only on measured equity. The text says so wherever it is shown.
"""
import numpy as np

from .board import pip_counts


def features(after):
    """Features of a position after the mover's play (mover's view)."""
    a = np.asarray(after)
    blots = [i for i in range(1, 25) if a[i] == 1]
    exposed = []
    for i in blots:
        # opponent hits from lower-numbered points (or from their bar into my home)
        if any(a[j] < 0 for j in range(max(1, i - 11), i)) or (a[0] > 0 and i <= 6):
            exposed.append(i)
    made = [i for i in range(1, 25) if a[i] >= 2]
    home = [i for i in range(1, 7) if a[i] >= 2]
    prime = 0
    run = 0
    for i in range(1, 25):
        run = run + 1 if a[i] >= 2 else 0
        prime = max(prime, run)
    back = sum(int(a[i]) for i in range(19, 25) if a[i] > 0)
    mp, op = pip_counts(a.astype(np.int8))
    return {"exposed_blots": exposed, "made": made, "home_points": home, "prime": prime,
            "opp_on_bar": int(a[0]), "back_checkers": back, "pip_lead": int(op - mp)}


def describe_difference(b, best, others):
    fb = features(best.board)
    out = []
    s = f"Best play {best.text}: "
    bits = []
    if fb["opp_on_bar"]:
        bits.append(f"opponent has {fb['opp_on_bar']} on the bar")
    bits.append(f"{len(fb['home_points'])} home-board points")
    if fb["prime"] >= 3:
        bits.append(f"{fb['prime']}-point prime")
    bits.append(f"{len(fb['exposed_blots'])} exposed blot(s)" if fb["exposed_blots"] else "no exposed blots")
    bits.append(f"pip lead {fb['pip_lead']:+d}")
    out.append(s + ", ".join(bits) + ".")
    for c in others[:3]:
        f = features(c.board)
        diffs = []
        if len(f["exposed_blots"]) > len(fb["exposed_blots"]):
            diffs.append("leaves more shots")
        if len(f["home_points"]) < len(fb["home_points"]):
            diffs.append("fewer home-board points")
        if f["prime"] < fb["prime"]:
            diffs.append("shorter prime")
        if f["opp_on_bar"] < fb["opp_on_bar"]:
            diffs.append("hits fewer checkers")
        if f["back_checkers"] > fb["back_checkers"] and fb["back_checkers"] == 0:
            diffs.append("leaves back checkers behind")
        if len(f["exposed_blots"]) < len(fb["exposed_blots"]):
            diffs.append("safer (fewer shots), but the evaluator still prefers the best play")
        why = "; ".join(diffs) if diffs else "differences are positional (no simple feature explains them)"
        out.append(f"{c.text}: {c.equity - best.equity:+.3f} - {why}.")
    return out
