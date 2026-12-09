"""Review saved games and total up practice statistics.

    python -m bgengine stats [--dir games] [--ply 0]

Every decision in the saved games is re-analysed by the current champion.
"Error" is how much equity the chosen play or cube action gave up compared with
the champion's own preference. It measures disagreement with this engine, not
with perfect play.
"""
import glob
import os

import numpy as np

from .cube import cube_decision
from .session import Session


def _unit(d_units, g, p):
    """Size of one point at the current cube, in the cube decision's own units."""
    if d_units != "MWC":
        return g.cube_value
    from .met import default_met
    cs = g.cube_state(p)
    met = default_met()
    return (met.after_game(cs.my_away, cs.opp_away, cs.value, 0, cs.crawford, cs.post_crawford)
            - met.after_game(cs.my_away, cs.opp_away, 0, cs.value, cs.crawford, cs.post_crawford)) / 2


def review(session, engine, ply=0):
    """Per player: checker decisions and their summed loss, cube decisions and loss.
    The games are replayed from the session's saved actions."""
    from .game import Game, MatchState
    c = session.config
    match = MatchState(length=c["length"], jacoby=c["jacoby"], beavers=c["beavers"])
    out = [{"moves": 0, "move_loss": 0.0, "blunders": 0, "cubes": 0, "cube_loss": 0.0} for _ in range(2)]
    for history in session.finished + [session.game.history]:
        g = Game(match, first_turn=history[0][0])
        g.dice = history[0][2]
        i = 1
        while i < len(history):
            player, kind, data = history[i]
            if kind == "roll":
                if g.may_double():
                    _cube(engine, g, player, False, out, ply)
                g.roll(data)
            elif kind == "move":
                _, before, after = data
                if len(g.legal()[0]) > 1:
                    cands = engine.analyze_move(before, *g.dice, ply=ply, cube_state=g.cube_state(player))
                    chosen = next(x for x in cands if np.array_equal(x.board, after))
                    loss = max(0.0, cands[0].equity - chosen.equity)
                    out[player]["moves"] += 1
                    out[player]["move_loss"] += loss
                    out[player]["blunders"] += loss > 0.08
                g.play(after, data[0])
            elif kind == "double":
                _cube(engine, g, player, True, out, ply)
                g.double()
            elif kind in ("take", "drop"):
                _answer(engine, g, player, kind, out, ply)
                if kind == "take" and i + 1 < len(history) and history[i + 1][1] == "beaver":
                    g.beaver()
                    i += 1
                else:
                    getattr(g, kind)()
            elif kind == "resign":
                g.resign(player, data)
            i += 1
    return out


def _decide(engine, g, p, ply):
    b = g.board_for(g.turn)
    return cube_decision(engine.evaluate(b, ply), g.cube_state(g.turn), b)


def _cube(engine, g, p, doubled, out, ply):
    d = _decide(engine, g, p, ply)
    double_value = min(d.dt, d.dp)
    loss = max(d.nd, double_value) - (double_value if doubled else d.nd)
    out[p]["cubes"] += 1
    out[p]["cube_loss"] += float(max(0.0, loss) / _unit(d.units, g, g.turn))


def _answer(engine, g, p, kind, out, ply):
    d = _decide(engine, g, g.turn, ply)
    value = d.dt if kind == "take" else d.dp          # from the doubler's side: lower is better for p
    loss = value - min(d.dt, d.dp)
    out[p]["cubes"] += 1
    out[p]["cube_loss"] += float(max(0.0, loss) / _unit(d.units, g, g.turn))


def collect(folder, engine, ply=0):
    """Totals over all saved sessions in `folder`, one row per player name."""
    rows, skipped = {}, []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            s = Session.load(path)
            r = review(s, engine, ply)
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as e:
            skipped.append((os.path.basename(path), str(e)))
            continue
        results = s.results()
        for p, info in enumerate(s.config["players"]):
            row = rows.setdefault(info["name"], {"sessions": 0, "games": 0, "wins": 0, "points": 0, "matches": 0,
                                                 "match_wins": 0, "moves": 0, "move_loss": 0.0, "blunders": 0,
                                                 "cubes": 0, "cube_loss": 0.0})
            row["sessions"] += 1
            row["games"] += len(results)
            row["wins"] += sum(w == p for w, _, _ in results)
            row["points"] += sum(pts if w == p else -pts for w, _, pts in results)
            if s.match.length and s.match.over:
                row["matches"] += 1
                row["match_wins"] += s.match.score[p] >= s.match.length
            for k in ("moves", "move_loss", "blunders", "cubes", "cube_loss"):
                row[k] += r[p][k]
    return rows, skipped


def format_report(rows, skipped, ply):
    if not rows:
        return "No saved games yet." + "".join(f"\nskipped {n}: {e}" for n, e in skipped)
    lines = [f"Practice statistics (errors judged by the champion at {ply}-ply, in millipoints per decision)", ""]
    for name, r in rows.items():
        games = max(r["games"], 1)
        lines += [name,
                  f"  games {r['games']}  won {100 * r['wins'] / games:.0f}%  points per game {r['points'] / games:+.2f}"
                  f"  matches won {r['match_wins']}/{r['matches']}",
                  f"  checker error {1000 * r['move_loss'] / max(r['moves'], 1):.1f} over {r['moves']} decisions"
                  f"  (blunders {r['blunders']})",
                  f"  cube error {1000 * r['cube_loss'] / max(r['cubes'], 1):.1f} over {r['cubes']} decisions"]
    lines += [f"skipped {n}: {e}" for n, e in skipped]
    return "\n".join(lines)
