"""Command-line interface.

    python -m bgengine <command> [options]

Commands: play, analyze, moves, cube, rollout, export, import, bench, train, gui, met
Positions are given with --pos as a GNU Backgammon Position ID or 26 comma-separated
integers (bgengine layout, see bgengine/board.py). Default: starting position.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from .board import start_position, to_string, flip
from .cube import CubeState, CENTER, ME, OPP
from .posid import parse_position, to_position_id, to_text


def _apply_xgid(args):
    """An XGID given as --pos also supplies cube, score and dice."""
    if not (args.__dict__.get("pos") or "").upper().startswith("XGID="):
        return
    from .xgid import from_xgid
    p = from_xgid(args.pos)
    c = p.cube
    if hasattr(args, "cube"):
        args.cube, args.owner = c.value, {CENTER: "center", ME: "me", OPP: "opp"}[c.owner]
        args.jacoby, args.beavers, args.match = c.jacoby, c.beavers, c.match_length
        if c.match_length:
            args.score = [c.match_length - c.my_away, c.match_length - c.opp_away]
            args.crawford, args.post_crawford = c.crawford, c.post_crawford
    if p.dice and getattr(args, "dice", 0) is None:
        args.dice = list(p.dice)


def _pos(args):
    return parse_position(args.pos) if args.pos else start_position()


def _engine(args):
    from .engine import Engine
    return Engine(args.model, use_bearoff=not args.no_bearoff)


def _cube_state(args):
    owner = {"center": CENTER, "me": ME, "opp": OPP}[args.owner]
    kw = {}
    if args.match:
        kw = dict(match_length=args.match, my_away=args.match - args.score[0],
                  opp_away=args.match - args.score[1], crawford=args.crawford,
                  post_crawford=args.post_crawford)
    return CubeState(value=args.cube, owner=owner, jacoby=args.jacoby, beavers=args.beavers, **kw)


def cmd_moves(args):
    from .engine import hit_marks
    from .movegen import legal_moves
    from .rules import check_dice
    b = _pos(args)
    check_dice(*args.dice)
    boards, moves = legal_moves(b, args.dice[0], args.dice[1])
    print(to_string(b))
    print(f"\n{len(boards)} legal plays for {args.dice[0]}-{args.dice[1]}:")
    for mv in moves:
        print("  " + hit_marks(b, mv))


def cmd_analyze(args):
    eng = _engine(args)
    b = _pos(args)
    print(to_string(b))
    print(f"Position ID: {to_position_id(b)}\n")
    if args.dice:
        cs = _cube_state(args)
        cands = eng.analyze_move(b, args.dice[0], args.dice[1], ply=args.ply, cube_state=cs)
        unit = ("match equity, 2*MWC-1, cube dead at current value" if cs.is_match else
                "cubeful money equity, Jacoby, centred cube" if cs.jacoby and cs.owner == CENTER else
                "cubeless money equity")
        print(f"Roll {args.dice[0]}-{args.dice[1]}, {len(cands)} legal plays, top shown ({unit}):")
        print(eng.explain(b, cands, n=args.top))
    else:
        cmd_cube(args, eng)


def cmd_cube(args, eng=None):
    eng = eng or _engine(args)
    b = _pos(args)
    cs = _cube_state(args)
    p, d = eng.cube(b, cs, ply=args.ply)
    u = d.units
    print(f"Cubeless ({args.ply}-ply): win {100*p[0]:.1f}%  win g {100*p[1]:.1f}%  win bg {100*p[2]:.1f}%  "
          f"lose g {100*p[3]:.1f}%  lose bg {100*p[4]:.1f}%")
    print(f"  No double    : {d.nd:+.4f} {u}")
    print(f"  Double/take  : {d.dt:+.4f} {u}")
    print(f"  Double/pass  : {d.dp:+.4f} {u}")
    print(f"Recommendation: {d.action}; opponent should {'take' if d.take else 'pass'}"
          + ("; beaver available" if d.beaver else ""))
    for n in d.notes:
        print("  note:", n)
    print("  (cubeful values use Janowski's cube-efficiency model; see ARCHITECTURE.md)")


def cmd_rollout(args):
    eng = _engine(args)
    b = _pos(args)
    if args.dice:
        cands = eng.analyze_move(b, args.dice[0], args.dice[1], ply=0)[:args.top]
        print(f"Rolling out top {len(cands)} plays, {args.trials} trials each "
              f"(0-ply players, cubeless, first roll stratified):")
        for c in cands:
            m, se, eq, ese = eng.rollout_play(c.board, args.trials, args.truncate, args.seed)
            print(f"  {c.text:<28} eq {eq:+.4f} ± {1.96*ese:.4f}  win {100*m[0]:.1f}% "
                  f"g {100*m[1]:.1f}% lose g {100*m[3]:.1f}%")
    else:
        # roll out the position itself: equivalent to the opponent having just moved
        m, se, eq, ese = eng.rollout_play(flip(b), args.trials, args.truncate, args.seed)
        print(f"Position rollout (player on roll), {args.trials} trials: eq {-eq:+.4f} ± {1.96*ese:.4f} "
              f"win {100*(1-m[0]):.1f}%")


def cmd_export(args):
    b = _pos(args)
    print("Position ID:", to_position_id(b))
    print("Text:", to_text(b))
    print(to_string(b))


def cmd_play(args):
    from .tui import play_terminal
    play_terminal(_engine(args), ply=args.ply, match_length=args.match, seed=args.seed, save=args.save,
                  jacoby=not args.no_jacoby)


def cmd_run(args):
    """Engine against engine, saved after every action."""
    from .bot import Bot
    from .engine import Engine
    from .session import Session, player_info
    resume = os.path.exists(args.save)
    session = Session.load(args.save) if resume else None
    saved = session.config["players"] if resume else [{}, {}]
    bots, info = [], []
    for k, model in enumerate((args.model, args.model_b or args.model)):
        eng = Engine(saved[k].get("model") if resume else model)
        ply = saved[k].get("ply", args.ply) if resume else args.ply
        bots.append(Bot(eng, ply=ply, cube_ply=min(ply, 1)))
        info.append(player_info("AB"[k], eng, ply))
        if resume and saved[k].get("sha256") not in (None, info[k]["sha256"]):
            sys.exit(f"model file of player {info[k]['name']} changed since this session was saved")
    if not resume:
        session = Session.new(args.save, length=args.match, jacoby=not args.no_jacoby, beavers=args.beavers,
                              games=args.games, seed=args.seed, players=info)

    session.save_each_action = False

    def report(s):
        winner, kind, data = s.game.history[-1]
        if kind == "win":
            print(f"game {s.number}: {'AB'[winner]} wins {data[1]} point(s); total {s.totals()}", flush=True)

    done = session.run(bots, max_steps=args.max_steps, on_step=report)
    print(("finished" if done else "paused; run the same command to resume") + f": {args.save}")


def cmd_bench(args):
    from .benchmark import main as bench_main
    bench_main(args.rest)


def cmd_train(args):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.exit(subprocess.call([sys.executable, os.path.join(root, "tools", "train.py"), "--config", args.config]))


def cmd_gui(args):
    from .gui import main as gui_main
    gui_main(args.model)


def cmd_met(args):
    from .met import default_met
    m = default_met()
    n = args.n
    print("Pre-Crawford match equity (row = player's points needed, col = opponent's):")
    print("     " + "".join(f"{b:>7}" for b in range(1, n + 1)))
    for a in range(1, n + 1):
        print(f"{a:>4} " + "".join(f"{100*m.mwc(a, b):>6.1f}%" for b in range(1, n + 1)))


def cmd_see(args):
    """Position from a screenshot. Reads a saved image only; prints an XGID to analyze."""
    from .vision import Calibration, calibrate, read_board, read_png
    from .xgid import to_xgid
    if args.profile:
        return _see_profile(args)
    try:
        if args.calibrate:
            if not args.rect:
                raise ValueError("--calibrate needs --rect X0 Y0 X1 Y1")
            calibrate(read_png(args.calibrate), args.rect, args.bar, not args.home_left).save(args.cal)
        cal = Calibration.load(args.cal)
        r = read_board(read_png(args.image), cal, *args.off)
    except OSError as e:
        raise ValueError(e)
    for w in r.warnings:
        print("WARNING:", w)
    if r.board is None:
        sys.exit("could not read the board")
    print(f"confidence {r.confidence:.2f}  {'' if r.certain else '(check the position before using it)'}")
    print(to_string(r.board))
    print(to_xgid(r.board))


def _settings(p):
    p.add_argument("--length", type=int, default=0, help="match length, 0 for money")
    p.add_argument("--score", type=int, nargs=2, default=[0, 0], metavar=("MINE", "THEIRS"))
    p.add_argument("--crawford", action="store_true"); p.add_argument("--no-jacoby", action="store_true")


def _game_settings(args):
    return {"length": args.length, "score": tuple(args.score), "crawford": args.crawford,
            "jacoby": not args.no_jacoby}


def _see_profile(args):
    from . import boardread
    from .vision import read_png
    from .xgid import to_xgid
    r = boardread.read(read_png(args.image), boardread.Profile.load(args.profile))
    for w in r.warnings:
        print("WARNING:", w)
    if r.board is None:
        sys.exit("could not read the board")
    cs = boardread.cube_state(r, **_game_settings(args))
    print(to_string(r.board))
    print("dice:", r.dice or "none", " cube:", r.cube, {CENTER: "centred", ME: "mine", OPP: "opponent's"}[r.owner])
    print(to_xgid(r.board, cs, r.dice))
    print("(score, match length, Crawford and Jacoby are not on the board: taken from the options)")
    if not r.certain:
        print("check the position before using it")


def cmd_calibrate_board(args):
    from . import boardread
    boardread.Profile.calibrate(boardread.load_layout(args.layout), boardread.labelled(args.labels)).save(args.out)
    print("saved", args.out)


def cmd_assist(args):
    from .assist import run
    run(args.profile, args.window, args.board, _game_settings(args), args.ply, args.model)


def cmd_stats(args):
    from .engine import Engine
    from .review import collect, format_report
    rows, skipped = collect(args.dir, Engine(args.model), args.ply)
    print(format_report(rows, skipped, args.ply))


def cmd_compete(args):
    import json
    from .compete import run
    r = run(args.out, args.a, args.b, args.pairs, length=args.match, cube=not args.cubeless,
            jacoby=not args.no_jacoby, seed=args.seed, workers=args.workers,
            progress=lambda n, total: print(f"{n}/{total} pairs", file=sys.stderr, flush=True))
    print(json.dumps(r, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bgengine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, engine=True):
        p.add_argument("--pos", help="Position ID or 26 integers (player on roll's view)")
        if engine:
            p.add_argument("--model", help="checkpoint .npz (default models/champion.npz)")
            p.add_argument("--ply", type=int, default=1, help="search depth 0, 1 or 2 (default 1)")
            p.add_argument("--no-bearoff", action="store_true", help="disable bearoff database")

    def cube_opts(p):
        p.add_argument("--cube", type=int, default=1)
        p.add_argument("--owner", choices=["center", "me", "opp"], default="center")
        p.add_argument("--jacoby", action="store_true")
        p.add_argument("--beavers", action="store_true")
        p.add_argument("--match", type=int, default=0, help="match length (0 = money)")
        p.add_argument("--score", type=int, nargs=2, default=[0, 0], metavar=("ME", "OPP"))
        p.add_argument("--crawford", action="store_true")
        p.add_argument("--post-crawford", action="store_true")

    p = sub.add_parser("moves", help="list legal plays"); common(p, False)
    p.add_argument("--dice", type=int, nargs=2, required=True); p.set_defaults(f=cmd_moves)
    p = sub.add_parser("analyze", help="rank plays (with --dice) or analyze cube"); common(p); cube_opts(p)
    p.add_argument("--dice", type=int, nargs=2); p.add_argument("--top", type=int, default=5)
    p.set_defaults(f=cmd_analyze)
    p = sub.add_parser("cube", help="double/take/pass analysis"); common(p); cube_opts(p)
    p.set_defaults(f=lambda a: cmd_cube(a))
    p = sub.add_parser("rollout", help="Monte Carlo rollout"); common(p)
    p.add_argument("--dice", type=int, nargs=2); p.add_argument("--top", type=int, default=3)
    p.add_argument("--trials", type=int, default=1296); p.add_argument("--truncate", type=int, default=0)
    p.add_argument("--seed", type=int, default=1); p.set_defaults(f=cmd_rollout)
    p = sub.add_parser("export", help="show a position in all formats"); common(p, False)
    p.set_defaults(f=cmd_export)
    p = sub.add_parser("import", help="parse a position and show it"); common(p, False)
    p.set_defaults(f=cmd_export)
    p = sub.add_parser("play", help="play against the engine in the terminal"); common(p)
    p.add_argument("--match", type=int, default=0); p.add_argument("--seed", type=int)
    p.add_argument("--save", help="game file; an existing one is resumed")
    p.add_argument("--no-jacoby", action="store_true", help="money games use Jacoby unless this is given")
    p.set_defaults(f=cmd_play)
    p = sub.add_parser("run", help="engine plays itself (or another model), saved and resumable")
    p.add_argument("--save", required=True, help="game file; an existing one is resumed")
    p.add_argument("--model"); p.add_argument("--model-b", help="second player's checkpoint")
    p.add_argument("--match", type=int, default=0, help="match length (0 = money)")
    p.add_argument("--games", type=int, default=1, help="games in a money session")
    p.add_argument("--ply", type=int, default=1); p.add_argument("--seed", type=int)
    p.add_argument("--no-jacoby", action="store_true", help="money games use Jacoby unless this is given")
    p.add_argument("--beavers", action="store_true")
    p.add_argument("--max-steps", type=int, help="pause after this many actions")
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("bench", help="run benchmarks (see BENCHMARKS.md)")
    p.add_argument("rest", nargs=argparse.REMAINDER); p.set_defaults(f=cmd_bench)
    p = sub.add_parser("train", help="TD self-play training"); p.add_argument("--config", required=True)
    p.set_defaults(f=cmd_train)
    p = sub.add_parser("gui", help="graphical board"); p.add_argument("--model"); p.set_defaults(f=cmd_gui)
    p = sub.add_parser("watch", help="watch the engine play another computer on the board")
    p.add_argument("--opp", default="heuristic", help="heuristic, random or sage:1ply")
    p.add_argument("--speed", type=float, default=1.2, help="seconds per move")
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--ply", type=int, default=1)
    p.set_defaults(f=lambda a: __import__("bgengine.watch", fromlist=["main"]).main(a.opp, a.speed, a.games, a.ply))
    p = sub.add_parser("demo", help="slow animated showcase game against another computer")
    p.add_argument("--opp", default="heuristic"); p.add_argument("--games", type=int, default=3)
    p.add_argument("--pace", type=float, default=1.0, help="2 = twice as slow")
    p.add_argument("--ply", type=int, default=1)
    p.add_argument("--you", action="store_true", help="you play the ivory checkers against the engine")
    p.set_defaults(f=lambda a: (__import__("bgengine.demo_view", fromlist=["main"]).play_main(a.ply, a.pace) if a.you
                                else __import__("bgengine.demo_view", fromlist=["main"]).main(a.opp, a.games, a.pace, a.ply)))
    p = sub.add_parser("serve", help="local JSON analysis API on 127.0.0.1 (see API.md)")
    p.add_argument("--model"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-bearoff", action="store_true")
    p.set_defaults(f=lambda a: __import__("bgengine.api", fromlist=["serve"]).serve(_engine(a), a.port))
    p = sub.add_parser("compete", help="resumable duplicate-dice tournament between engines")
    p.add_argument("--a", default="champion", help="model path or champion[@ply], gnubg@N, sage@1ply, heuristic, random")
    p.add_argument("--b", required=True)
    p.add_argument("--pairs", type=int, default=500); p.add_argument("--match", type=int, default=0)
    p.add_argument("--cubeless", action="store_true"); p.add_argument("--no-jacoby", action="store_true")
    p.add_argument("--seed", type=int, default=1); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True, help="results file (JSONL); an existing one is resumed")
    p.set_defaults(f=cmd_compete)
    p = sub.add_parser("stats", help="practice statistics from saved games")
    p.add_argument("--dir", default="games"); p.add_argument("--ply", type=int, default=0)
    p.add_argument("--model")
    p.set_defaults(f=cmd_stats)
    p = sub.add_parser("see", help="read the position from a screenshot (PNG) of a flat board")
    p.add_argument("image", help="player on roll at the bottom")
    p.add_argument("--calibrate", help="screenshot of the starting position of the same board")
    p.add_argument("--rect", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="points and bar, without the tray")
    p.add_argument("--bar", type=float, default=1.0, help="bar width in point widths")
    p.add_argument("--home-left", action="store_true")
    p.add_argument("--cal", default="vision_cal.json")
    p.add_argument("--off", type=int, nargs=2, default=[0, 0], metavar=("BOTTOM", "TOP"), help="checkers borne off")
    p.add_argument("--profile", help="read with a calibrated profile (gnubg, gui or a .npz): also dice and cube")
    _settings(p)
    p.set_defaults(f=cmd_see)
    p = sub.add_parser("calibrate-board", help="make a board profile from labelled screenshots")
    p.add_argument("--layout", required=True, help="gnubg, gui or a layout .json (see boardread.py)")
    p.add_argument("--labels", required=True, help="folder of PNGs with labels.json {file: XGID}")
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_calibrate_board)
    p = sub.add_parser("assist", help="show advice for the board in another window (read-only; permitted use only)")
    p.add_argument("--profile", required=True); p.add_argument("--window", help="start of the window title")
    p.add_argument("--board", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="board area inside the window")
    p.add_argument("--ply", type=int, default=1); p.add_argument("--model")
    _settings(p)
    p.set_defaults(f=cmd_assist)
    p = sub.add_parser("met", help="print the match equity table"); p.add_argument("-n", type=int, default=9)
    p.set_defaults(f=cmd_met)
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "bench":  # pass options straight through to the benchmark parser
        from .benchmark import main as bench_main
        return bench_main(argv[1:])
    args = ap.parse_args(argv)
    try:
        _apply_xgid(args)
        args.f(args)
    except ValueError as e:  # bad dice, position, score or game file
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
