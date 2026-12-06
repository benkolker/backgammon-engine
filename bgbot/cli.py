"""Command line: ``bgbot hint``, ``bgbot bench``, ``bgbot play``."""
from __future__ import annotations

import argparse
import random
import sys

from . import posid
from .board import START, format_move, legal_moves, parse_move, swap, pips


def _dice(s: str) -> tuple[int, int]:
    s = s.replace("-", "").replace(",", "")
    return int(s[0]), int(s[1])


def cmd_hint(args) -> None:
    from .bots import heuristic_score, make_bot

    pos = posid.decode(args.pos) if args.pos else START
    dice = _dice(args.dice)
    moves = legal_moves(pos, dice)
    bot = make_bot(args.bot)
    best = bot.choose(pos, dice, moves) if len(moves) > 1 else 0
    print(f"Position {posid.encode(pos)}  dice {dice[0]}-{dice[1]}  pips {pips(pos[0])} vs {pips(pos[1])}")
    print(f"{len(moves)} legal moves. {bot.name} plays: {format_move(moves[best][0])}")
    if args.bot == "heuristic":
        ranked = sorted(moves, key=lambda m: -heuristic_score(m[1]))[: args.n]
        for m, a in ranked:
            print(f"  {format_move(m):24s} score {heuristic_score(a):+.3f}")


def cmd_bench(args) -> None:
    from .bench import run, save

    r = run(args.a, args.b, pairs=args.pairs, seed=args.seed, workers=args.workers, cube=args.cube)
    print(r.summary())
    if not args.no_save:
        save(r)


def draw(pos) -> str:
    me, opp = pos
    def cell(p):
        if me[p - 1]:
            return f"X{me[p-1]:<2d}"
        o = opp[24 - p]
        return f"O{o:<2d}" if o else " . "
    top = " ".join(cell(p) for p in range(13, 25))
    bot = " ".join(cell(p) for p in range(12, 0, -1))
    nums_t = " ".join(f"{p:<3d}" for p in range(13, 25))
    nums_b = " ".join(f"{p:<3d}" for p in range(12, 0, -1))
    return (f" {nums_t}\n {top}\n\n {bot}\n {nums_b}\n"
            f" bar: X {me[24]}  O {opp[24]}   off: X {15-sum(me)}  O {15-sum(opp)}")


def cmd_play(args) -> None:
    from .board import result_points
    from .bots import make_bot
    from .game import opening_roll

    bot = make_bot(args.bot)
    rng = random.Random(args.seed)
    seat, dice = opening_roll(rng)          # seat 0 = you (X)
    pos = START
    while True:
        moves = legal_moves(pos, dice)
        if seat == 0:
            print("\n" + draw(pos))
            print(f"You (X) rolled {dice[0]}-{dice[1]}. Moving 24 -> 1.")
            if moves[0][0] == ():
                print("No legal move."); idx = 0
            else:
                options = {format_move(m): i for i, (m, _) in enumerate(moves)}
                while True:
                    text = input("your move (e.g. 24/18 13/11, ? for list): ").strip()
                    if text == "?":
                        print("  " + "\n  ".join(options)); continue
                    try:
                        target = None
                        from .board import apply_move
                        target = apply_move(pos, parse_move(text))
                        idx = next(i for i, (_, a) in enumerate(moves) if a == target)
                        break
                    except Exception:
                        print("Not a legal move; type ? to list them.")
        else:
            idx = bot.choose(pos, dice, moves) if len(moves) > 1 else 0
            print(f"\n{bot.name} rolled {dice[0]}-{dice[1]} and played {format_move(moves[idx][0])}"
                  " (its own numbering)")
        _, after = moves[idx]
        if sum(after[0]) == 0:
            pts = result_points(after[0], after[1])
            print(("You win" if seat == 0 else f"{bot.name} wins") + f" {pts} point(s).")
            return
        pos, seat = swap(after), seat ^ 1
        dice = (rng.randint(1, 6), rng.randint(1, 6))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bgbot")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hint", help="suggest a move")
    h.add_argument("--pos", help="gnubg position ID (default: start)")
    h.add_argument("--dice", required=True, help="e.g. 31")
    h.add_argument("--bot", default="heuristic")
    h.add_argument("-n", type=int, default=5)
    h.set_defaults(fn=cmd_hint)
    b = sub.add_parser("bench", help="head-to-head match with confidence interval")
    b.add_argument("a"); b.add_argument("b")
    b.add_argument("--pairs", type=int, default=500)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--workers", type=int)
    b.add_argument("--no-save", action="store_true")
    b.add_argument("--cube", action="store_true", help="money play with the doubling cube")
    b.set_defaults(fn=cmd_bench)
    pl = sub.add_parser("play", help="play against a bot in the terminal")
    pl.add_argument("--bot", default="heuristic")
    pl.add_argument("--seed", type=int)
    pl.set_defaults(fn=cmd_play)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
