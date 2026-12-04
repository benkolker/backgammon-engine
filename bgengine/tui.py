"""Terminal play against the engine (human is X, engine is O)."""
from .board import to_string
from .bot import Bot
from .engine import hit_marks
from .game import Game, MatchState


def _ask(prompt, valid):
    while True:
        s = input(prompt).strip().lower()
        if s in valid:
            return s
        print("  choose one of:", ", ".join(valid))


def play_terminal(engine, ply=1, match_length=0, seed=None):
    bot = Bot(engine, ply=ply, cube_ply=ply)
    m = MatchState(length=match_length)
    HUMAN = 0
    while True:
        g = Game(m, seed=seed)
        seed = None if seed is None else seed + 1
        print("\n=== New game ===", f"score {m.score[0]}-{m.score[1]} to {m.length}" if m.length else "(money)")
        while g.winner is None:
            b = g.board_for(HUMAN)
            print("\n" + to_string(b, names=("X", "O")))
            print(f"cube {g.cube_value}" + ("" if g.cube_owner is None else
                                           f" owned by {'you' if g.cube_owner == HUMAN else 'engine'}")
                  + (" | Crawford game" if g.crawford else ""))
            if g.turn == HUMAN:
                if g.dice is None:
                    if g.may_double():
                        a = _ask("roll or double? [r/d/q] ", ["r", "d", "q"])
                        if a == "q":
                            return
                        if a == "d":
                            g.double()
                            take, d = bot.accepts_double(g)
                            print(f"Engine {'takes' if take else 'passes'} ({d.action} from your side).")
                            if take:
                                g.take()
                            else:
                                g.drop()
                                break
                    g.roll()
                boards, moves = g.legal()
                print(f"You rolled {g.dice[0]}-{g.dice[1]}.")
                texts = [hit_marks(b, mv) for mv in moves]
                if len(boards) == 1:
                    print("Forced:", texts[0])
                    g.play(boards[0], texts[0])
                    continue
                for i, t in enumerate(texts):
                    print(f"  {i:>3}: {t}")
                while True:
                    s = input("play number (h = hint, q = quit): ").strip().lower()
                    if s == "q":
                        return
                    if s == "h":
                        cands = engine.analyze_move(b, g.dice[0], g.dice[1], ply=ply)
                        print(engine.explain(b, cands, n=3))
                        continue
                    if s.isdigit() and int(s) < len(boards):
                        g.play(boards[int(s)], texts[int(s)])
                        break
            else:
                dbl, d = bot.wants_to_double(g)
                if dbl:
                    print(f"Engine doubles to {g.cube_value*2}. ({d.action})")
                    g.double()
                    a = _ask("take or pass? [t/p] ", ["t", "p"])
                    if a == "t":
                        g.take()
                    else:
                        g.drop()
                        break
                g.roll()
                c = bot.choose(g)
                print(f"Engine rolls {g.dice[0]}-{g.dice[1]} and plays {c.text} (eq {c.equity:+.3f})")
                g.play(c.board, c.text)
        who = "You" if g.winner == HUMAN else "Engine"
        kind = {1: "single game", 2: "gammon", 3: "backgammon"}[g.result_kind]
        print(f"\n{who} won a {kind}: {g.points} point(s).")
        if m.length and m.over:
            print(f"Match over: {m.score[0]}-{m.score[1]}")
            return
        if not m.length and _ask("another game? [y/n] ", ["y", "n"]) == "n":
            return
