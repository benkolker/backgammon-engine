"""Terminal play against the engine (human is X, engine is O). Every action is
saved; quit with q and resume later with the same --save file; x resigns."""
import os
import time

from .board import to_string
from .bot import Bot
from .engine import hit_marks
from .session import Session, Paused, Resigned, player_info

HUMAN = 0
SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "games")


def _ask(prompt, valid):
    while True:
        s = input(prompt).strip().lower()
        if s == "q":
            raise Paused
        if s in valid:
            return s
        print("  choose one of:", ", ".join(valid + ["q"]))


def _show(g):
    print("\n" + to_string(g.board_for(HUMAN), names=("X", "O")))
    print(f"cube {g.cube_value}" + ("" if g.cube_owner is None else
                                   f" owned by {'you' if g.cube_owner == HUMAN else 'engine'}")
          + (f" | score {g.match.score[0]}-{g.match.score[1]} to {g.match.length}" if g.match.length else "")
          + (" | Crawford game" if g.crawford else ""))


class Human:
    def __init__(self, bot):
        self.bot = bot

    def resigns(self, g):
        return 0

    def _offer_resignation(self, g):
        kind = int(_ask("resign how much? 1 single, 2 gammon, 3 backgammon, 0 cancel: ", ["0", "1", "2", "3"]))
        if not kind:
            return
        if self.bot.accepts_resignation(g, HUMAN, kind):
            raise Resigned(kind)
        print("Engine refuses: it can still win more than that.")

    def wants_to_double(self, g):
        _show(g)
        while True:
            a = _ask("roll, double or resign? [r/d/x/q] ", ["r", "d", "x"])
            if a != "x":
                return a == "d", None
            self._offer_resignation(g)

    def respond(self, g):
        _show(g)
        valid = ["t", "p"] + (["b"] if g.may_beaver() else [])
        a = _ask(f"Engine doubles to {g.cube_value * 2}: take, pass{' or beaver' if 'b' in valid else ''}? ", valid)
        return {"t": "take", "p": "drop", "b": "beaver"}[a]

    def choose(self, g):
        _show(g)
        boards, moves = g.legal()
        b = g.board_for(HUMAN)
        texts = [hit_marks(b, mv) for mv in moves]
        print(f"You rolled {g.dice[0]}-{g.dice[1]}.")
        Play = type("Play", (), {})
        play = Play()
        if len(boards) == 1:
            print("Forced:", texts[0])
            play.board, play.text = boards[0], texts[0]
            return play
        for i, t in enumerate(texts):
            print(f"  {i:>3}: {t}")
        while True:
            s = _ask("play number (h = hint, x = resign, q = quit): ", ["h", "x"] + [str(i) for i in range(len(boards))])
            if s == "x":
                self._offer_resignation(g)
                continue
            if s == "h":
                print(self.bot.engine.explain(b, self.bot.analyze(g), n=3))
                continue
            play.board, play.text = boards[int(s)], texts[int(s)]
            return play


def _report(session):
    h = session.game.history[-1]
    player, kind, data = h
    who = "You" if player == HUMAN else "Engine"
    if kind == "roll" and player != HUMAN:
        print(f"Engine rolls {data[0]}-{data[1]}.")
    elif kind == "move" and player != HUMAN:
        print(f"Engine plays {data[0]}")
    elif kind in ("double", "take", "drop", "beaver"):
        print(f"{who}: {kind} ({data})")
    elif kind == "win":
        word = {1: "single game", 2: "gammon", 3: "backgammon"}[data[0]]
        t = session.totals()
        print(f"\n{who} won a {word}: {data[1]} point(s). Total: you {t[0]}, engine {t[1]}.")


def play_terminal(engine, ply=1, match_length=0, seed=None, save=None, games=100, jacoby=True):
    bot = Bot(engine, ply=ply, cube_ply=ply)
    if save and os.path.exists(save):
        session = Session.load(save)
        print(f"Resuming {save}")
    else:
        save = save or os.path.join(SAVE_DIR, f"play_{time.strftime('%Y%m%d_%H%M%S')}.json")
        session = Session.new(save, length=match_length, games=games, seed=seed, jacoby=jacoby,
                              players=[{"name": "human"}, player_info("bgengine", engine, ply)])
    if not session.run([Human(bot), bot], on_step=_report):
        print(f"\nPaused. Resume with: python -m bgengine play --save \"{save}\"")
