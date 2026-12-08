"""Watch the engine play another computer player on the graphical board.

    python -m bgengine watch [--opp heuristic|sage:1ply|random] [--speed 1.2] [--games 3]

bgengine plays the white checkers (bottom, moving to the bottom-right home).
"""
import tkinter as tk

import numpy as np

from . import gui
from .benchmark import make_player
from .bot import Bot
from .engine import hit_marks
from .game import Game, MatchState
from .movegen import legal_moves


class Watch(gui.App):
    def __init__(self, root, opp="heuristic", speed=1.2, games=3, ply=1):
        self.opp = make_player(opp, False)
        self.speed_ms = int(speed * 1000)
        self.games_left = games
        self.score = [0, 0]
        self.watch_ply = ply
        super().__init__(root)
        root.title(f"bgengine (white) vs {self.opp.name} (black) - computer vs computer")
        for b in self.buttons.values():
            b.config(state="disabled")
        self.bot = Bot(self.engine, ply=ply)
        self.root.after(800, self.step)

    # the human-play and saving flow of the base class is switched off
    def start(self):
        self.new_game()

    def after_state_change(self):
        self.redraw()

    def new_game(self, keep_match=False):
        self.match = MatchState(length=0, jacoby=False)
        self.g = Game(self.match)
        self.snapshots, self.partial, self.sel = [], None, None
        if hasattr(self, "opp"):
            self.log(f"=== Game {sum(self.score) + 1}: opening roll {self.g.dice[0]}-{self.g.dice[1]}, "
                     f"{'bgengine' if self.g.turn == gui.HUMAN else self.opp.name} starts ===")
        self.redraw()

    def step(self):
        g = self.g
        if g.winner is not None:
            w = g.winner
            self.score[w] += g.points
            who = "bgengine" if w == gui.HUMAN else self.opp.name
            kind = {1: "single game", 2: "GAMMON", 3: "BACKGAMMON"}[g.result_kind]
            self.log(f"*** {who} wins a {kind} ({g.points} pt).  Score: bgengine {self.score[0]} - "
                     f"{self.score[1]} {self.opp.name} ***\n")
            self.set_status(f"Score: bgengine {self.score[0]} - {self.score[1]} {self.opp.name}")
            self.games_left -= 1
            if self.games_left > 0:
                self.root.after(3000, lambda: (self.new_game(), self.root.after(self.speed_ms, self.step)))
            return
        if g.dice is None:
            g.roll()
        b = g.board
        if g.turn == gui.HUMAN:
            c = self.bot.choose(g)
            after, text = c.board, f"{c.text}   [win {100 * c.probs[0]:.0f}%]"
            who = "bgengine"
        else:
            after = self.opp.choose(b, *g.dice)
            boards, moves = legal_moves(b, *g.dice)
            i = next(k for k in range(len(boards)) if np.array_equal(boards[k], after))
            text, who = hit_marks(b, moves[i]), self.opp.name
        self.redraw()  # show the dice first
        self.set_status(f"{who} rolled {g.dice[0]}-{g.dice[1]}: {text}")
        self.log(f"{who:>10} {g.dice[0]}-{g.dice[1]}: {text}")

        def apply():
            g.play(after, text)
            self.redraw()
            self.root.after(self.speed_ms, self.step)
        self.root.after(max(300, self.speed_ms // 2), apply)


def main(opp="heuristic", speed=1.2, games=3, ply=1):
    root = tk.Tk()
    Watch(root, opp=opp, speed=speed, games=games, ply=ply)
    root.mainloop()
