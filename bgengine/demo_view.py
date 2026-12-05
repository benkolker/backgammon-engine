"""Polished, slow, animated demo: the engine plays another computer player.

    python -m bgengine demo [--opp heuristic|sage:1ply] [--games 3] [--pace 1.0]

Display only (no controls). Checkers slide from point to point; dice are
shown before each move; a bar at the top shows the engine's estimated
winning chances. bgengine = ivory checkers (home: bottom right).
"""
import tkinter as tk

import numpy as np

from .benchmark import make_player
from .board import start_position, flip
from .engine import Engine, hit_marks
from .movegen import legal_moves
from .rules import game_result

W, H = 1320, 820
FRAME = 34
TOPBAR = 70
BOT_CAP = 56
PW = 74                      # point width
BAR = 78
TRAY = 86
BX0 = FRAME + 10             # board left
BY0 = TOPBAR + FRAME         # board top
BH = H - TOPBAR - BOT_CAP - 2 * FRAME
BW = 12 * PW + BAR
CH = 64                      # checker diameter

WOOD = "#4a2c16"; WOOD2 = "#6b4122"; FELT = "#1d5a3a"; FELT2 = "#18502f"
PT_A = "#efe1bd"; PT_B = "#9b2f2f"
IVORY = ("#d9d2c0", "#ece6d6", "#faf7ef", "#ffffff")
EBONY = ("#0f0f10", "#1c1c1f", "#2c2c31", "#45454c")
GOLD = "#e3b341"


def _px(p):
    c = (p - 13) if p >= 13 else (12 - p)
    return BX0 + c * PW + (BAR if c >= 6 else 0) + PW / 2


class Demo:
    def __init__(self, root, opp="heuristic", games=3, pace=1.0, ply=1):
        self.root = root
        self.S = min(1.0, (root.winfo_screenheight() - 110) / H, (root.winfo_screenwidth() - 20) / W)
        self.cv = tk.Canvas(root, width=int(W * self.S), height=int(H * self.S), bg="#2b1a0e", highlightthickness=0)
        self.cv.pack()
        self.engine = Engine()
        self.opp = make_player(opp, False)
        if opp.startswith("sage"):
            self.opp.name = f"Open Sage ({self.opp.name.split(':')[1]})"
        self.games_left = games
        self.pace = pace
        self.ply = ply
        self.score = [0, 0]
        self.win = 0.5
        self.caption = ""
        self.flying = None
        self.dice = None
        self.mover = None
        self.names = ["bgengine", self.opp.name]
        self.human = False
        self.sel = None
        self.targets = []
        self.setup()
        root.title(f"{self.names[0]} vs {self.names[1]} - demo")
        self.new_game()

    def setup(self):
        pass

    def ms(self, x):
        return int(x * self.pace)

    # ------------------------------------------------------------------ game loop
    def new_game(self):
        self.b = start_position()  # mover's view
        rng = np.random.default_rng()
        self.rng = rng
        d1 = d2 = 0
        while d1 == d2:
            d1, d2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        self.turn = 0 if d1 > d2 else 1  # 0 = engine (ivory)
        self.first = (max(d1, d2), min(d1, d2))
        self.win = 0.5
        self.caption = f"Opening roll {d1}-{d2}: {self.names[self.turn]} moves first"
        self.white = self.b.copy() if self.turn == 0 else flip(self.b)
        self.dice = None
        self.draw()
        self.root.after(self.ms(2200), self.roll)

    def roll(self):
        if self.first:
            self.dice, self.first = self.first, None
        else:
            self.dice = (int(self.rng.integers(1, 7)), int(self.rng.integers(1, 7)))
        self.mover = self.turn
        self.draw()
        self.root.after(self.ms(1100), self.think)

    def think(self):
        d1, d2 = self.dice
        b = self.b
        boards, moves = legal_moves(b, d1, d2)
        if self.human and self.turn == 0 and len(boards) > 1:
            return self.start_human(boards, moves)
        if self.human and self.turn == 0:
            after = boards[0]
        elif self.turn == 0:
            c = self.engine.best_move(b, d1, d2, ply=self.ply)
            after = c.board
            self.win = float(c.probs[0])
        else:
            after = self.opp.choose(b, d1, d2)
            if self.human:
                self.win = 1.0 - float(getattr(self.opp, "last_win", 1.0 - self.win))
        i = next(k for k in range(len(boards)) if np.array_equal(boards[k], after))
        mv = moves[i]
        name = self.names[self.turn]
        self.caption = f"{name} rolls {d1}-{d2}:  {hit_marks(b, mv)}"
        self.after = after
        self.steps = [(int(mv[k, 0]), int(mv[k, 1])) for k in range(4) if mv[k, 0] >= 0]
        self.cur = b.copy()
        self.draw()
        self.root.after(self.ms(500), self.next_step)

    def next_step(self):
        if not self.steps:
            return self.root.after(self.ms(900), self.end_turn)
        src, dst = self.steps.pop(0)
        # display coordinates in the ivory player's orientation
        white = self.turn == 0
        def to_w(p):
            if p in (0, 25):
                return p
            return p if white else 25 - p
        color = "w" if white else "k"
        before = self.cur.copy()
        self.cur[src] -= 1
        hit = dst >= 1 and self.cur[dst] == -1
        self.white = self.cur.copy() if white else flip(self.cur)  # checker lifted
        start = self.slot(to_w(src) if src != 25 else ("bar", color), color, self.count(before, src) - 1, before, src)
        nb = self.cur.copy()
        if dst >= 1:
            if hit:
                nb[dst] = 0
                nb[0] += 1
            nb[dst] += 1
        end_idx = self.count(nb, dst) - 1 if dst >= 1 else self.off_count(nb) - 1
        end = self.slot(to_w(dst) if dst >= 1 else ("off", color), color, end_idx, nb, dst)
        if hit:  # show the hit checker going to the bar at once
            tmp = self.cur.copy(); tmp[dst] = 0; tmp[0] += 1
            self.white = tmp if white else flip(tmp)
        frames = 22
        def anim(k=0):
            t = k / frames
            t = t * t * (3 - 2 * t)  # ease in-out
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t - 60 * np.sin(np.pi * t)
            self.flying = (x, y, color)
            self.draw()
            if k < frames:
                self.root.after(self.ms(22), lambda: anim(k + 1))
            else:
                self.flying = None
                self.cur = nb
                self.white = nb.copy() if white else flip(nb)
                self.draw()
                self.root.after(self.ms(380), self.next_step)
        anim()

    def end_turn(self):
        r = game_result(self.after)
        if r:
            self.score[self.turn] += r
            name = self.names[self.turn]
            kind = {1: "wins", 2: "wins a GAMMON", 3: "wins a BACKGAMMON"}[r]
            self.caption = f"{name} {kind}!  (+{r})"
            self.dice = None
            self.draw(banner=f"{name} {kind}")
            self.games_left -= 1
            if self.games_left > 0:
                self.root.after(self.ms(5000), self.new_game)
            return
        self.b = flip(self.after)
        self.turn = 1 - self.turn
        self.dice = None
        self.draw()
        self.root.after(self.ms(700), self.roll)

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def count(b, p):
        if p == 25:
            return int(b[25])
        return int(b[p]) if b[p] > 0 else 0

    @staticmethod
    def off_count(b):
        return 15 - int(sum(x for x in b[1:25] if x > 0) + b[25])

    def slot(self, p, color, idx, b=None, raw=None):
        """Screen centre for checker number idx on point/bar/off p (ivory orientation)."""
        if isinstance(p, tuple):
            kind, col = p
            bx = BX0 + 6 * PW + BAR / 2
            if kind == "bar":
                step = CH * 0.9
                if col == "w":
                    return bx, BY0 + BH / 2 + CH * 0.9 + idx * step
                return bx, BY0 + BH / 2 - CH * 0.9 - idx * step
            tx = BX0 + BW + TRAY / 2 + 6
            if col == "w":
                return tx, BY0 + BH - 12 - idx * 15
            return tx, BY0 + 12 + idx * 15
        x = _px(p)
        n = max(idx + 1, 5)
        step = min(CH, (BH * 0.46 - CH) / max(n - 1, 1)) if n > 5 else CH
        if p >= 13:
            return x, BY0 + CH / 2 + 4 + idx * step
        return x, BY0 + BH - CH / 2 - 4 - idx * step

    # ------------------------------------------------------------------ drawing
    def checker(self, x, y, color, lifted=False):
        cv = self.cv
        r = CH / 2 - 2
        sh = 7 if lifted else 3
        cv.create_oval(x - r + sh, y - r + sh, x + r + sh, y + r + sh, fill="#120a05", outline="")
        pal = IVORY if color == "w" else EBONY
        cv.create_oval(x - r, y - r, x + r, y + r, fill=pal[0], outline="#000000" if color == "k" else "#9c927c",
                       width=1.5)
        for k, rr in enumerate((0.86, 0.70, 0.50)):
            cv.create_oval(x - r * rr - 2, y - r * rr - 3, x + r * rr - 2, y + r * rr - 3, fill=pal[k + 1], outline="")
        cv.create_oval(x - r * 0.55, y - r * 0.55, x + r * 0.55, y + r * 0.55,
                       outline="#bdb39b" if color == "w" else "#55555c", width=2)

    def die(self, x, y, v):
        cv = self.cv
        s = 30
        cv.create_rectangle(x - s + 5, y - s + 6, x + s + 5, y + s + 6, fill="#120a05", outline="")
        cv.create_rectangle(x - s, y - s, x + s, y + s, fill="#fbfbf7", outline="#c9c4b4", width=2)
        cv.create_rectangle(x - s + 3, y - s + 3, x + s - 3, y - s + 12, fill="#ffffff", outline="")
        pips = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
                4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
                6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}[v]
        for a, c in pips:
            cv.create_oval(x + a * 15 - 6, y + c * 15 - 6, x + a * 15 + 6, y + c * 15 + 6, fill="#b3161b" if v == 1
                           else "#1b1b1b", outline="")

    def draw(self, banner=None):
        cv = self.cv
        cv.delete("all")
        # top bar: names, score, win meter
        cv.create_rectangle(0, 0, W, TOPBAR, fill="#1a110a", outline="")
        self.checker(44, TOPBAR / 2, "w")
        cv.create_text(84, TOPBAR / 2 - 10, text=self.names[0], anchor="w", fill="white", font=("Segoe UI", self.fs(17), "bold"))
        cv.create_text(84, TOPBAR / 2 + 14, text=f"score {self.score[0]}", anchor="w", fill="#bfb6a3",
                       font=("Segoe UI", self.fs(11)))
        self.checker(W - 44, TOPBAR / 2, "k")
        cv.create_text(W - 84, TOPBAR / 2 - 10, text=self.names[1], anchor="e", fill="white",
                       font=("Segoe UI", self.fs(17), "bold"))
        cv.create_text(W - 84, TOPBAR / 2 + 14, text=f"score {self.score[1]}", anchor="e", fill="#bfb6a3",
                       font=("Segoe UI", self.fs(11)))
        mx0, mx1, my = W / 2 - 240, W / 2 + 240, TOPBAR / 2 + 6
        cv.create_rectangle(mx0, my - 9, mx1, my + 9, fill="#2d2d2d", outline="#5a5a5a")
        cv.create_rectangle(mx0, my - 9, mx0 + (mx1 - mx0) * self.win, my + 9, fill="#f1ead8", outline="")
        cv.create_text(W / 2, my - 24, text=f"{self.meter_label()}  {100 * self.win:.0f}%", fill=GOLD,
                       font=("Segoe UI", self.fs(11), "bold"))
        # frame and felt
        cv.create_rectangle(FRAME - 6, TOPBAR + 8, BX0 + BW + TRAY + 26, H - BOT_CAP - 8, fill=WOOD, outline="#24150a",
                            width=3)
        cv.create_rectangle(BX0, BY0, BX0 + 6 * PW, BY0 + BH, fill=FELT, outline=FELT2, width=3)
        cv.create_rectangle(BX0 + 6 * PW + BAR, BY0, BX0 + BW, BY0 + BH, fill=FELT, outline=FELT2, width=3)
        cv.create_rectangle(BX0 + 6 * PW + 6, BY0 - 10, BX0 + 6 * PW + BAR - 6, BY0 + BH + 10, fill=WOOD2,
                            outline="#24150a", width=2)
        cv.create_rectangle(BX0 + BW + 12, BY0, BX0 + BW + TRAY, BY0 + BH, fill="#2a180b", outline="#1a0e06", width=2)
        for p in range(1, 25):
            x = _px(p)
            col = PT_A if p % 2 else PT_B
            h = BH * 0.43
            if p >= 13:
                cv.create_polygon(x - PW / 2 + 4, BY0, x + PW / 2 - 4, BY0, x, BY0 + h, fill=col, outline="")
            else:
                cv.create_polygon(x - PW / 2 + 4, BY0 + BH, x + PW / 2 - 4, BY0 + BH, x, BY0 + BH - h, fill=col,
                                  outline="")
            cv.create_text(x, BY0 + (-14 if p >= 13 else BH + 14), text=str(p), fill="#c9b28a",
                           font=("Segoe UI", self.fs(9)))
        # checkers
        b = self.white
        for p in range(1, 25):
            n = int(abs(b[p]))
            if n:
                col = "w" if b[p] > 0 else "k"
                for i in range(n):
                    x, y = self.slot(p, col, i)
                    self.checker(x, y, col)
        for col, n in (("w", int(b[25])), ("k", int(b[0]))):
            for i in range(n):
                x, y = self.slot(("bar", col), col, i)
                self.checker(x, y, col)
        for col in ("w", "k"):
            mine = int(sum(x for x in b[1:25] if x > 0) + b[25]) if col == "w" else \
                int(sum(-x for x in b[1:25] if x < 0) + b[0])
            for i in range(15 - mine):
                x, y = self.slot(("off", col), col, i)
                cv.create_rectangle(x - 30, y - 6, x + 30, y + 6, fill=IVORY[2] if col == "w" else EBONY[2],
                                    outline="#000000")
        # dice on the mover's side
        if self.dice:
            cx = BX0 + 9 * PW + BAR if self.mover == 0 else BX0 + 3 * PW
            self.die(cx - 40, BY0 + BH / 2, self.dice[0])
            self.die(cx + 40, BY0 + BH / 2, self.dice[1])
        if self.sel is not None:
            for t in self.targets:
                if t == 0:
                    x, y = BX0 + BW + TRAY / 2 + 6, BY0 + BH / 2
                    cv.create_rectangle(x - 34, y - 60, x + 34, y + 60, outline=GOLD, width=4)
                else:
                    x, y = self.slot(t, "w", max(self.count(self.cur, t), 0))
                    cv.create_oval(x - 14, y - 14, x + 14, y + 14, fill=GOLD, outline="#7a5a10", width=2)
            n = self.count(self.cur, self.sel)
            x, y = self.slot(("bar", "w"), "w", n - 1) if self.sel == 25 else self.slot(self.sel, "w", n - 1)
            cv.create_oval(x - CH / 2 - 3, y - CH / 2 - 3, x + CH / 2 + 3, y + CH / 2 + 3, outline=GOLD, width=5)
        if self.flying:
            x, y, col = self.flying
            self.checker(x, y, col, lifted=True)
        # caption
        cv.create_rectangle(0, H - BOT_CAP, W, H, fill="#1a110a", outline="")
        cv.create_text(W / 2, H - BOT_CAP / 2, text=self.caption, fill="white", font=("Segoe UI", self.fs(15)))
        if banner:
            cv.create_rectangle(W / 2 - 330, H / 2 - 50, W / 2 + 330, H / 2 + 50, fill="#1a110a", outline=GOLD, width=3)
            cv.create_text(W / 2, H / 2, text=banner, fill=GOLD, font=("Segoe UI", self.fs(26), "bold"))
        if self.S < 1.0:
            cv.scale("all", 0, 0, self.S, self.S)

    def meter_label(self):
        return f"{self.names[0]} winning chances"

    def fs(self, n):
        return max(7, int(round(n * self.S)))


def main(opp="heuristic", games=3, pace=1.0, ply=1):
    root = tk.Tk()
    root.configure(bg="#2b1a0e")
    root.geometry("+0+0")
    Demo(root, opp=opp, games=games, pace=pace, ply=ply)
    root.mainloop()


# ---------------------------------------------------------------------- human play
def single_steps(b, d):
    """Single-die moves for the player on roll: list of (src, dst, new_board); dst 0 = borne off."""
    out = []
    srcs = [25] if b[25] > 0 else [p for p in range(24, 0, -1) if b[p] > 0]
    can_off = b[25] == 0 and not any(b[p] > 0 for p in range(7, 25))
    high = max([p for p in range(1, 7) if b[p] > 0], default=0)
    for src in srcs:
        dst = src - d
        nb = b.copy()
        if dst >= 1:
            if b[dst] < -1:
                continue
            nb[src] -= 1
            if b[dst] == -1:
                nb[dst] = 0
                nb[0] += 1
            nb[dst] += 1
        else:
            if not can_off or (dst < 0 and src != high):
                continue
            nb[src] -= 1
            dst = 0
        out.append((src, dst, nb))
    return out


def all_sequences(b, d1, d2, finals):
    """Every step order that ends in one of the legal final boards."""
    keys = {f.tobytes() for f in finals}
    seqs = set()
    orders = [[d1] * 4] if d1 == d2 else [[d1, d2], [d2, d1]]

    def rec(cur, dice, path):
        nxt = single_steps(cur, dice[0]) if dice else []
        if not nxt:
            if cur.tobytes() in keys:
                seqs.add(tuple(path))
            return
        for src, dst, nb in nxt:
            rec(nb, dice[1:], path + [(src, dst)])
        if cur.tobytes() in keys:  # stopping early can be legal only if it is a legal final board
            seqs.add(tuple(path))
    for o in orders:
        rec(b.copy(), o, [])
    return [list(q) for q in seqs]


class EngineOpponent:
    def __init__(self, engine, ply):
        self.engine, self.ply, self.name, self.last_win = engine, ply, "bgengine", 0.5

    def choose(self, b, d1, d2):
        c = self.engine.best_move(b, d1, d2, ply=self.ply)
        self.last_win = float(c.probs[0])
        return c.board


class Play(Demo):
    """You play the ivory checkers against the engine. Click a checker, then where it goes.
    Right-click (or Backspace) undoes this turn's moves. After each of your moves the
    caption says what the engine would have played and how much equity the difference costs."""

    def setup(self):
        self.human = True
        self.names = ["You", "bgengine"]
        self.opp = EngineOpponent(self.engine, self.ply)
        self.waiting = False
        self.games_left = 10 ** 6
        self.cv.bind("<Button-1>", self.click)
        self.cv.bind("<Button-3>", lambda e: self.undo())
        self.root.bind("<BackSpace>", lambda e: self.undo())

    def meter_label(self):
        return "Your winning chances"

    def start_human(self, boards, moves):
        self.turn_start = self.b.copy()
        self.cur = self.b.copy()
        self.white = self.cur.copy()
        self.h_boards, self.h_moves = boards, moves
        self.seqs = all_sequences(self.b, *self.dice, boards)
        self.played = []
        self.sel, self.targets = None, []
        self.waiting = True
        self.caption = (f"You rolled {self.dice[0]}-{self.dice[1]}: click a checker, then where to move it  "
                        f"(right-click = undo)")
        self.draw()

    def options(self):
        k = len(self.played)
        return {q[k] for q in self.seqs if len(q) > k and q[:k] == self.played}

    def hit_point(self, e):
        x, y = e.x / self.S, e.y / self.S
        if x > BX0 + BW + 8:
            return 0
        bx = BX0 + 6 * PW
        if bx <= x <= bx + BAR:
            return 25
        for p in range(1, 25):
            if abs(x - _px(p)) < PW / 2 and ((p >= 13) == (y < BY0 + BH / 2)):
                return p
        return None

    def click(self, e):
        if not self.waiting:
            return
        p = self.hit_point(e)
        opts = self.options()
        if self.sel is not None and p in self.targets:
            return self.apply((self.sel, p))
        srcs = {s for s, _ in opts}
        if p in srcs:
            dsts = sorted({d for s, d in opts if s == p}, reverse=True)
            if len(dsts) == 1:
                return self.apply((p, dsts[0]))
            self.sel, self.targets = p, dsts
        else:
            self.sel, self.targets = None, []
        self.draw()

    def apply(self, step):
        src, dst = step
        nb = self.cur.copy()
        nb[src] -= 1
        if dst >= 1:
            if nb[dst] == -1:
                nb[dst] = 0
                nb[0] += 1
            nb[dst] += 1
        self.cur = nb
        self.white = nb.copy()
        self.played.append(step)
        self.sel, self.targets = None, []
        if not self.options():
            self.finish()
        else:
            self.draw()

    def undo(self):
        if not self.waiting:
            return
        self.cur = self.turn_start.copy()
        self.white = self.cur.copy()
        self.played, self.sel, self.targets = [], None, []
        self.draw()

    def finish(self):
        self.waiting = False
        b, after = self.turn_start, self.cur
        i = next(k for k in range(len(self.h_boards)) if np.array_equal(self.h_boards[k], after))
        mine = hit_marks(b, self.h_moves[i])
        cands = self.engine.analyze_move(b, *self.dice, ply=self.ply)
        best = cands[0]
        me = next((c for c in cands if np.array_equal(c.board, after)), None)
        self.win = float(me.probs[0]) if me is not None else self.win
        if me is None or np.array_equal(best.board, after):
            verdict = "the engine agrees"
        else:
            verdict = f"engine prefers {best.text} (you lost {best.equity - me.equity:.3f})"
        self.caption = f"You played {self.dice[0]}-{self.dice[1]}: {mine}  -  {verdict}"
        self.after = after
        self.draw()
        self.root.after(1200, self.end_turn)


def play_main(ply=1, pace=0.8):
    root = tk.Tk()
    root.configure(bg="#2b1a0e")
    root.geometry("+0+0")
    Play(root, opp="heuristic", games=1, pace=pace, ply=ply)
    root.mainloop()
