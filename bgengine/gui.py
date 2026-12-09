"""Local graphical interface (tkinter, no extra dependencies).

    python -m bgengine gui [--model path]

You play the white checkers, moving from your 24-point (top right) to your
1-point (bottom right) and bearing off to the tray on the right. Click a
checker, then click its destination (only legal steps are accepted; possible
destinations are highlighted). Right-click a checker to move it by the
larger die automatically.
"""
import copy
import glob
import os
import queue
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import numpy as np

from .board import pip_counts, flip
from .cube import CubeState, CENTER, ME, OPP
from .engine import Engine, hit_marks
from .bot import Bot
from .session import Session, player_info
from .movegen import _dest
from .posid import to_position_id, parse_position

W = 46          # point width
BARW = 46
TRAYW = 56
H = 520
MARGIN = 16
CH = 40         # checker diameter
LEFT = MARGIN
BOARD_W = 12 * W + BARW
CANVAS_W = LEFT + BOARD_W + TRAYW + MARGIN
CANVAS_H = H + 2 * MARGIN
TOP = MARGIN
BOT = MARGIN + H

C_BG = "#2e4a3a"
C_BOARD = "#d9c7a0"
C_PT1 = "#8b3a2f"
C_PT2 = "#3d5c74"
C_ME = "#f5f2ea"
C_OPP = "#2b2b2b"
C_HL = "#f2c14e"
C_SEL = "#4cc9f0"

HUMAN, ENGINE = 0, 1
SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "games")


def _apply_step(b, src, d):
    dest = _dest(b, src, d)
    if dest == -99:
        return None, None
    nb = b.copy()
    nb[src] -= 1
    if dest >= 1:
        if nb[dest] == -1:
            nb[dest] = 0
            nb[0] += 1
        nb[dest] += 1
    return nb, dest


def _reachable(b, dice, finals, memo):
    """Can some sequence using the remaining dice reach a final legal play?"""
    key = (b.tobytes(), tuple(sorted(dice)))
    if key in memo:
        return memo[key]
    ok = b.tobytes() in finals
    if not ok:
        for i, d in enumerate(dice):
            for src in range(25, 0, -1):
                nb, _ = _apply_step(b, src, d)
                if nb is not None and _reachable(nb, dice[:i] + dice[i + 1:], finals, memo):
                    ok = True
                    break
            if ok:
                break
    memo[key] = ok
    return ok


class App:
    def __init__(self, root, model=None, save_dir=SAVE_DIR):
        self.save_dir = save_dir
        self.session = None
        self.arrows = None
        self.editing = None          # board being set up by hand, or None
        self.root = root
        root.title("bgengine - local backgammon")
        self.engine = Engine(model)
        self.ply = tk.IntVar(value=1)
        self.match_len = tk.IntVar(value=0)
        self.jacoby = tk.BooleanVar(value=True)
        self.q = queue.Queue()
        self.busy = False
        self._build()
        self.start()
        self.root.after(50, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        outer = ttk.Frame(self.root, padding=6)
        outer.pack(fill="both", expand=True)
        self.cv = tk.Canvas(outer, width=CANVAS_W, height=CANVAS_H, bg=C_BG, highlightthickness=0)
        self.cv.grid(row=0, column=0, rowspan=2, sticky="n")
        self.cv.bind("<Button-1>", self.on_click)
        self.cv.bind("<Button-3>", self.on_right_click)

        side = ttk.Frame(outer, padding=(8, 0))
        side.grid(row=0, column=1, sticky="nsew")
        r = 0
        ttk.Label(side, text="Match length (0 = money)").grid(row=r, column=0, sticky="w")
        ttk.Spinbox(side, from_=0, to=25, width=5, textvariable=self.match_len).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Checkbutton(side, text="Jacoby rule (money games)", variable=self.jacoby).grid(row=r, column=0, sticky="w")
        r += 1
        ttk.Label(side, text="Engine strength (ply)").grid(row=r, column=0, sticky="w")
        ttk.Combobox(side, values=[0, 1, 2], width=4, textvariable=self.ply, state="readonly").grid(
            row=r, column=1, sticky="w")
        r += 1
        bf = ttk.Frame(side)
        bf.grid(row=r, column=0, columnspan=2, pady=6, sticky="w")
        self.buttons = {}
        for i, (name, cmd) in enumerate([
            ("New", self.new_game), ("Roll", self.human_roll), ("Double", self.human_double),
            ("Done", self.human_done), ("Undo step", self.undo_step), ("Undo turn", self.undo_turn),
            ("Hint", self.hint), ("Cube?", self.cube_hint), ("Resign", self.human_resign), ("Stats", self.show_stats), ("Edit", self.toggle_edit),
        ]):
            b = ttk.Button(bf, text=name, command=cmd, width=10)
            b.grid(row=i // 4, column=i % 4, padx=2, pady=2)
            self.buttons[name] = b
        r += 1
        pf = ttk.Frame(side)
        pf.grid(row=r, column=0, columnspan=2, sticky="we")
        ttk.Label(pf, text="Position ID / XGID").pack(side="left")
        self.pos_entry = ttk.Entry(pf, width=34)
        self.pos_entry.pack(side="left", padx=4)
        ttk.Button(pf, text="Analyze", command=self.analyze_entry).pack(side="left")
        r += 1
        af = ttk.Frame(side)
        af.grid(row=r, column=0, columnspan=2, sticky="w", pady=2)
        self.an = {k: tk.StringVar(value=v) for k, v in
                   (("dice", ""), ("length", "0"), ("score", "0 0"), ("cube", "1"), ("owner", "center"))}
        self.an_crawford = tk.BooleanVar(value=False)
        for i, (key, label, width) in enumerate((("dice", "Dice", 4), ("length", "Match", 3),
                                                  ("score", "Score you opp", 6), ("cube", "Cube", 3))):
            ttk.Label(af, text=label).grid(row=0, column=2 * i, padx=(4, 1))
            ttk.Entry(af, width=width, textvariable=self.an[key]).grid(row=0, column=2 * i + 1)
        ttk.Label(af, text="Cube owner").grid(row=1, column=0, columnspan=2)
        ttk.Combobox(af, values=["center", "me", "opp"], width=6, textvariable=self.an["owner"],
                     state="readonly").grid(row=1, column=2, columnspan=2)
        ttk.Checkbutton(af, text="Crawford game", variable=self.an_crawford).grid(row=1, column=4, columnspan=3)
        r += 1
        self.status = ttk.Label(side, text="", wraplength=380, foreground="#204060")
        self.status.grid(row=r, column=0, columnspan=2, sticky="w", pady=4)
        r += 1
        self.out = tk.Text(side, width=58, height=26, font=("Consolas", 9), wrap="none")
        self.out.grid(row=r, column=0, columnspan=2, sticky="nsew")
        side.rowconfigure(r, weight=1)

    # ------------------------------------------------------------------ game flow
    def start(self):
        """Resume the latest unfinished saved game, else start a new one."""
        for path in sorted(glob.glob(os.path.join(self.save_dir, "gui_*.json")), reverse=True)[:1]:
            try:
                s = Session.load(path)
            except (OSError, ValueError, KeyError, TypeError) as e:
                self.log(f"Could not resume {path}: {e}")
                break
            if not s.done:
                self.session, self.match, self.g = s, s.match, s.game
                self.match_len.set(s.match.length)
                self.jacoby.set(s.match.jacoby)
                self.snapshots, self.partial, self.sel = [], None, None
                self.log(f"--- resumed {os.path.basename(path)} ---")
                self.after_state_change()
                return
        self.new_game()

    def new_game(self, keep_match=False):
        if keep_match:
            self.session.start_next()
        else:
            path = os.path.join(self.save_dir, f"gui_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**9:09d}.json")
            try:
                self.session = Session.new(
                    path, length=int(self.match_len.get()), jacoby=self.jacoby.get(),
                    players=[{"name": "human"}, player_info("bgengine", self.engine, int(self.ply.get()))])
            except (ValueError, tk.TclError) as e:
                messagebox.showerror("New game", str(e))
                return
        self.match, self.g = self.session.match, self.session.game
        self.snapshots = []
        self.partial = None
        self.sel = None
        self.log(f"--- new game ({'money' if not self.match.length else f'{self.match.length}-point match, score {self.match.score[0]}-{self.match.score[1]}'}) ---")
        self.log(f"Opening roll {self.g.dice[0]}-{self.g.dice[1]}: {'you' if self.g.turn == HUMAN else 'engine'} start.")
        self.after_state_change()

    def after_state_change(self):
        g = self.g
        self.session.game, self.session.match = g, g.match
        self.session.save()
        if g.winner is not None:
            who = "You" if g.winner == HUMAN else "Engine"
            kind = {1: "a single game", 2: "a gammon", 3: "a backgammon"}[g.result_kind]
            self.log(f"{who} won {kind}: {g.points} point(s).")
            self.redraw()
            if self.match.length and self.match.over:
                self.set_status(f"Match over {self.match.score[0]}-{self.match.score[1]}. Press New.")
            elif self.match.length:
                self.set_status(f"Score {self.match.score[0]}-{self.match.score[1]}. Next game starting.")
                self.root.after(1200, lambda: self.new_game(keep_match=True))
            else:
                self.set_status("Game over. Press New.")
            return
        if g.turn == ENGINE:
            self.redraw()
            self.engine_turn()
            return
        if g.dice is not None and self.partial is None:
            self.start_human_move()
        self.redraw()
        if g.dice is None:
            self.set_status("Your turn: Roll" + (" or Double." if g.may_double() else "."))

    def start_human_move(self):
        g = self.g
        self.snapshots.append(copy.deepcopy(g))
        boards, moves = g.legal()
        self.finals = {x.tobytes() for x in boards}
        self.final_boards = boards
        self.partial = g.board.copy()
        self.steps = []
        d1, d2 = g.dice
        self.dice_left = [d1] * 4 if d1 == d2 else [d1, d2]
        self.memo = {}
        if len(boards) == 1 and np.array_equal(boards[0], g.board):
            self.set_status(f"You rolled {d1}-{d2}: no legal move.")
            self.root.after(900, self.human_done)
        else:
            self.set_status(f"You rolled {d1}-{d2}. Click a checker, then its destination.")

    def human_roll(self):
        g = self.g
        if self.busy or g.winner is not None or g.turn != HUMAN or g.dice is not None:
            return
        g.roll(self.session.next_dice(g))
        self.log(f"You roll {g.dice[0]}-{g.dice[1]}.")
        self.after_state_change()

    def human_double(self):
        g = self.g
        if self.busy or g.turn != HUMAN or not g.may_double():
            return
        bot = Bot(self.engine, ply=int(self.ply.get()), cube_ply=int(self.ply.get()))
        g.double()
        answer = bot.respond(g)
        said = {"take": "takes", "drop": "passes", "beaver": "beavers"}[answer]
        self.log(f"You double to {g.cube_value * 2}. Engine {said}.")
        getattr(g, answer)()
        self.after_state_change()

    def human_resign(self):
        g = self.g
        if self.busy or g.winner is not None or g.turn != HUMAN:
            return
        kind = simpledialog.askinteger("Resign", "Resign how much?\n1 single, 2 gammon, 3 backgammon",
                                       minvalue=1, maxvalue=3, parent=self.root)
        if kind is None:
            return
        if not Bot(self.engine).accepts_resignation(g, HUMAN, kind):
            self.set_status("Engine refuses: it can still win more than that.")
            return
        self.log("You resign.")
        self.partial = None
        g.resign(HUMAN, kind)
        self.after_state_change()

    def human_done(self):
        g = self.g
        if self.partial is None or g.turn != HUMAN:
            return
        if self.partial.tobytes() not in self.finals:
            self.set_status("That play is not complete: you must use as many dice as possible.")
            return
        txt = self._steps_text()
        g.play(self.partial, txt)
        self.log(f"You play {txt}")
        self.partial = None
        self.after_state_change()

    def _steps_text(self):
        b = self.snapshots[-1].board if self.snapshots else self.g.board
        mv = np.full((4, 2), -1, dtype=np.int8)
        for i, (s, t) in enumerate(self.steps):
            mv[i] = (s, t)
        return hit_marks(b, mv)

    def undo_step(self):
        if self.partial is None or not self.steps:
            return
        start = self.snapshots[-1].board.copy()
        steps = self.steps[:-1]
        d1, d2 = self.g.dice
        self.dice_left = [d1] * 4 if d1 == d2 else [d1, d2]
        self.partial, self.steps = start, []
        for s, t in steps:
            self._do_step(s, (s - t) if t > 0 else None, t)
        self.redraw()

    def undo_turn(self):
        if self.busy or len(self.snapshots) < (2 if self.partial is not None else 1):
            return
        if self.partial is not None:
            self.snapshots.pop()
        g = self.snapshots.pop()
        self.g, self.match = g, g.match
        self.partial = None
        self.log("(undo: back to your previous turn)")
        self.after_state_change()

    # ------------------------------------------------------------------ engine
    def engine_turn(self):
        self.busy = True
        g = self.g
        ply = int(self.ply.get())
        bot = Bot(self.engine, ply=ply, cube_ply=ply)
        g_copy = copy.deepcopy(g)

        def work():
            try:
                kind = bot.resigns(g_copy) if g_copy.dice is None else 0
                if kind:
                    self.q.put(("resign", kind))
                    return
                dbl, d = bot.wants_to_double(g_copy)
                if dbl:
                    self.q.put(("double", d))
                    return
                if g_copy.dice is None:
                    g_copy.roll(self.session.next_dice(g_copy))
                c = bot.choose(g_copy)
                self.q.put(("move", (g_copy.dice, c)))
            except Exception as e:  # surface errors instead of hanging
                self.q.put(("error", e))

        self.set_status("Engine thinking...")
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                g = self.g
                if kind == "error":
                    self.busy = False
                    messagebox.showerror("Engine error", str(data))
                elif kind == "resign":
                    self.busy = False
                    self.log("Engine resigns: it can no longer win.")
                    g.resign(ENGINE, data)
                    self.after_state_change()
                elif kind == "double":
                    self.busy = False
                    g.double()
                    ans = messagebox.askyesno("Double", f"Engine doubles to {g.cube_value * 2}.\n"
                                              f"({data.action})\n\nTake?")
                    self.log(f"Engine doubles to {g.cube_value * 2}; you {'take' if ans else 'pass'}.")
                    if ans:
                        g.take()
                        self.after_state_change()
                    else:
                        g.drop()
                        self.after_state_change()
                elif kind == "move":
                    self.busy = False
                    dice, c = data
                    if g.dice is None:
                        g.roll(dice)
                    g.play(c.board, c.text)
                    self.log(f"Engine rolls {dice[0]}-{dice[1]}, plays {c.text}  (eq {c.equity:+.3f})")
                    self.after_state_change()
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    # ------------------------------------------------------------------ analysis
    def hint(self):
        g = self.g
        if g.turn != HUMAN or g.dice is None:
            self.cube_hint()
            return
        b = g.board
        cands = Bot(self.engine, ply=max(1, int(self.ply.get()))).analyze(g)
        self.arrows = (g.board.tobytes(), g.dice, [(int(a), int(b)) for a, b in cands[0].move if a >= 0])
        self.redraw()
        self.out.delete("1.0", "end")
        self.out.insert("end", f"Hint for {g.dice[0]}-{g.dice[1]}  (Position ID {to_position_id(b)})\n\n")
        self.out.insert("end", self.engine.explain(b, cands, n=6))

    def show_stats(self):
        from .review import collect, format_report
        self.set_status("Reviewing saved games...")
        self.root.update_idletasks()
        rows, skipped = collect(self.save_dir, self.engine, 0)
        self.out.delete("1.0", "end")
        self.out.insert("end", format_report(rows, skipped, 0))
        self.set_status("")

    def cube_hint(self):
        g = self.g
        b = g.board_for(HUMAN)
        p, d = self.engine.cube(b, g.cube_state(HUMAN), ply=max(1, int(self.ply.get())))
        self.out.delete("1.0", "end")
        self.out.insert("end", self._cube_text(p, d))

    def _cube_text(self, p, d):
        return (f"Cube analysis (you on roll)\n"
                f"win {100*p[0]:.1f}%  gammon {100*p[1]:.1f}%  bg {100*p[2]:.1f}%\n"
                f"lose gammon {100*p[3]:.1f}%  lose bg {100*p[4]:.1f}%\n\n"
                f"No double   {d.nd:+.4f} {d.units}\nDouble/take {d.dt:+.4f}\nDouble/pass {d.dp:+.4f}\n\n"
                f"=> {d.action}; opponent should {'take' if d.take else 'pass'}\n"
                + "\n".join("note: " + n for n in d.notes)
                + "\n(Janowski cube model on the network's cubeless probabilities)")

    def _analysis_inputs(self):
        """(board, cube state, dice or None) from the analysis fields."""
        text = self.pos_entry.get().strip()
        if text.upper().startswith("XGID="):
            from .xgid import from_xgid
            p = from_xgid(text)
            return p.board, p.cube, p.dice
        b = parse_position(text)
        digits = [int(c) for c in self.an["dice"].get() if c.isdigit()]
        if digits and len(digits) != 2:
            raise ValueError("dice: give two numbers, or leave empty for the cube decision")
        length = int(self.an["length"].get() or 0)
        owner = {"center": CENTER, "me": ME, "opp": OPP}[self.an["owner"].get()]
        kw = {}
        if length:
            mine, theirs = (int(x) for x in self.an["score"].get().replace("-", " ").split())
            away = (length - mine, length - theirs)
            crawford = self.an_crawford.get()
            kw = dict(match_length=length, my_away=away[0], opp_away=away[1], crawford=crawford,
                      post_crawford=not crawford and 1 in away)
        cs = CubeState(value=int(self.an["cube"].get() or 1), owner=owner,
                       jacoby=not length and self.jacoby.get(), **kw)
        return b, cs, tuple(digits) or None

    def analyze_entry(self):
        try:
            b, cs, dice = self._analysis_inputs()
            text = self.engine.report(b, cs, dice, ply=max(1, int(self.ply.get())))
        except (ValueError, KeyError) as e:
            messagebox.showerror("Position", f"Could not analyze: {e}")
            return
        mp, op = pip_counts(b)
        self.out.delete("1.0", "end")
        self.out.insert("end", f"Position {to_position_id(b)}  pips {mp} vs {op}\n\n{text}")

    # ------------------------------------------------------------------ input
    def _point_at(self, x, y):
        if x > LEFT + BOARD_W:
            return 0  # tray = bear off
        c = None
        xx = x - LEFT
        if xx < 6 * W:
            c = int(xx // W)
        elif xx < 6 * W + BARW:
            return 25  # bar
        else:
            c = 6 + int((xx - 6 * W - BARW) // W)
        if c is None or c > 11:
            return None
        if y < TOP + H / 2:
            return 13 + c
        return 12 - c

    # ------------------------------------------------------------------ position editor
    def toggle_edit(self):
        """Set up any position by hand. White is the player on roll."""
        if self.editing is None:
            self.editing = np.array(self.partial if self.partial is not None else self.g.board_for(HUMAN),
                                    dtype=np.int8)
            self.set_status("Editing: left-click adds a white checker, right-click a black one; clicking the "
                            "other colour removes one. Click the tray to clear. Press Edit to return to the game.")
            self._publish_edit()
        else:
            self.editing = None
            self.set_status("")
        self.redraw()

    def _edit_click(self, ev, side):
        p = self._point_at(ev.x, ev.y)
        if p is None:
            return
        b = self.editing
        if p == 0:
            b[:] = 0
        else:
            mine = int(b[25]) + sum(int(x) for x in b[1:25] if x > 0)
            theirs = int(b[0]) + sum(-int(x) for x in b[1:25] if x < 0)
            free = 15 - (mine if side > 0 else theirs)
            if p == 25:                                  # the bar: add, wrapping back to none
                i = 25 if side > 0 else 0
                b[i] = b[i] + 1 if free > 0 else 0
            elif b[p] * side < 0:
                b[p] += side
            elif free > 0:
                b[p] += side
        self._publish_edit()
        self.redraw()

    def _publish_edit(self):
        self.pos_entry.delete(0, "end")
        self.pos_entry.insert(0, to_position_id(self.editing))

    def on_click(self, ev):
        if self.editing is not None:
            self._edit_click(ev, 1)
            return
        if self.partial is None or self.busy:
            return
        p = self._point_at(ev.x, ev.y)
        if p is None:
            return
        if self.sel is None:
            if p == 0:
                return
            if (p == 25 and self.partial[25] > 0) or (1 <= p <= 24 and self.partial[p] > 0):
                self.sel = p
                self.redraw()
            return
        src = self.sel
        self.sel = None
        if p == src:
            self.redraw()
            return
        moved = False
        for d in sorted(set(self.dice_left), reverse=True):
            nb, dest = _apply_step(self.partial, src, d)
            if nb is not None and (dest == p or (p == 0 and dest == 0)):
                if self._try_step(src, d):
                    moved = True
                    break
        if not moved:
            # allow combined moves with one checker (e.g. 13 -> 8 with 3+2)
            moved = self._try_combined(src, p)
        if not moved:
            self.set_status("Not a legal destination.")
        self.redraw()

    def on_right_click(self, ev):
        if self.editing is not None:
            self._edit_click(ev, -1)
            return
        if self.partial is None or self.busy:
            return
        p = self._point_at(ev.x, ev.y)
        if p is None or p == 0:
            return
        for d in sorted(set(self.dice_left), reverse=True):
            if self._try_step(p, d):
                break
        self.redraw()

    def _try_step(self, src, d):
        nb, dest = _apply_step(self.partial, src, d)
        if nb is None:
            return False
        rest = list(self.dice_left)
        rest.remove(d)
        if not _reachable(nb, rest, self.finals, self.memo):
            return False
        self._do_step(src, d, dest)
        if self.partial.tobytes() in self.finals:
            self.root.after(150, self.human_done)
        return True

    def _do_step(self, src, d, dest):
        if d is None:
            d = src  # bear-off replay from undo: find the die used
            for x in sorted(self.dice_left):
                nb, de = _apply_step(self.partial, src, x)
                if nb is not None and de == dest:
                    d = x
                    break
        nb, de = _apply_step(self.partial, src, d)
        self.partial = nb
        self.dice_left.remove(d)
        self.steps.append((src, de))

    def _try_combined(self, src, target):
        import itertools
        for k in range(2, len(self.dice_left) + 1):
            for combo in itertools.permutations(self.dice_left, k):
                saved = (self.partial.copy(), list(self.dice_left), list(self.steps))
                cur = src
                ok = True
                for d in combo:
                    if not self._try_step_noauto(cur, d):
                        ok = False
                        break
                    cur = self.steps[-1][1]
                    if cur == 0:
                        break
                if ok and cur == target:
                    if self.partial.tobytes() in self.finals:
                        self.root.after(150, self.human_done)
                    return True
                self.partial, self.dice_left, self.steps = saved
        return False

    def _try_step_noauto(self, src, d):
        nb, dest = _apply_step(self.partial, src, d)
        if nb is None:
            return False
        rest = list(self.dice_left)
        rest.remove(d)
        if not _reachable(nb, rest, self.finals, self.memo):
            return False
        self._do_step(src, d, dest)
        return True

    def _targets(self):
        if self.sel is None or self.partial is None:
            return set()
        out = set()
        for d in set(self.dice_left):
            nb, dest = _apply_step(self.partial, self.sel, d)
            if nb is not None:
                rest = list(self.dice_left); rest.remove(d)
                if _reachable(nb, rest, self.finals, self.memo):
                    out.add(dest)
        return out

    # ------------------------------------------------------------------ drawing
    def _px(self, p):
        """x centre of human point p (1..24)."""
        c = (p - 13) if p >= 13 else (12 - p)
        x = LEFT + c * W + (BARW if c >= 6 else 0)
        return x + W / 2

    def redraw(self):
        cv = self.cv
        cv.delete("all")
        cv.create_rectangle(LEFT, TOP, LEFT + BOARD_W, BOT, fill=C_BOARD, outline="")
        cv.create_rectangle(LEFT + 6 * W, TOP, LEFT + 6 * W + BARW, BOT, fill="#6b4f2f", outline="")
        cv.create_rectangle(LEFT + BOARD_W + 4, TOP, LEFT + BOARD_W + TRAYW, BOT, fill="#5a4026", outline="")
        targets = self._targets()
        for p in range(1, 25):
            x = self._px(p)
            top = p >= 13
            col = C_PT1 if p % 2 else C_PT2
            if p in targets:
                col = C_HL
            if top:
                cv.create_polygon(x - W / 2 + 2, TOP, x + W / 2 - 2, TOP, x, TOP + H * 0.40, fill=col, outline="")
                cv.create_text(x, TOP - 8, text=str(p), fill="white", font=("Arial", 8))
            else:
                cv.create_polygon(x - W / 2 + 2, BOT, x + W / 2 - 2, BOT, x, BOT - H * 0.40, fill=col, outline="")
                cv.create_text(x, BOT + 8, text=str(p), fill="white", font=("Arial", 8))
        g = self.g
        b = self.partial if self.partial is not None else g.board_for(HUMAN)
        if self.editing is not None:
            b = self.editing
        for p in range(1, 25):
            n = int(b[p])
            if n == 0:
                continue
            color = C_ME if n > 0 else C_OPP
            self._stack(self._px(p), p >= 13, abs(n), color, selected=(self.sel == p))
        bx = LEFT + 6 * W + BARW / 2
        if b[25]:
            self._stack(bx, False, int(b[25]), C_ME, offset=H * 0.18, selected=(self.sel == 25))
        if b[0]:
            self._stack(bx, True, int(b[0]), C_OPP, offset=H * 0.18)
        mine_off = 15 - int(sum(x for x in b[1:25] if x > 0) + b[25])
        opp_off = 15 - int(sum(-x for x in b[1:25] if x < 0) + b[0])
        tx = LEFT + BOARD_W + TRAYW / 2 + 2
        if 0 in targets:
            cv.create_rectangle(LEFT + BOARD_W + 4, BOT - 120, LEFT + BOARD_W + TRAYW, BOT, outline=C_HL, width=3)
        for i in range(mine_off):
            cv.create_rectangle(tx - 18, BOT - 4 - i * 8, tx + 18, BOT - 10 - i * 8, fill=C_ME, outline="#999")
        for i in range(opp_off):
            cv.create_rectangle(tx - 18, TOP + 4 + i * 8, tx + 18, TOP + 10 + i * 8, fill=C_OPP, outline="#999")
        self._draw_arrows()
        # dice
        if g.dice is not None and g.winner is None:
            dx = LEFT + (9 * W + BARW if g.turn == HUMAN else 3 * W)
            left = self.dice_left if (self.partial is not None and g.turn == HUMAN) else list(g.dice)
            for i, d in enumerate(g.dice):
                used = g.turn == HUMAN and self.partial is not None and d not in left and g.dice[0] != g.dice[1]
                self._die(dx - 26 + i * 52, TOP + H / 2, d, faded=used)
        # cube
        cy = TOP + H / 2 if g.cube_owner is None else (BOT - 30 if g.cube_owner == HUMAN else TOP + 30)
        cx = LEFT + BOARD_W + TRAYW / 2 + 2
        cv.create_rectangle(cx - 17, cy - 17, cx + 17, cy + 17, fill="white", outline="black", width=2)
        cv.create_text(cx, cy, text=str(g.cube_value if g.cube_value > 1 else 64), font=("Arial", 12, "bold"))
        mp, op = pip_counts(np.asarray(b, dtype=np.int8))
        cv.create_text(LEFT + 3 * W, BOT - H / 2 + 46, text=f"engine pips {op}", fill="#333", font=("Arial", 9))
        cv.create_text(LEFT + 9 * W + BARW, BOT - H / 2 + 46, text=f"your pips {mp}", fill="#333", font=("Arial", 9))
        if self.match.length:
            cv.create_text(LEFT + BOARD_W / 2, 6, text=f"Match to {self.match.length}: you {self.match.score[0]} - "
                           f"engine {self.match.score[1]}" + ("  (Crawford)" if g.crawford else ""),
                           fill="white", font=("Arial", 9))
        st = "normal" if (g.turn == HUMAN and not self.busy and g.winner is None) else "disabled"
        self.buttons["Roll"].config(state=st if g.dice is None else "disabled")
        self.buttons["Resign"].config(state=st)
        self.buttons["Double"].config(state=st if (g.dice is None and g.may_double()) else "disabled")

    def _anchor(self, p):
        """Canvas position an arrow starts or ends at: a point, the bar or the tray."""
        if p == 0:
            return LEFT + BOARD_W + TRAYW / 2 + 2, BOT - 60
        if p == 25:
            return LEFT + 6 * W + BARW / 2, BOT - H * 0.25
        return self._px(p), (TOP + H * 0.30 if p >= 13 else BOT - H * 0.30)

    def _draw_arrows(self):
        """Show the hinted play until the position or the dice change."""
        g = self.g
        if not self.arrows or g.turn != HUMAN or self.arrows[:2] != (g.board.tobytes(), g.dice):
            return
        for src, dst in self.arrows[2]:
            self.cv.create_line(*self._anchor(src), *self._anchor(dst), arrow="last", width=3, fill="#16a34a",
                                tags="hint")

    def _stack(self, x, top, n, color, offset=0.0, selected=False):
        show = min(n, 5)
        for i in range(show):
            y = (TOP + offset + CH / 2 + i * CH) if top else (BOT - offset - CH / 2 - i * CH)
            outline = C_SEL if (selected and i == show - 1) else ("#777" if color == C_ME else "#000")
            self.cv.create_oval(x - CH / 2 + 2, y - CH / 2 + 1, x + CH / 2 - 2, y + CH / 2 - 1, fill=color,
                                outline=outline, width=3 if selected and i == show - 1 else 1)
            if i == show - 1 and n > 5:
                self.cv.create_text(x, y, text=str(n), fill="red", font=("Arial", 11, "bold"))

    def _die(self, x, y, v, faded=False):
        s = 22
        self.cv.create_rectangle(x - s, y - s, x + s, y + s, fill="#eee" if not faded else "#999",
                                 outline="black", width=2)
        pips = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
                4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
                6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}[v]
        for a, c in pips:
            self.cv.create_oval(x + a * 11 - 4, y + c * 11 - 4, x + a * 11 + 4, y + c * 11 + 4, fill="black")

    # ------------------------------------------------------------------ misc
    def set_status(self, s):
        self.status.config(text=s)

    def log(self, s):
        self.out.insert("end", s + "\n")
        self.out.see("end")


def main(model=None):
    root = tk.Tk()
    try:
        App(root, model)
    except FileNotFoundError as e:
        messagebox.showerror("bgengine", str(e))
        return
    root.mainloop()
