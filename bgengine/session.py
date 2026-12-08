"""A saved match or money session: autonomous play, pause, resume, history.

The file holds the settings, who is playing, and every action of every game.
Loading replays the actions through `Game`, so an edited or damaged file is
rejected instead of becoming an impossible position. It is rewritten atomically
after each action, so an interrupted program loses at most that one action.
Engine-only runs set `save_each_action = False` (18 ms a save is 39 times the
cost of a 0-ply move): they save at the end of each game and on pause; after a
crash the unfinished game is replayed with the same dice.

A player is any object with
    resigns(g) -> 0 or 1..3          wants_to_double(g) -> (bool, info)
    respond(g) -> "take"/"drop"/"beaver"     choose(g) -> play with .board, .text
(`bot.Bot` is one). A player may raise `Paused` to stop the session.
"""
import hashlib
import json
import os
import random
import time

import numpy as np

from .game import Game, MatchState
from .rules import check_dice

VERSION = 1


class Paused(Exception):
    pass


class Resigned(Exception):
    """Raised by a player from inside a decision once the opponent has accepted."""
    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


def player_info(name, engine=None, ply=None):
    """Identity stored with the game, including the exact model used."""
    info = {"name": name}
    if engine is not None:
        with open(engine.model_path, "rb") as f:
            info.update(model=os.path.abspath(engine.model_path), ply=ply,
                        sha256=hashlib.sha256(f.read()).hexdigest().upper())
    return info


class Session:
    def __init__(self, path, config):
        """Use Session.new or Session.load."""
        self.path = path
        self.config = config
        self.match = MatchState(length=config["length"], jacoby=config["jacoby"], beavers=config["beavers"])
        self.finished = []          # histories of completed games
        self.save_each_action = True
        self.game = None

    @classmethod
    def new(cls, path, length=0, jacoby=True, beavers=False, games=1, seed=None, players=None):
        """`games` is the number of games of a money session; a match ends at `length` points."""
        if path and os.path.exists(path):
            raise FileExistsError(f"{path} exists; use Session.load to resume it")
        s = cls(path, {"length": length, "jacoby": jacoby, "beavers": beavers, "games": games,
                       "seed": random.SystemRandom().randrange(2 ** 48) if seed is None else seed,
                       "players": players or [{"name": "player 0"}, {"name": "player 1"}],
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        s.game = s._make_game()
        s.save()
        return s

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != VERSION or not data.get("games"):
            raise ValueError(f"{path}: not a version {VERSION} game file")
        s = cls(path, data["config"])
        for i, events in enumerate(data["games"]):
            if s.game is not None:
                if s.game.winner is None:
                    raise ValueError("a game follows an unfinished one")
                s.finished.append(s.game.history)
            s.game = s._replay(events)
        return s

    # ------------------------------------------------------------------ state
    @property
    def number(self):
        return len(self.finished) + 1

    @property
    def done(self):
        if self.game.winner is None:
            return False
        return self.match.over if self.match.length else self.number >= self.config["games"]

    def results(self):
        """(winner, kind, points) of every finished game."""
        out = []
        for h in self.finished + ([self.game.history] if self.game.winner is not None else []):
            winner, _, (kind, points) = h[-1]
            out.append((winner, kind, points))
        return out

    def totals(self):
        t = [0, 0]
        for winner, _, points in self.results():
            t[winner] += points
        return t

    def next_dice(self, g=None):
        """Dice for the next roll. They depend only on the seed, the game number
        and how many rolls it has had, so a resumed game gets the same dice."""
        g = g or self.game
        n = sum(1 for h in g.history if h[1] == "roll")
        r = random.Random(f"{self.config['seed']}:{self.number}:{n}")
        return r.randint(1, 6), r.randint(1, 6)

    # ------------------------------------------------------------------ games
    def _make_game(self):
        return Game(self.match, seed=f"{self.config['seed']}:{self.number}")

    def start_next(self):
        if self.game.winner is None or self.done:
            raise ValueError("no next game to start")
        self.finished.append(self.game.history)
        self.game = self._make_game()
        self.save()

    def step(self, players):
        """One action (roll, double, answer, move, resignation or next game)."""
        if self.done:
            return False
        g = self.game
        if g.winner is not None:
            self.start_next()
            return True
        p = g.turn
        try:
            self._act(g, p, players)
        except Resigned as r:
            g.resign(p, r.kind)
        if self.save_each_action or g.winner is not None:
            self.save()
        return True

    def _act(self, g, p, players):
        if g.pending_double:
            answer = players[1 - p].respond(g)
            if answer not in ("take", "drop", "beaver"):
                raise ValueError(f"unknown answer to a double: {answer}")
            getattr(g, answer)()
        elif g.dice is None:
            kind = players[p].resigns(g)
            if kind:
                g.resign(p, kind)
            elif g.may_double() and players[p].wants_to_double(g)[0]:
                g.double()
            else:
                g.roll(self.next_dice())
        else:
            c = players[p].choose(g)
            g.play(c.board, c.text)

    def run(self, players, max_steps=None, on_step=None):
        """Play until the session ends, `max_steps` actions have been made or a
        player pauses. Returns True when the session is complete."""
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                if not self.step(players):
                    break
                steps += 1
                if on_step:
                    on_step(self)
        except (Paused, KeyboardInterrupt):
            pass
        finally:
            self.save()
        return self.done

    # ------------------------------------------------------------------ files
    def save(self):
        if not self.path:
            return
        games = [[_dump(e) for e in h] for h in self.finished + [self.game.history]]
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": VERSION, "config": self.config, "score": self.match.score,
                       "games": games}, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def _replay(self, events):
        player, kind, dice = events[0]
        check_dice(*dice)
        if kind != "roll" or dice[0] == dice[1] or player not in (0, 1):
            raise ValueError("a game must start with an opening roll")
        g = Game(self.match, first_turn=player)
        g.dice = tuple(dice)
        g.history = [(player, "roll", g.dice)]
        i = 1
        while i < len(events):
            player, kind, data = events[i]
            before = len(g.history)
            if g.winner is not None:
                raise ValueError("actions after the end of a game")
            if kind in ("roll", "move", "double") and player != g.turn:
                raise ValueError("action by the wrong player")
            if kind == "roll" and g.dice is None:
                g.roll(data)
            elif kind == "move" and g.dice is not None:
                g.play(np.array(data[1], dtype=np.int8), data[0])
            elif kind == "double" and g.may_double() and not g.pending_double:
                g.double()
            elif kind == "take" and g.pending_double:
                if i + 1 < len(events) and events[i + 1][1] == "beaver":
                    g.beaver()
                else:
                    g.take()
            elif kind == "drop" and g.pending_double:
                g.drop()
            elif kind == "resign":
                g.resign(player, data)
            else:
                raise ValueError(f"impossible action in game file: {kind}")
            i += len(g.history) - before - (1 if g.winner is not None else 0)
            if g.winner is not None:
                i += 1          # the recorded "win" line
        return g


def _dump(event):
    player, kind, data = event
    if kind == "move":
        data = [data[0], [int(x) for x in data[2]]]
    elif isinstance(data, tuple):
        data = list(data)
    return [player, kind, data]
