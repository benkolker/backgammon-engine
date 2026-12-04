"""Game and match state machine: turns, dice, doubling cube, scoring, Crawford.

Players are 0 and 1. `self.board` is always stored from the point of view of
the player on roll (`self.turn`). `board_for(p)` gives any player's view.
"""
import random
from dataclasses import dataclass, field

import numpy as np

from .board import start_position, flip
from .cube import CubeState, CENTER, ME, OPP
from .movegen import legal_moves
from .rules import game_result


@dataclass
class MatchState:
    length: int = 0                 # 0 = money session
    score: list = field(default_factory=lambda: [0, 0])
    crawford_used: bool = False
    jacoby: bool = True             # money only
    beavers: bool = False           # money only

    def away(self, p):
        return self.length - self.score[p]

    @property
    def over(self):
        return self.length > 0 and max(self.score) >= self.length


class Game:
    def __init__(self, match: MatchState = None, seed=None, first_turn=None):
        self.match = match or MatchState()
        self.rng = random.Random(seed)
        self.board = start_position()
        self.cube_value = 1
        self.cube_owner = None       # None = centred, else player index
        self.cube_turned = False
        self.dice = None
        self.history = []            # list of (player, kind, data)
        self.winner = None
        self.points = 0
        self.result_kind = 0
        self.pending_double = False  # a double has been offered to the opponent of self.turn
        self.crawford = self._is_crawford_game()
        # opening roll: no doubles, higher die moves first
        d1, d2 = 0, 0
        while d1 == d2:
            d1, d2 = self.rng.randint(1, 6), self.rng.randint(1, 6)
        self.turn = first_turn if first_turn is not None else (0 if d1 > d2 else 1)
        self.dice = (max(d1, d2), min(d1, d2))
        self.history.append((self.turn, "roll", self.dice))

    # ------------------------------------------------------------------ helpers
    def _is_crawford_game(self):
        m = self.match
        if m.length == 0 or m.crawford_used:
            return False
        return (m.away(0) == 1) != (m.away(1) == 1)

    @property
    def post_crawford(self):
        m = self.match
        return m.length > 0 and m.crawford_used and not self.crawford and \
            (m.away(0) == 1 or m.away(1) == 1)

    def board_for(self, p):
        return self.board if p == self.turn else flip(self.board)

    def cube_state(self, p):
        """Cube state from player p's point of view (p treated as 'on roll')."""
        owner = CENTER if self.cube_owner is None else (ME if self.cube_owner == p else OPP)
        m = self.match
        cs = CubeState(value=self.cube_value, owner=owner, jacoby=m.jacoby and m.length == 0,
                       beavers=m.beavers and m.length == 0)
        if m.length:
            cs.match_length = m.length
            cs.my_away = m.away(p)
            cs.opp_away = m.away(1 - p)
            cs.crawford = self.crawford
            cs.post_crawford = self.post_crawford
        return cs

    def may_double(self):
        """Can the player on roll double now (before rolling)?"""
        if self.winner is not None or self.dice is not None:
            return False
        if self.crawford:
            return False
        if self.cube_owner is not None and self.cube_owner != self.turn:
            return False
        return self.cube_value < 64

    # ------------------------------------------------------------------ actions
    def roll(self, dice=None):
        assert self.winner is None and self.dice is None and not self.pending_double
        if dice is None:
            dice = (self.rng.randint(1, 6), self.rng.randint(1, 6))
        self.dice = tuple(dice)
        self.history.append((self.turn, "roll", self.dice))
        return self.dice

    def legal(self):
        assert self.dice is not None
        return legal_moves(self.board, self.dice[0], self.dice[1])

    def play(self, after_board, move_text=""):
        """Apply a play given as the resulting position (mover's view)."""
        boards, _ = self.legal()
        after_board = np.asarray(after_board, dtype=np.int8)
        if not any(np.array_equal(after_board, x) for x in boards):
            raise ValueError("illegal play")
        self.history.append((self.turn, "move", (move_text, self.board.copy(), after_board.copy())))
        r = game_result(after_board)
        if r > 0:
            self._finish(self.turn, r)
            self.board = after_board
            return
        self.board = flip(after_board)
        self.turn = 1 - self.turn
        self.dice = None

    def double(self):
        assert self.may_double()
        self.pending_double = True
        self.history.append((self.turn, "double", self.cube_value * 2))

    def take(self):
        assert self.pending_double
        self.pending_double = False
        self.cube_value *= 2
        self.cube_owner = 1 - self.turn
        self.cube_turned = True
        self.history.append((1 - self.turn, "take", self.cube_value))

    def drop(self):
        assert self.pending_double
        self.pending_double = False
        self.history.append((1 - self.turn, "drop", self.cube_value))
        self._finish(self.turn, 1, dropped=True)

    def beaver(self):
        """Money only: take and immediately redouble, keeping the cube."""
        assert self.pending_double and self.match.beavers and self.match.length == 0
        self.take()
        self.cube_value *= 2
        self.history.append((1 - self.turn, "beaver", self.cube_value))

    def resign(self, player, kind=1):
        self._finish(1 - player, kind, dropped=True)

    def _finish(self, winner, kind, dropped=False):
        m = self.match
        k = kind
        if m.length == 0 and m.jacoby and not self.cube_turned and not dropped:
            k = 1
        self.winner = winner
        self.result_kind = kind
        self.points = k * self.cube_value
        self.history.append((winner, "win", (kind, self.points)))
        if m.length:
            was_crawford = self.crawford
            m.score[winner] += self.points
            if was_crawford:
                m.crawford_used = True
