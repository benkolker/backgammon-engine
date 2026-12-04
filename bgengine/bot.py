"""Engine player: chooses plays and cube actions for a Game."""
from .engine import Engine
from .game import Game


class Bot:
    def __init__(self, engine: Engine, ply=1, cube_ply=1, use_cube=True):
        self.engine = engine
        self.ply = ply
        self.cube_ply = cube_ply
        self.use_cube = use_cube

    def wants_to_double(self, g: Game):
        if not self.use_cube or not g.may_double():
            return False, None
        b = g.board_for(g.turn)
        _, d = self.engine.cube(b, g.cube_state(g.turn), ply=self.cube_ply)
        return d.double, d

    def accepts_double(self, g: Game):
        """g.turn is the doubler; we are the other player."""
        b = g.board_for(g.turn)
        _, d = self.engine.cube(b, g.cube_state(g.turn), ply=self.cube_ply)
        return d.take, d

    def choose(self, g: Game):
        b = g.board_for(g.turn)
        cs = g.cube_state(g.turn) if g.match.length else None
        return self.engine.best_move(b, g.dice[0], g.dice[1], ply=self.ply, cube_state=cs)

    def play_turn(self, g: Game, opponent=None):
        """Full turn for the bot when it is on roll. If the opponent is another
        Bot, it answers doubles; otherwise the caller handles the reply."""
        dbl, d = self.wants_to_double(g)
        if dbl:
            g.double()
            if opponent is None:
                return "doubled"
            take, _ = opponent.accepts_double(g)
            if take:
                g.take()
            else:
                g.drop()
                return "dropped"
        if g.dice is None:
            g.roll()
        c = self.choose(g)
        g.play(c.board, c.text)
        return c.text
