"""Engine player: chooses plays and cube actions for a Game."""
from .bearoff import is_bearoff
from .board import borne_off, is_contact
from .engine import Engine
from .game import Game


class Bot:
    def __init__(self, engine: Engine, ply=1, cube_ply=1, use_cube=True, keep=8, margin=0.20):
        self.engine = engine
        self.ply = ply
        self.cube_ply = cube_ply
        self.use_cube = use_cube
        self.keep, self.margin = keep, margin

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

    def respond(self, g: Game):
        """Answer the double offered by g.turn: "take", "drop" or "beaver"."""
        take, d = self.accepts_double(g)
        if d.beaver and g.may_beaver():
            return "beaver"
        return "take" if take else "drop"

    def resigns(self, g: Game):
        """1 to resign a single game before rolling, or 0 to play on. Only when
        the bearoff database says winning is impossible and a gammon cannot
        count (a checker is off, or Jacoby with the cube unturned), so resigning
        never costs anything. Gammons are never resigned: with all checkers home
        some roll still bears one off."""
        b = g.board_for(g.turn)
        if self.engine.bearoff is None or is_contact(b) or not is_bearoff(b):
            return 0
        if self.engine.evaluate(b, 0)[0] > 1e-9:
            return 0
        jacoby = g.match.length == 0 and g.match.jacoby and not g.cube_turned
        return int(borne_off(b)[0] > 0 or jacoby)

    def accepts_resignation(self, g: Game, player, kind):
        """Accept only an offer worth at least the most `player` could still lose."""
        m = g.match
        if m.length:
            if kind * g.cube_value >= m.away(1 - player):
                return True
        elif m.jacoby and not g.cube_turned:
            return True
        b = g.board_for(player)
        if borne_off(b)[0] > 0:
            return True
        backgammon = is_contact(b) or b[25] > 0 or any(b[i] > 0 for i in range(19, 25))
        return kind >= (3 if backgammon else 2)

    def analyze(self, g: Game):
        """Ranked plays for the side on roll, scored for this game's score and cube."""
        return self.engine.analyze_move(g.board_for(g.turn), g.dice[0], g.dice[1], ply=self.ply, keep=self.keep, margin=self.margin,
                                        cube_state=g.cube_state(g.turn))

    def choose(self, g: Game):
        return self.analyze(g)[0]

    def play_turn(self, g: Game, opponent=None):
        """Full turn for the bot when it is on roll. If the opponent is another
        Bot, it answers doubles; otherwise the caller handles the reply."""
        dbl, d = self.wants_to_double(g)
        if dbl:
            g.double()
            if opponent is None:
                return "doubled"
            answer = opponent.respond(g)
            getattr(g, answer)()
            if answer == "drop":
                return "dropped"
        if g.dice is None:
            g.roll()
        c = self.choose(g)
        g.play(c.board, c.text)
        return c.text

