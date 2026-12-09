import pytest

from bgengine.bot import Bot
from bgengine.engine import Engine
from bgengine.review import collect, format_report, review
from bgengine.session import Session


@pytest.fixture(scope="module")
def engine():
    return Engine()


def test_champion_has_no_error_against_itself(engine):
    bot = Bot(engine, ply=0, cube_ply=0)
    s = Session.new(None, length=5, seed=8)
    assert s.run([bot, bot])
    for r in review(s, engine, ply=0):
        assert r["moves"] > 10 and r["move_loss"] == pytest.approx(0.0, abs=1e-3)
        assert r["cube_loss"] == pytest.approx(0.0, abs=1e-6)


def test_bad_play_shows_up_in_the_totals(tmp_path, engine):
    class Worst(Bot):
        def choose(self, g):
            return self.analyze(g)[-1]

    s = Session.new(str(tmp_path / "w.json"), games=2, seed=3, players=[{"name": "me"}, {"name": "engine"}])
    s.run([Worst(engine, ply=0, cube_ply=0), Bot(engine, ply=0, cube_ply=0)])
    (tmp_path / "broken.json").write_text("{}")
    rows, skipped = collect(str(tmp_path), engine)
    assert rows["me"]["move_loss"] > rows["engine"]["move_loss"] + 0.5 and rows["me"]["games"] == 2
    assert len(skipped) == 1
    assert "checker error" in format_report(rows, skipped, 0)
