import json

import pytest

from bgengine import compete
from bgengine.gnubg import find_cli


def test_same_player_scores_exactly_zero_on_duplicate_dice(tmp_path):
    r = compete.run(str(tmp_path / "t.jsonl"), "champion@0", "champion@0", pairs=6, workers=1)
    assert r["value"] == 0.0 and r["pairs"] == 6 and r["games"] == 12


def test_resume_matches_an_uninterrupted_run(tmp_path):
    kw = dict(a="champion@0", b="heuristic", length=3, workers=1, seed=4, chunk=2)
    whole = compete.run(str(tmp_path / "a.jsonl"), pairs=6, **kw)
    path = str(tmp_path / "b.jsonl")
    compete.run(path, pairs=2, **kw)
    with open(path, "a") as f:
        f.write('{"pair": 2, "leg')         # killed while writing
    assert compete.run(path, pairs=6, **kw) == whole
    assert whole["value"] > 0.5
    with pytest.raises(ValueError):
        compete.run(path, pairs=6, **dict(kw, seed=5))


def test_sage_plays_legal_cubeful_matches(tmp_path):
    pytest.importorskip("bgsage")
    r = compete.run(str(tmp_path / "s.jsonl"), "champion@0", "sage@1ply", pairs=3, length=5, workers=1)
    assert r["games"] >= 6


@pytest.mark.skipif(find_cli() is None, reason="gnubg not installed")
def test_gnubg_plays_legal_money_and_match_games(tmp_path):
    for length in (0, 3):
        r = compete.run(str(tmp_path / f"g{length}.jsonl"), "champion@0", "gnubg@0", pairs=3, length=length, workers=1)
        assert r["pairs"] == 3


def test_unknown_player_rejected(tmp_path):
    with pytest.raises(ValueError):
        compete.run(str(tmp_path / "x.jsonl"), "champion", "nobody.npz", pairs=1)
