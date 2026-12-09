import shutil

import pytest

from tools.pipeline import CHAMPION, checks, promote, sha


def test_all_three_checks_are_required():
    good = dict(strength=(0.02, 0.005), error_new=8.0, error_old=8.7, sage_new=(-0.05, 0.012),
                sage_old=(-0.07, 0.012))
    assert all(checks(**good).values())
    for change in (dict(strength=(0.004, 0.005)), dict(error_new=9.0), dict(sage_new=(-0.1, 0.012))):
        assert not all(checks(**{**good, **change}).values())


def test_promote_keeps_a_backup(tmp_path):
    champion, candidate = tmp_path / "champion.npz", tmp_path / "new.npz"
    shutil.copyfile(CHAMPION, champion)
    candidate.write_bytes(champion.read_bytes() + b"x")        # a different file that still loads
    before = sha(champion)
    backup = promote(str(candidate), str(champion))
    assert sha(champion) == sha(candidate) and sha(backup) == before


@pytest.mark.parametrize("content", [b"not a model", b""])
def test_a_broken_candidate_is_rolled_back(tmp_path, content):
    champion, candidate = tmp_path / "champion.npz", tmp_path / "new.npz"
    shutil.copyfile(CHAMPION, champion)
    candidate.write_bytes(content)
    before = sha(champion)
    with pytest.raises(Exception):
        promote(str(candidate), str(champion))
    assert sha(champion) == before


def test_a_wrong_but_valid_npz_is_rolled_back(tmp_path):
    """Windows cannot replace a file that is still open, so the restore must survive that."""
    import numpy as np
    champion, candidate = tmp_path / "champion.npz", tmp_path / "new.npz"
    shutil.copyfile(CHAMPION, champion)
    np.savez(candidate, nothing=np.zeros(3))
    before = sha(champion)
    with pytest.raises(KeyError):
        promote(str(candidate), str(champion))
    assert sha(champion) == before
