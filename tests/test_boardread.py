import json
import os
import sys

import numpy as np
import pytest

from bgengine import assist, boardread
from bgengine.board import start_position
from bgengine.cube import CENTER
from bgengine.gnubg import find_cli
from bgengine.vision import read_png
from bgengine.xgid import from_xgid, to_xgid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import board_dataset  # noqa: E402

needs_gnubg = pytest.mark.skipif(find_cli() is None, reason="gnubg not installed")


@pytest.fixture(scope="module")
def renders(tmp_path_factory):
    """gnubg's own PNG export of positions with tall stacks, bar, bear-off, cubes and dice, at a size
    that was calibrated and one that was not."""
    if find_cli() is None:
        pytest.skip("gnubg not installed")
    ids = [to_xgid(start_position())] + board_dataset.xgids(24, 5)
    folders = {}
    for size in (5, 7):
        folder = tmp_path_factory.mktemp(f"size{size}")
        board_dataset.make_gnubg(str(folder), ids, size)
        folders[size] = folder
    return ids, folders


def test_reads_gnubg_images_and_is_never_silently_wrong(renders):
    ids, folders = renders
    profile = boardread.Profile.load("gnubg")
    exact = 0
    for size, folder in folders.items():
        for name, x in json.load(open(folder / "labels.json")).items():
            p = from_xgid(x)
            r = boardread.read(read_png(folder / name), profile)
            ok = (r.board is not None and np.array_equal(r.board, p.board)
                  and sorted(r.dice or ()) == sorted(p.dice or ())
                  and (r.cube, r.owner) == (p.cube.value, p.cube.owner))
            assert ok or not r.certain, (size, x)           # a wrong reading must carry a warning
            exact += ok and size == 5
    assert exact >= 0.9 * len(ids)                           # the calibrated size


def test_a_profile_can_be_made_from_labelled_screenshots_and_a_layout_file(renders, tmp_path):
    ids, folders = renders
    layout_file = tmp_path / "layout.json"
    layout_file.write_text(json.dumps(boardread.LAYOUTS["gnubg"]))
    layout = boardread.load_layout(str(layout_file))
    profile = boardread.Profile.calibrate(layout, boardread.labelled(str(folders[5])))
    profile.save(str(tmp_path / "p.npz"))
    again = boardread.Profile.load(str(tmp_path / "p.npz"))
    img = read_png(folders[5] / "s5_0000.png")
    r = boardread.read(img, again)
    assert np.array_equal(r.board, start_position()) and r.cube == 1 and r.owner == CENTER and r.dice is None


def test_unknown_profile_and_empty_calibration_are_refused():
    with pytest.raises(ValueError):
        boardread.Profile.load("no-such-profile")
    with pytest.raises(ValueError):
        boardread.Profile.calibrate(boardread.LAYOUTS["gnubg"], [])


def test_windows_that_must_not_be_read_are_refused():
    assert assist.refusal("Backgammon-Cash.com - Google Chrome", "chrome.exe")
    assert assist.refusal("Lobby", "backgammon-cash.exe")
    assert assist.refusal("anything at all", "msedge.exe")
    assert assist.refusal("GNU Backgammon", "gnubg.exe") is None
    assert assist.refusal("bgengine", "python.exe") is None


@needs_gnubg
def test_live_capture_of_a_real_window_gives_the_xgid_and_a_legal_move(renders):
    tk = pytest.importorskip("tkinter")
    pytest.importorskip("mss")
    if sys.platform != "win32":
        pytest.skip("windows only")
    import mss

    from bgengine.engine import Engine
    from bgengine.movegen import legal_moves
    ids, folders = renders
    x = next(i for i in ids if from_xgid(i).dice and from_xgid(i).cube.owner == CENTER)
    name = next(n for n, v in json.load(open(folders[5] / "labels.json")).items() if v == x)
    assist.dpi_aware()
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.title("bgengine test board 9f3")
    picture = tk.PhotoImage(file=str(folders[5] / name))
    tk.Label(root, image=picture, borderwidth=0).pack()
    root.geometry("+0+0")
    root.attributes("-topmost", True)
    try:
        profile = boardread.Profile.load("gnubg")
        reading = None
        with mss.MSS() as screen:
            for _ in range(40):
                root.update()
                hwnd = assist.find_window("bgengine test board 9f3")
                region = assist.board_area(hwnd, profile.layout["aspect"])
                reading = boardread.read(assist.grab(screen, region), profile)
                if reading.board is not None and np.array_equal(reading.board, from_xgid(x).board):
                    break
                root.after(100)
                root.update()
        assert reading.board is not None and np.array_equal(reading.board, from_xgid(x).board)
        assert sorted(reading.dice) == sorted(from_xgid(x).dice)
        advisor = assist.Advisor(Engine(), ply=0)
        assert advisor.update(reading) is None               # not analysed until seen twice
        text = advisor.update(reading)
        assert text.startswith("XGID=") and "Roll" in text
        legal = {b.tobytes() for b in legal_moves(reading.board, *reading.dice)[0]}
        assert Engine().best_move(reading.board, *reading.dice, ply=0).board.tobytes() in legal
    finally:
        root.destroy()
