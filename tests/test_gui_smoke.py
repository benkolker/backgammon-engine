"""Drive the GUI programmatically through a whole game (no mainloop)."""
import os
import queue

import numpy as np
import pytest

from bgengine.engine import DEFAULT_MODEL

tk = pytest.importorskip("tkinter")
pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="no champion model")

@pytest.fixture(scope="module")
def tkroot():
    """One Tk for the whole module: Windows sometimes refuses a second one."""
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tkroot):
    w = tk.Toplevel(tkroot)
    w.withdraw()
    yield w
    w.destroy()


def test_gui_full_game(tmp_path, window):
    from bgengine.session import Session
    from bgengine import gui
    root = window
    gui.messagebox.askyesno = lambda *a, **k: True  # always take engine doubles
    app = gui.App(root, save_dir=str(tmp_path))
    app.ply.set(0)
    rng = np.random.default_rng(0)
    for _ in range(600):
        g = app.g
        if g.winner is not None:
            break
        root.update()
        if app.busy:
            # wait for the engine thread, then let _poll apply its move
            kind, data = app.q.get(timeout=30)
            assert kind != "error", data
            app.q.put((kind, data))
            app._poll()
            continue
        if g.turn == gui.HUMAN:
            if g.dice is None:
                app.human_roll()
                continue
            if app.partial is None:
                app.after_state_change()
            # play a random legal final play step by step via the same API clicks use
            target = app.final_boards[rng.integers(len(app.final_boards))]
            guard = 0
            while app.partial is not None and app.partial.tobytes() not in app.finals and guard < 10:
                guard += 1
                stepped = False
                for src in range(25, 0, -1):
                    for d in sorted(set(app.dice_left), reverse=True):
                        if app._try_step_noauto(src, d):
                            stepped = True
                            break
                    if stepped:
                        break
                assert stepped
            app.redraw()
            app.human_done()
    assert app.g.winner is not None
    saved = Session.load(app.session.path)
    assert saved.done and saved.game.points == app.g.points


def test_gui_resumes_an_unfinished_match(tmp_path, tkroot):
    from bgengine import gui
    window = tk.Toplevel(tkroot)
    first = gui.App(window, save_dir=str(tmp_path))
    first.match_len.set(5)
    first.new_game()
    board, turn, dice, path = first.g.board.copy(), first.g.turn, first.g.dice, first.session.path
    window.destroy()                # close, then open a second window on the same files
    again = gui.App(tk.Toplevel(tkroot), save_dir=str(tmp_path))
    assert again.session.path == path and again.match.length == 5
    assert again.g.turn == turn and again.g.dice == dice and np.array_equal(again.g.board, board)
    again.root.destroy()

def test_gui_analyzer_uses_dice_score_and_cube(tmp_path, window):
    from bgengine import gui
    root = window
    errors = []
    gui.messagebox.showerror = lambda *a, **k: errors.append(a)
    app = gui.App(root, save_dir=str(tmp_path))
    app.pos_entry.insert(0, "4HPwATDgc/ABMA")
    app.an["dice"].set("3 1")
    app.an["length"].set("7")
    app.an["score"].set("5 2")
    app.analyze_entry()
    text = app.out.get("1.0", "end")
    assert "match equity" in text and "8/5 6/5" in text and not errors
    app.an["dice"].set("")
    app.analyze_entry()
    assert "Cube decision" in app.out.get("1.0", "end") and "MWC" in app.out.get("1.0", "end")
    app.an["dice"].set("7 1")
    app.analyze_entry()
    assert errors


def test_gui_hint_draws_the_recommended_play(tmp_path, window):
    from bgengine import gui
    app = gui.App(window, save_dir=str(tmp_path))
    app.ply.set(0)
    while app.g.turn != gui.HUMAN or app.g.dice is None:
        app.new_game()
    app.hint()
    assert app.cv.find_withtag("hint")
    app.show_stats()
    assert "checker error" in app.out.get("1.0", "end")


def test_gui_position_editor(tmp_path, window):
    from bgengine import gui
    from bgengine.board import start_position
    from bgengine.posid import parse_position
    app = gui.App(window, save_dir=str(tmp_path))

    def click(point, right=False):
        x, y = app._anchor(point)
        ev = type("E", (), {"x": x, "y": y})()
        (app.on_right_click if right else app.on_click)(ev)

    game_board = app.g.board.copy()
    app.toggle_edit()
    click(0)                                     # clear
    for _ in range(3):
        click(6)
    click(19, right=True)
    click(19, right=True)
    click(19)                                    # the other colour removes one
    b = parse_position(app.pos_entry.get())
    assert b[6] == 3 and b[19] == -1 and abs(int(b[1:25].sum()) - 2) == 0
    for _ in range(20):
        click(8)
    assert parse_position(app.pos_entry.get())[8] == 12         # never more than 15
    app.toggle_edit()
    assert app.editing is None and (app.g.board == game_board).all()
