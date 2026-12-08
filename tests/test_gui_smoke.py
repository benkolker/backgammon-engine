"""Drive the GUI programmatically through a whole game (no mainloop)."""
import os
import queue

import numpy as np
import pytest

from bgengine.engine import DEFAULT_MODEL

tk = pytest.importorskip("tkinter")
pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="no champion model")


def test_gui_full_game(tmp_path):
    from bgengine.session import Session
    from bgengine import gui
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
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
    root.destroy()
    saved = Session.load(app.session.path)
    assert saved.done and saved.game.points == app.g.points


def test_gui_resumes_an_unfinished_match(tmp_path):
    from bgengine import gui
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    window = tk.Toplevel(root)
    first = gui.App(window, save_dir=str(tmp_path))
    first.match_len.set(5)
    first.new_game()
    board, turn, dice, path = first.g.board.copy(), first.g.turn, first.g.dice, first.session.path
    window.destroy()                # close, then open a second window on the same files
    again = gui.App(tk.Toplevel(root), save_dir=str(tmp_path))
    assert again.session.path == path and again.match.length == 5
    assert again.g.turn == turn and again.g.dice == dice and np.array_equal(again.g.board, board)
    root.destroy()