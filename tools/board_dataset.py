"""Labelled board images, calibration of the built-in profiles and accuracy.

    python tools/board_dataset.py make        # data/boards/{gnubg,gui}_{cal,test}
    python tools/board_dataset.py calibrate   # bgengine/profiles/{gnubg,gui}.npz
    python tools/board_dataset.py measure

gnubg images come from GNU Backgammon's own PNG export. GUI images are real
screenshots of our window, which must stay visible while they are taken.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from bgengine import boardread  # noqa: E402
from bgengine.board import borne_off, flip, start_position  # noqa: E402
from bgengine.cube import CubeState, CENTER, ME, OPP  # noqa: E402
from bgengine.gnubg import find_cli  # noqa: E402
from bgengine.movegen import legal_moves  # noqa: E402
from bgengine.rules import game_result  # noqa: E402
from bgengine.xgid import from_xgid, to_xgid  # noqa: E402

DATA = os.path.join(ROOT, "data", "boards")


def _stacked(rng):
    """A made-up position with tall stacks, bar checkers and borne-off checkers."""
    b = np.zeros(26, dtype=np.int8)
    points = rng.permutation(np.arange(1, 25))
    split = int(rng.integers(1, 7))
    for sign, mine, bar in ((1, points[:split], 25), (-1, points[split:split + int(rng.integers(1, 7))], 0)):
        off = int(rng.integers(0, 15)) if rng.random() < 0.4 else 0
        on_bar = int(rng.integers(1, min(15 - off, 5) + 1)) if rng.random() < 0.35 else 0
        b[bar] = on_bar
        for _ in range(15 - off - on_bar):
            b[rng.choice(mine)] += sign
    return b


def _played(rng, n):
    b, out = start_position(), []
    while len(out) < n:
        boards, _ = legal_moves(b, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        a = boards[rng.integers(len(boards))]
        if game_result(a):
            b = start_position()
            continue
        b = flip(a)
        if rng.random() < 0.25:
            out.append(b.copy())
    return out


def _every_count(rng):
    """One position per stack size 5-15, bar size 1-15 and borne-off size 1-15, for both sides and halves.
    Calibration needs examples of each; random positions rarely have the big ones."""
    out = []
    for sign in (1, -1):
        bar = 25 if sign > 0 else 0
        for n in range(1, 16):
            for where in ("stack", "bar", "off"):
                if where == "stack" and n < 5:
                    continue
                for half in ((range(13, 25), range(1, 13)) if where == "stack" else (range(1, 25),)):
                    b = np.zeros(26, dtype=np.int8)
                    rest = 15 - n
                    if where == "stack":
                        b[rng.choice(list(half))] = sign * n
                    elif where == "bar":
                        b[bar] = n
                    else:
                        rest = 15 - n                  # n are borne off, the rest stay on the board
                        b[rng.choice(24) + 1] = sign * rest
                        rest = 0
                    free = [q for q in range(1, 25) if b[q] == 0]
                    for _ in range(rest if where != "off" else 0):
                        b[rng.choice(free)] += sign
                    other = int(rng.integers(0, 6))
                    for _ in range(15 - other):
                        b[rng.choice([q for q in free if abs(b[q]) < 5 or b[q] == -sign * 0])] -= sign
                    out.append(b)
    return out


def xgids(n, seed, every=False):
    rng = np.random.default_rng(seed)
    boards = [start_position()] + (_every_count(rng) if every else []) + [_stacked(rng) for _ in range(n // 2)] \
        + _played(rng, n - 1 - n // 2)
    out = []
    for i, b in enumerate(boards):
        exp = int(rng.integers(0, 7))
        cs = CubeState(value=2 ** exp, owner=CENTER if exp == 0 else (ME if rng.random() < 0.5 else OPP))
        dice = None if i % 5 == 0 else (int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        out.append(to_xgid(b, cs, dice))
    return out


def _save_labels(folder, labels):
    with open(os.path.join(folder, "labels.json"), "w") as f:
        json.dump(labels, f, indent=0)


def make_gnubg(folder, ids, size):
    os.makedirs(folder, exist_ok=True)
    labels, lines = {}, [f"set export png size {size}"]
    for i, x in enumerate(ids):
        name = f"s{size}_{i:04d}.png"
        labels[name] = x
        path = os.path.join(folder, name).replace("\\", "/")
        lines += ["new session", f"set xgid {x}", f'export position png "{path}"']
    with tempfile.TemporaryDirectory() as tmp:
        cmd = os.path.join(tmp, "c.txt")
        with open(cmd, "w") as f:
            f.write("\n".join(lines) + "\n")
        subprocess.run([find_cli(), "-t", "-q", "-c", cmd], check=True, capture_output=True, timeout=3000)
    missing = [n for n in labels if not os.path.exists(os.path.join(folder, n))]
    if missing:
        raise RuntimeError(f"gnubg did not export {len(missing)} images, e.g. {missing[0]}")
    _save_labels(folder, labels)


def make_gui(folder, ids):
    """Real screenshots of the GUI canvas showing each position."""
    import tkinter as tk

    import mss
    import mss.tools

    from bgengine import gui
    from bgengine.assist import dpi_aware
    dpi_aware()
    os.makedirs(folder, exist_ok=True)
    root = tk.Tk()
    app = gui.App(root, save_dir=tempfile.mkdtemp())
    root.attributes("-topmost", True)
    root.overrideredirect(True)                  # cannot be moved or minimised while shooting
    root.geometry("+0+0")
    labels = {}
    with mss.MSS() as screen:
        for i, x in enumerate(ids):
            show(app, x)
            cv = app.cv
            border = int(cv["highlightthickness"]) + int(cv["borderwidth"])
            for attempt in range(60):
                if root.state() != "normal":              # started or left minimised
                    root.deiconify()
                root.update()
                time.sleep(0.03 if attempt < 5 else 0.25)
                shot = screen.grab({"left": cv.winfo_rootx() + border, "top": cv.winfo_rooty() + border,
                                    "width": gui.CANVAS_W, "height": gui.CANVAS_H})
                if _painted(shot, from_xgid(x)):
                    break
            else:
                mss.tools.to_png(shot.rgb, shot.size, output=os.path.join(folder, "failed.png"))
                raise RuntimeError(f"image {i} ({x}): the screen does not show the window (covered, "
                                   f"minimised, locked or off?); state {root.state()} at {cv.winfo_rootx()},{cv.winfo_rooty()}")
            name = f"{i:04d}.png"
            mss.tools.to_png(shot.rgb, shot.size, output=os.path.join(folder, name))
            labels[name] = x
    root.destroy()
    _save_labels(folder, labels)


def _painted(shot, p):
    """Is this screenshot really the new position? The screen can lag behind the drawing."""
    from bgengine import gui
    img = np.frombuffer(shot.rgb, np.uint8).reshape(shot.height, shot.width, 3).astype(int)
    for point in range(1, 25):
        col = point - 13 if point >= 13 else 12 - point
        x = gui.LEFT + col * gui.W + (gui.BARW if col >= 6 else 0) + gui.W // 2
        for k in range(5):
            y = gui.TOP + 20 + 40 * k if point >= 13 else gui.BOT - 20 - 40 * k
            bright = img[y - 12, x].sum()
            got = 1 if bright > 690 else (-1 if bright < 150 else 0)
            if got != (int(np.sign(p.board[point])) if abs(p.board[point]) > k else 0):
                return False
    for i in range(2):                       # the dice, which can change while the checkers do not
        x, y = gui.LEFT + 9 * gui.W + gui.BARW - 26 + 52 * i, gui.TOP + gui.H // 2
        patch = img[y - 20:y + 21, x - 20:x + 21].sum(axis=2)
        if bool((patch < 60).sum() > 20) != (p.dice is not None):
            return False
    return True


def show(app, xgid):
    """Draw an XGID position in our GUI (as the player at the bottom, on roll)."""
    from bgengine import gui
    p = from_xgid(xgid)
    app.busy, app.partial, app.sel, app.arrows = True, None, None, None   # busy: the engine does not move
    app.editing = p.board
    g = app.g
    g.turn, g.dice, g.winner, g.cube_value = gui.HUMAN, p.dice, None, p.cube.value
    g.cube_owner = {CENTER: None, ME: gui.HUMAN, OPP: gui.ENGINE}[p.cube.owner]
    app.redraw()


def measure(folder, profile):
    names = ("exact", "board", "dice", "cube", "no_warning", "no_warning_wrong")
    total = dict.fromkeys(names, 0)
    total["n"] = 0
    groups = {}
    with open(os.path.join(folder, "labels.json")) as f:
        files = list(json.load(f))
    for name, (img, x) in zip(files, boardread.labelled(folder)):
        p = from_xgid(x)
        r = boardread.read(img, profile)
        board = r.board is not None and np.array_equal(r.board, p.board)
        # move generation does not care which die is drawn first
        dice = sorted(r.dice or ()) == sorted(p.dice or ())
        cube = (r.cube, r.owner) == (p.cube.value, p.cube.owner)
        ok = board and dice and cube
        row = dict(exact=ok, board=board, dice=dice, cube=cube, no_warning=r.certain,
                   no_warning_wrong=r.certain and not ok)
        total["n"] += 1
        for k in names:
            total[k] += int(row[k])
        b = p.board
        tags = {"start position": np.array_equal(b, start_position()),
                "stack of 6+": bool((abs(b[1:25].astype(int)) >= 6).any()),
                "checkers on a bar": bool(b[0] or b[25]), "borne off": any(borne_off(b)),
                "turned cube": p.cube.value > 1, "dice shown": p.dice is not None}
        if name.startswith("s"):
            tags[f"size {name[1]}" + (" (never calibrated)" if name[1] == "7" else "")] = True
        for tag, present in tags.items():
            if present:
                g = groups.setdefault(tag, [0, 0])
                g[0] += 1
                g[1] += int(ok)
    total["groups"] = groups
    return total


def main(what):
    sets = {"gnubg_cal": (500, 11), "gnubg_test": (200, 99), "gui_cal": (500, 12), "gui_test": (200, 98)}
    if what == "make":
        for name, (n, seed) in sets.items():
            folder = os.path.join(DATA, name)
            if name.startswith("gui"):
                make_gui(folder, xgids(n, seed, every=name.endswith("cal")))
            else:
                labels = {}
                sizes = (4, 5, 6) if name.endswith("cal") else (4, 5, 6, 7)     # 7 is never calibrated
                for i, size in enumerate(sizes):
                    make_gnubg(folder, xgids(n if name.endswith("cal") else n // 4, seed + 100 * i, every=name.endswith("cal")), size)
                    with open(os.path.join(folder, "labels.json")) as f:
                        labels.update(json.load(f))
                _save_labels(folder, labels)
            print("made", name, flush=True)
    elif what == "calibrate":
        os.makedirs(boardread.PROFILES, exist_ok=True)
        for kind in ("gnubg", "gui"):
            examples = boardread.labelled(os.path.join(DATA, kind + "_cal"))
            boardread.Profile.calibrate(boardread.LAYOUTS[kind], examples).save(
                os.path.join(boardread.PROFILES, kind + ".npz"))
            print("calibrated", kind, flush=True)
    elif what == "measure":
        for kind in ("gnubg", "gui"):
            t = measure(os.path.join(DATA, kind + "_test"), boardread.Profile.load(kind))
            print(f"{kind}: {t['n']} images, all correct {t['exact']} (board {t['board']}, dice {t['dice']}, "
                  f"cube {t['cube']}); no warning {t['no_warning']}, of which wrong {t['no_warning_wrong']}")
            for tag, (n, ok) in t["groups"].items():
                print(f"    {tag:<18} {ok}/{n}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
