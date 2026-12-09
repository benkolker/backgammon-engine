"""Measure board recognition on generated images of several styles, sizes and noise.

    python tools/vision_accuracy.py [positions-per-style]

These images are drawn by this script, so the figures are an upper bound: they
show the method works on flat boards, not that it will on a given application.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from bgengine.board import borne_off, flip, start_position  # noqa: E402
from bgengine.movegen import legal_moves  # noqa: E402
from bgengine.rules import game_result  # noqa: E402
from bgengine.vision import calibrate, read_board  # noqa: E402

STYLES = {
    # board, point A, point B, bar, bottom checker, top checker
    "wood": ((217, 199, 160), (139, 58, 47), (61, 92, 116), (107, 79, 47), (245, 242, 234), (43, 43, 43)),
    "green": ((30, 110, 70), (200, 170, 120), (90, 40, 30), (20, 60, 40), (235, 235, 235), (170, 20, 20)),
    "dark": ((45, 45, 50), (90, 90, 100), (70, 60, 90), (25, 25, 28), (240, 200, 80), (80, 190, 220)),
    "pale": ((235, 235, 225), (190, 200, 210), (210, 190, 180), (160, 150, 140), (40, 90, 160), (150, 40, 90)),
}


def render(b, style, point_w=46, margin=16, noise=0.0, home_right=True, seed=0):
    """(image, rect). Stacks over 5 are drawn 5 high, like most programs."""
    board, pa, pb, bar, mine, theirs = (np.array(c, float) for c in STYLES[style])
    W, H = point_w * 13, int(point_w * 11.3)
    img = np.zeros((H + 2 * margin, W + 2 * margin + point_w, 3))
    img[:] = (60, 70, 65)
    x0, y0 = margin, margin
    img[y0:y0 + H, x0:x0 + W] = board
    img[y0:y0 + H, x0 + 6 * point_w:x0 + 7 * point_w] = bar
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    d = point_w * 0.87

    def column(p):
        c = p - 13 if p >= 13 else 12 - p
        if not home_right:
            c = 11 - c
        return x0 + point_w * (c + 0.5 + (1 if c >= 6 else 0))

    for p in range(1, 25):
        cx, top = column(p), p >= 13
        depth = (yy - y0) if top else (y0 + H - yy)
        tri = (depth >= 0) & (depth < 0.4 * H) & (np.abs(xx - cx) < (point_w / 2 - 2) * (1 - depth / (0.4 * H)))
        img[tri] = pa if p % 2 else pb

    def disc(cx, cy, colour):
        r = np.hypot(xx - cx, yy - cy)
        img[r < d / 2 - 1] = colour * 0.55
        img[r < d / 2 - 3] = colour

    for p in range(1, 25):
        n = int(b[p])
        for k in range(min(abs(n), 5)):
            cy = y0 + d * (k + 0.5) if p >= 13 else y0 + H - d * (k + 0.5)
            disc(column(p), cy, mine if n > 0 else theirs)
    bx = x0 + 6.5 * point_w
    for k in range(int(b[25])):
        disc(bx, y0 + H * 0.68 + d * k, mine)
    for k in range(int(b[0])):
        disc(bx, y0 + H * 0.32 - d * k, theirs)
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), (x0, y0, x0 + W, y0 + H)


def positions(n, seed=0):
    rng = np.random.default_rng(seed)
    b, out = start_position(), []
    while len(out) < n:
        boards, _ = legal_moves(b, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        a = boards[rng.integers(len(boards))]
        if game_result(a):
            b = start_position()
            continue
        b = flip(a)
        if rng.random() < 0.3:
            out.append(b.copy())
    return out


def run(n=60, verbose=True):
    rows = []
    for style in STYLES:
        for point_w, noise, home_right in ((46, 0, True), (34, 4, True), (64, 8, False)):
            first, rect = render(start_position(), style, point_w, noise=noise, home_right=home_right)
            cal = calibrate(first, rect, home_right=home_right)
            r = {"style": style, "point_px": point_w, "noise": noise, "n": 0, "exact": 0, "certain": 0,
                 "certain_wrong": 0, "points": 0, "points_ok": 0}
            for i, b in enumerate(positions(n, seed=point_w)):
                img, _ = render(b, style, point_w, noise=noise, home_right=home_right, seed=i)
                off = borne_off(b)
                got = read_board(img, cal, my_off=off[0], opp_off=off[1])
                ok = got.board is not None and np.array_equal(got.board, b)
                r["n"] += 1
                r["exact"] += ok
                r["certain"] += got.certain
                r["certain_wrong"] += got.certain and not ok
                r["points"] += 26
                r["points_ok"] += 0 if got.board is None else int((got.board == b).sum())
            rows.append(r)
            if verbose:
                print(f"{style:<6} point {point_w}px noise {noise}: exact {r['exact']}/{r['n']}  points "
                      f"{100 * r['points_ok'] / r['points']:.1f}%  no-warning {r['certain']}  "
                      f"no-warning but wrong {r['certain_wrong']}", flush=True)
    total = {k: sum(r[k] for r in rows) for k in ("n", "exact", "certain", "certain_wrong", "points", "points_ok")}
    if verbose:
        print(f"ALL: exact {total['exact']}/{total['n']}, points {100 * total['points_ok'] / total['points']:.2f}%, "
              f"no-warning {total['certain']}, of which wrong {total['certain_wrong']}")
    return total


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
