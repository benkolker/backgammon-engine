"""Read checker positions from a screenshot of a flat, front-on board.

Separate from the engine: it turns an image into a position, nothing else. It
reads saved image files; it does not capture, watch or control any program.

How it works. You give the rectangle of the playing area (points and bar, no
tray). From one screenshot of the starting position it learns the two checker
colours, the empty-board colours and the checker spacing. After that it looks
down each point and counts checkers from the edge.

Limits, reported as warnings instead of guessed:
* a stack drawn at its maximum height may hold more (numbers are not read);
  it is completed from the 15-checker total only when that is unambiguous;
* dice and doubling cube are not read;
* tilted or 3-D boards are not supported.

    python -m bgengine see board.png --rect 16 16 614 536 --calibrate start.png
"""
import json
import struct
import zlib
from dataclasses import dataclass

import numpy as np
from numba import njit

from .board import start_position

ME, OPP, EMPTY = 1, -1, 0


# ------------------------------------------------------------------ PNG
@njit(cache=True)
def _unfilter(raw, h, stride, bpp):
    out = np.zeros((h, stride), dtype=np.uint8)
    pos = 0
    for y in range(h):
        kind = raw[pos]
        pos += 1
        for x in range(stride):
            a = int(out[y, x - bpp]) if x >= bpp else 0
            b = int(out[y - 1, x]) if y else 0
            c = int(out[y - 1, x - bpp]) if y and x >= bpp else 0
            if kind == 1:
                p = a
            elif kind == 2:
                p = b
            elif kind == 3:
                p = (a + b) // 2
            elif kind == 4:
                q = a + b - c
                pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
                p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
            else:
                p = 0
            out[y, x] = (int(raw[pos]) + p) & 255
            pos += 1
    return out


def read_png(path):
    """(height, width, 3) uint8 from an 8-bit RGB or RGBA, non-interlaced PNG."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, head = 8, [], None
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            idat.append(chunk)
        pos += 12 + n
    if head is None:
        raise ValueError("damaged PNG")
    w, h, depth, colour, _, _, interlace = head
    if depth != 8 or colour not in (2, 6) or interlace or w * h > 40_000_000:
        raise ValueError("only 8-bit RGB/RGBA non-interlaced PNG files up to 40 megapixels are read")
    bpp = 3 if colour == 2 else 4
    raw = zlib.decompressobj().decompress(b"".join(idat), h * (w * bpp + 1))
    if len(raw) != h * (w * bpp + 1):
        raise ValueError("damaged PNG")
    px = _unfilter(np.frombuffer(raw, np.uint8), h, w * bpp, bpp)
    return px.reshape(h, w, bpp)[:, :, :3].copy()


# ------------------------------------------------------------------ geometry
@dataclass
class Calibration:
    rect: tuple                  # x0, y0, x1, y1 of points + bar
    bar: float                   # bar width in point widths
    home_right: bool             # the bottom player's ace point is at the right
    pitch: float                 # distance between stacked checker centres, pixels
    max_stack: int
    colours: list                # [(class, [r, g, b]), ...]

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        d["rect"] = tuple(d["rect"])
        return cls(**d)


def _column_x(rect, bar, home_right, point):
    """Centre x of point 1..24 (13 top, 12 bottom share a column)."""
    x0, _, x1, _ = rect
    w = (x1 - x0) / (12 + bar)
    c = point - 13 if point >= 13 else 12 - point
    if not home_right:
        c = 11 - c
    return x0 + w * (c + 0.5 + (bar if c >= 6 else 0)), w


def _slot_y(rect, point, slot, pitch, offset=0.0):
    _, y0, _, y1 = rect
    d = offset + pitch * (slot + 0.5)
    return y0 + d if point >= 13 else y1 - d


def _ring(img, x, y, r):
    """Colours on a circle around (x, y); the centre is skipped (stack numbers)."""
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False) + 0.2
    xs = np.clip((x + r * np.cos(a)).round().astype(int), 0, img.shape[1] - 1)
    ys = np.clip((y + r * np.sin(a)).round().astype(int), 0, img.shape[0] - 1)
    return img[ys, xs].astype(float)


def _classify(samples, cal):
    """(class, share of samples agreeing)."""
    cols = np.array([c for _, c in cal.colours], float)
    near = np.argmin(((samples[:, None, :] - cols[None]) ** 2).sum(2), axis=1)
    labels = np.array([k for k, _ in cal.colours])[near]
    values, counts = np.unique(labels, return_counts=True)
    best = int(np.argmax(counts))
    return int(values[best]), counts[best] / len(labels)


def calibrate(img, rect, bar=1.0, home_right=True, max_stack=5):
    """Learn colours and spacing from a screenshot of the STARTING position,
    with the player on roll at the bottom."""
    start = start_position()
    _, w = _column_x(rect, bar, home_right, 1)
    half = (rect[3] - rect[1]) / 2

    def colour(point, pitch, slot):
        x, _ = _column_x(rect, bar, home_right, point)
        return np.median(_ring(img, x, _slot_y(rect, point, slot, pitch), 0.28 * pitch), axis=0)

    guess = 0.85 * w
    mine, theirs = colour(13, guess, 0), colour(12, guess, 0)
    if np.abs(mine - theirs).sum() < 60:
        raise ValueError("the two checker colours cannot be told apart; check the rectangle and the position")
    # spacing: how far the five checkers on the 13-point reach
    x, _ = _column_x(rect, bar, home_right, 13)
    xs = int(round(x + 0.28 * guess))
    column = np.median(img[int(rect[1]):int(rect[1] + half), xs - 2:xs + 3].astype(float), axis=1)
    # "checker" must be nearer than anything an empty point shows: light checkers can be close to the board
    empty = [colour(p, guess, s) for p in range(1, 25) if start[p] == 0 for s in range(max_stack)]
    limit = 0.5 * min(np.linalg.norm(mine - c) for c in empty + [theirs])
    close = np.flatnonzero(np.sqrt(((column - mine) ** 2).sum(1)) < limit)
    if close.size == 0:
        raise ValueError("no checkers found on the 13-point; check the rectangle")
    pitch = float(guess)
    for trial in np.arange(0.6 * w, 1.15 * w, 0.5):
        reach = rect[1] + trial * 5
        if reach >= rect[1] + close.max():
            pitch = float(trial)
            break
    colours = [(ME, colour(13, pitch, 0).tolist()), (OPP, colour(12, pitch, 0).tolist())]
    seen = []
    for point in range(1, 25):
        if start[point] == 0:
            for slot in range(max_stack):
                c = colour(point, pitch, slot)
                if all(np.abs(c - s).sum() > 18 for s in seen):
                    seen.append(c)
    colours += [(EMPTY, c.tolist()) for c in seen]
    return Calibration(tuple(rect), float(bar), bool(home_right), pitch, int(max_stack), colours)


# ------------------------------------------------------------------ reading
@dataclass
class Reading:
    board: np.ndarray            # bottom player's view; None if impossible
    confidence: float            # 0..1, the weakest checker/empty decision
    warnings: list

    @property
    def certain(self):
        return self.board is not None and not self.warnings


def read_board(img, cal, my_off=0, opp_off=0):
    """Count the checkers. my_off/opp_off: borne-off checkers, if known (used to
    check the totals). Bar checkers are read from the middle strip."""
    b = np.zeros(26, dtype=np.int64)
    warnings, confidence, capped = [], 1.0, {ME: [], OPP: []}
    for point in range(1, 25):
        x, _ = _column_x(cal.rect, cal.bar, cal.home_right, point)
        owner, n = EMPTY, 0
        for slot in range(cal.max_stack):
            kind, share = _classify(_ring(img, x, _slot_y(cal.rect, point, slot, cal.pitch), 0.28 * cal.pitch), cal)
            confidence = min(confidence, share)
            if share < 0.75:
                warnings.append(f"point {point}: unclear")
            if kind == EMPTY or (owner and kind != owner):
                break
            owner, n = kind, n + 1
        b[point] = owner * n
        if n == cal.max_stack:
            capped[owner].append(point)
    # the bar: any checker colour in the middle strip, lower half = bottom player
    x0, y0, x1, y1 = cal.rect
    w = (x1 - x0) / (12 + cal.bar)
    bx = x0 + w * (6 + cal.bar / 2)
    for side, rows, index in ((ME, np.arange((y0 + y1) / 2, y1, 2), 25), (OPP, np.arange(y0, (y0 + y1) / 2, 2), 0)):
        hits = [_classify(_ring(img, bx, y, 0.2 * cal.pitch), cal) for y in rows]
        run = sum(1 for kind, share in hits if kind == side and share > 0.9) * 2
        if run > 0.3 * cal.pitch:
            b[index] = max(1, int(round((run + 0.4 * cal.pitch) / cal.pitch)))
            if b[index] > 1:
                warnings.append("bar: more than one checker, count is approximate")
    for side, off, index in ((ME, my_off, 25), (OPP, opp_off, 0)):
        total = int(b[index]) + int(sum(abs(v) for v in b[1:25] if v * side > 0))
        missing = 15 - off - total
        name = "bottom" if side == ME else "top"
        if missing > 0 and len(capped[side]) == 1:
            b[capped[side][0]] += side * missing        # the only place they can be
            warnings.append(f"point {capped[side][0]}: tall stack, count inferred from the 15-checker total")
        elif missing > 0:
            warnings.append(f"{name} player: {missing} checker(s) not seen (borne off, or hidden in a tall stack)")
        elif missing < 0:
            warnings.append(f"{name} player: more than 15 checkers read")
            return Reading(None, 0.0, warnings)
    return Reading(b.astype(np.int8), float(confidence), sorted(set(warnings)))
