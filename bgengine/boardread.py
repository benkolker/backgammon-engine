"""Read checkers, dice and cube from a board image, using a calibrated profile.

A profile = a layout (where things are, as fractions of the board image) plus
small example crops cut from labelled screenshots. Reading compares each crop
with the examples (nearest neighbour), so any flat board can be added by giving
screenshots with their XGIDs. "Mine" is the player the XGID is written for, who
must be on roll. Score, match length, Crawford and Jacoby are not on the board.

    python -m bgengine calibrate-board --layout gnubg --labels data/boards/gnubg_cal --out p.npz
"""
import json
import os
from dataclasses import dataclass

import numpy as np

from .board import borne_off
from .cube import CENTER, ME, OPP
from .vision import read_png
from .xgid import from_xgid

PROFILES = os.path.join(os.path.dirname(__file__), "profiles")

SIZES = {"slot": (12, 12), "tall": (20, 20), "bar": (36, 12), "off": (36, 12), "die": (20, 20), "cube": (20, 20)}


def _layout(w, h, rect, bar, checker, boxes, window, dice_high_first=False):
    """Pixel description of one image size, stored as fractions. bar in point widths."""
    def f(b):
        return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]
    return {"rect": [rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h], "bar": bar, "home_right": True,
            "checker": [checker[0] / w, checker[1] / h], "aspect": w / h, "window": window, "dice_high_first": dice_high_first,
            "boxes": {k: [f(b) for b in v] for k, v in boxes.items()}}


LAYOUTS = {
    # GNU Backgammon "export position png" (108 x 82 board units)
    "gnubg": _layout(108, 82, (12, 3, 96, 79), 2.0, (6, 6), {
        "bar_mine": [(51, 1, 6, 30)], "bar_opp": [(51, 50, 6, 29)],
        "off_mine": [(99, 49, 6, 30)], "off_opp": [(99, 3, 6, 30)],
        "die": [(70, 32, 7, 7), (80, 32, 7, 7)],
        "cube_mine": [(3, 73, 6, 6)], "cube_center": [(3, 38, 6, 6)], "cube_opp": [(3, 3, 6, 6)]}, None,
                     dice_high_first=True),
    # the canvas of our own window (python -m bgengine gui)
    "gui": _layout(686, 552, (16, 16, 614, 536), 1.0, (40, 40), {
        "bar_mine": [(295, 242, 40, 200)], "bar_opp": [(295, 110, 40, 200)],
        "off_mine": [(626, 412, 36, 124)], "off_opp": [(626, 16, 36, 124)],
        "die": [(428, 254, 44, 44), (480, 254, 44, 44)],
        "cube_mine": [(627, 489, 34, 34)], "cube_center": [(627, 259, 34, 34)], "cube_opp": [(627, 29, 34, 34)]},
        "bgengine"),
}


def load_layout(name):
    if name in LAYOUTS:
        return LAYOUTS[name]
    with open(name, encoding="utf-8") as f:
        return json.load(f)


def _crop(integral, box, size):
    """Area-averaged resample of a fractional box to size (rows, cols)."""
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    ys = np.clip(np.round(np.linspace(box[1], box[1] + box[3], size[0] + 1) * h).astype(int), 0, h)
    xs = np.clip(np.round(np.linspace(box[0], box[0] + box[2], size[1] + 1) * w).astype(int), 0, w)
    y1, x1 = np.maximum(ys[1:], ys[:-1] + 1).clip(max=h), np.maximum(xs[1:], xs[:-1] + 1).clip(max=w)
    y0, x0 = np.minimum(ys[:-1], y1 - 1), np.minimum(xs[:-1], x1 - 1)
    s = (integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0])
    return np.round(s / ((y1 - y0)[:, None, None] * (x1 - x0)[None, :, None])).astype(np.uint8).ravel()


def _slot_box(layout, point, slot, shrink=1.0):
    x0, y0, x1, y1 = layout["rect"]
    pw = (x1 - x0) / (12 + layout["bar"])
    c = point - 13 if point >= 13 else 12 - point
    if not layout["home_right"]:
        c = 11 - c
    cx = x0 + pw * (c + 0.5 + (layout["bar"] if c >= 6 else 0))
    cw, ch = layout["checker"]
    cy = y0 + ch * (slot + 0.5) if point >= 13 else y1 - ch * (slot + 0.5)
    return [cx - cw * shrink / 2, cy - ch * shrink / 2, cw * shrink, ch * shrink]


def crops(img, layout):
    """Every crop of one image as (classifier, key, features)."""
    integral = np.zeros((img.shape[0] + 1, img.shape[1] + 1, 3), dtype=np.int64)
    integral[1:, 1:] = img.astype(np.int64).cumsum(0).cumsum(1)
    out = []
    for p in range(1, 25):
        half = "top" if p >= 13 else "bot"
        for k in range(5):
            out.append((f"slot_{half}", (p, k), _crop(integral, _slot_box(layout, p, k), SIZES["slot"])))
        out.append((f"tall_{half}", (p, 4), _crop(integral, _slot_box(layout, p, 4, 0.7), SIZES["tall"])))
    for name, boxes in layout["boxes"].items():
        kind = name if name.startswith(("bar", "off", "cube")) else "die"
        for i, box in enumerate(boxes):
            out.append((kind, (name, i), _crop(integral, box, SIZES[kind.split("_")[0]])))
    return out


def _labels(position, dice_high_first=False):
    """Expected answer for every crop of an image showing this XGID position."""
    b, cs = position.board, position.cube
    dice = tuple(sorted(position.dice, reverse=True)) if dice_high_first and position.dice else position.dice
    off = borne_off(b)
    value = str(cs.value)
    owner = {CENTER: "center", ME: "mine", OPP: "opp"}[cs.owner]

    def answer(kind, key):
        if kind.startswith(("slot", "tall")):
            p, k = key
            n, who = abs(int(b[p])), "m" if b[p] > 0 else "o"
            if kind.startswith("slot"):
                return who if n > k else "e"
            return f"{who}{n}" if n >= 5 else None
        if kind.startswith("bar"):
            return str(abs(int(b[25 if kind == "bar_mine" else 0])))
        if kind.startswith("off"):
            return str(off[0 if kind == "off_mine" else 1])
        if kind.startswith("cube"):
            return value if kind == "cube_" + owner else "0"
        return str(dice[key[1]]) if dice else "0"
    return answer


class Profile:
    def __init__(self, layout, data):
        self.layout, self.data = layout, data      # data: classifier -> (features, labels)

    @classmethod
    def calibrate(cls, layout, examples, per_label=300):
        """examples: iterable of (image, xgid)."""
        seen = {}
        for img, xgid in examples:
            answer = _labels(from_xgid(xgid), layout.get("dice_high_first", False))
            for kind, key, feat in crops(img, layout):
                label = answer(kind, key)
                if label is None:
                    continue
                bucket = seen.setdefault(kind, {}).setdefault(label, {})
                if len(bucket) < per_label * 4:
                    bucket[feat.tobytes()] = feat           # identical crops once
        data = {}
        for kind, labels in seen.items():
            rows, names = [], []
            for label, bucket in labels.items():
                feats = list(bucket.values())
                feats = feats[::max(1, len(feats) // per_label)][:per_label]
                rows += feats
                names += [label] * len(feats)
            data[kind] = (np.array(rows), np.array(names))
        if not data:
            raise ValueError("no labelled screenshots to calibrate from")
        return cls(layout, data)

    def save(self, path):
        arrays = {"layout": json.dumps(self.layout)}
        for kind, (x, y) in self.data.items():
            arrays["x_" + kind], arrays["y_" + kind] = x, y
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, name):
        path = name if os.path.exists(name) else os.path.join(PROFILES, name + ".npz")
        if not os.path.exists(path):
            raise ValueError(f"no board profile {name!r}; make one with calibrate-board")
        with np.load(path, allow_pickle=False) as z:
            data = {k[2:]: (z[k], z["y_" + k[2:]]) for k in z.files if k.startswith("x_")}
            return cls(json.loads(str(z["layout"])), data)

    def classify(self, kind, feat):
        """(label, sure): sure is False for crops unlike the examples or between two labels."""
        if kind not in self.data:
            return None, False
        x, y = self.data[kind]
        d = ((x.astype(np.float32) - feat.astype(np.float32)) ** 2).mean(axis=1)
        best = int(np.argmin(d))
        others = d[y != y[best]]
        second = float(others.min()) if others.size else np.inf
        return str(y[best]), bool(d[best] < 900 and d[best] < 0.7 * second)


@dataclass
class Reading:
    board: np.ndarray            # from "mine"; None if the image makes no sense
    dice: tuple                  # None if no dice are shown
    cube: int
    owner: int                   # cube.CENTER / ME / OPP
    warnings: list

    @property
    def certain(self):
        return self.board is not None and not self.warnings


def read(img, profile):
    got, unsure = {}, set()
    for kind, key, feat in crops(img, profile.layout):
        label, sure = profile.classify(kind, feat)
        got[kind, key] = (label, sure)
    warnings = []

    def value(kind, key, what):
        label, sure = got.get((kind, key), (None, False))
        if label is None:
            warnings.append(f"{what}: not calibrated")
        elif not sure:
            unsure.add(what)
        return label

    b = np.zeros(26, dtype=np.int64)
    for p in range(1, 25):
        half = "top" if p >= 13 else "bot"
        side, n = None, 0
        for k in range(5):
            label = value(f"slot_{half}", (p, k), f"point {p}")
            if label not in ("m", "o") or (side and label != side):
                break
            side, n = label, n + 1
        if n == 5:
            label = value(f"tall_{half}", (p, 4), f"point {p} stack size")
            if label and label[0] == side:
                n = int(label[1:])
            else:
                warnings.append(f"point {p}: stack of 5 or more, size unclear")
        b[p] = n if side == "m" else -n
    for kind, name, index, sign in (("bar_mine", "bar_mine", 25, 1), ("bar_opp", "bar_opp", 0, 1)):
        label = value(kind, (name, 0), name.replace("_", " "))
        b[index] = sign * int(label or 0)
    for kind, mask, index, who in (("off_mine", b > 0, 25, "my"), ("off_opp", b < 0, 0, "opponent")):
        total = int(abs(b[1:25][mask[1:25]]).sum()) + int(b[index])
        if total > 15:
            return Reading(None, None, 1, CENTER, warnings + [f"{who}: more than 15 checkers read"])
        label = value(kind, (kind, 0), f"{who} borne-off tray")
        if label is not None and total + int(label) != 15:
            warnings.append(f"{who}: {total} on the board and {label} borne off do not make 15")
    faces = [value("die", ("die", i), "dice") for i in range(len(profile.layout["boxes"].get("die", [])))]
    dice = None
    if len(faces) == 2 and all(f and f != "0" for f in faces):
        dice = (int(faces[0]), int(faces[1]))
    elif any(f and f != "0" for f in faces):
        warnings.append("dice: only one die read")
    cubes = []
    for owner, name in ((ME, "cube_mine"), (CENTER, "cube_center"), (OPP, "cube_opp")):
        label = value(name, (name, 0), "cube")
        if label and label != "0":
            cubes.append((int(label), owner))
    if len(cubes) != 1:
        warnings.append("cube: not found" if not cubes else "cube: seen in two places")
    cube, owner = cubes[0] if cubes else (1, CENTER)
    if (cube == 1) != (owner == CENTER):
        warnings.append("cube: value and position do not match")
    warnings += [f"{w}: unclear" for w in sorted(unsure)]
    return Reading(b.astype(np.int8), dice, cube, owner, warnings)


def labelled(folder):
    """(image, xgid) pairs from a folder with labels.json {file name: xgid}."""
    with open(os.path.join(folder, "labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    for name, xgid in labels.items():
        yield read_png(os.path.join(folder, name)), xgid


def cube_state(reading, length=0, score=(0, 0), crawford=False, jacoby=True):
    """The reading plus the settings that are not visible on the board."""
    from .cube import CubeState
    if not length:
        return CubeState(value=reading.cube, owner=reading.owner, jacoby=jacoby)
    away = (length - score[0], length - score[1])
    return CubeState(value=reading.cube, owner=reading.owner, match_length=length, my_away=away[0],
                     opp_away=away[1], crawford=crawford, post_crawford=not crawford and 1 in away)
