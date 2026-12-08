"""wildbg teacher and data reader.

Networks and rollout CSVs: github.com/carsten-wenderdel/wildbg-training (CC0).
The input encoding follows crates/engine/src/inputs.rs of wildbg (MIT or
Apache-2.0), reimplemented here. Set WILDBG_DATA to the repository's data/
folder; running the networks needs `onnxruntime`.
"""
import csv
import os

import numpy as np

from .board import is_contact
from .posid import from_position_id

# rollout files without the known mis-encoded IDs (0009/0010/0012/0015) and
# without the early nearly-random iterations (0001-0007)
ROLLOUT_FILES = ("0016/race.csv", "0017/contact.csv", "0020/contact.csv", "0021/contact.csv", "0022/race.csv")


def data_dir():
    home = os.path.expanduser("~")
    for d in (os.environ.get("WILDBG_DATA"),
              os.path.join(home, "Downloads", "bgengine-deps", "wildbg", "extracted", "wildbg-training-main", "data")):
        if d and os.path.isdir(d):
            return d
    return None


def _td(out, col, counts):
    out[:, col] = counts == 1
    out[:, col + 1] = counts == 2
    out[:, col + 2] = counts >= 3
    out[:, col + 3] = np.maximum(counts - 3, 0)


def encode(boards, contact):
    b = np.array(boards, np.int64)
    b[:, 0] = -b[:, 0]  # we store the opponent's bar as a positive count, wildbg as negative
    x = np.zeros((len(b), 202 if contact else 186), np.float32)
    x[:, 0] = 15 - np.maximum(b, 0).sum(1)
    x[:, 1] = 15 + np.minimum(b, 0).sum(1)
    if contact:
        _td(x, 2, b[:, 25])
        for j in range(24):
            _td(x, 6 + 4 * j, b[:, j + 1])
        for i in range(25):
            _td(x, 102 + 4 * i, -b[:, i])
    else:
        for j in range(23):
            _td(x, 2 + 4 * j, b[:, j + 1])
            _td(x, 94 + 4 * j, -b[:, j + 2])
    return x


class Wildbg:
    """Static evaluation with wildbg's nets (contact #21, race #18 in folder 0022)."""

    def __init__(self, data=None):
        import onnxruntime as ort
        data = data or data_dir()
        if not data:
            raise FileNotFoundError("wildbg data not found: set WILDBG_DATA")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.nets = {c: ort.InferenceSession(os.path.join(data, f), opts, providers=["CPUExecutionProvider"])
                     for c, f in ((True, "0021/contact.onnx"), (False, "0022/race.onnx"))}
        self.version = "wildbg nets contact 0021, race 0022 (static)"

    def raw(self, boards, contact):
        s = self.nets[contact]
        # the exported graphs have a fixed batch size of one
        name, x = s.get_inputs()[0].name, encode(boards, contact)
        return np.concatenate([s.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))])

    def evaluate(self, boards):
        """(n,5) win, win g, win bg, lose g, lose bg for the side on roll."""
        boards = np.asarray(boards, np.int8)
        out = np.zeros((len(boards), 5), np.float32)
        contact = np.array([is_contact(b) for b in boards], bool)
        for c in (True, False):
            ids = np.flatnonzero(contact == c)
            if len(ids) == 0:
                continue
            p = self.raw(boards[ids], c).astype(np.float64)
            if (p < -1e-4).any() or np.abs(p.sum(1) - 1).max() > 1e-3:  # logits: softmax
                p = np.exp(p - p.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
            w, wg, wbg, l, lg, lbg = p.T
            out[ids] = np.stack([w + wg + wbg, wg + wbg, wbg, lg + lbg, lbg], 1)
        return out


def load_rollouts(data=None, files=ROLLOUT_FILES):
    """Boards, probabilities and source index from the rollout CSVs. A position
    that appears in several files keeps the label of the latest rollout."""
    data = data or data_dir()
    rows = {}
    for k, f in enumerate(files):
        with open(os.path.join(data, f), newline="") as fh:
            for r in csv.DictReader(fh):
                rows[r["position_id"]] = ([float(r[c]) for c in ("win", "win_g", "win_bg", "lose_g", "lose_bg")], k)
    boards, probs, src = [], [], []
    for pid, (p, k) in rows.items():
        try:
            b = from_position_id(pid)
        except ValueError:
            continue
        boards.append(b)
        probs.append(p)
        src.append(k)
    return np.array(boards, np.int8), np.array(probs, np.float32), np.array(src, np.int8)
