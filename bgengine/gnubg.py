"""Batched adapter for GNU Backgammon's command-line program (GPL-3.0, run as a
separate process; nothing from it is linked or copied).

Many positions are written into one command script, each preceded by a marker,
and the output is cut at the markers. Needs gnubg-cli: set GNUBG_CLI or install
to a standard location. Levels are gnubg's own plies: 0 = static evaluation.
"""
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_NUM = r"([01]\.\d+)"
_CUBE_PROBS = re.compile(rf"^\s*{_NUM} {_NUM} {_NUM} - {_NUM} {_NUM} {_NUM}", re.M)
_EVAL_LINE = re.compile(rf"^\s*(?:static|\d+ ply):\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}", re.M)
_CUBE_EQ = {k: re.compile(rf"^\d\. {v}\s+([+-]\d+\.\d+)", re.M)
            for k, v in (("nd", "No (?:re)?double"), ("dp", "(?:Re)?[Dd]ouble, pass"),
                         ("dt", "(?:Re)?[Dd]ouble, take"))}
_ACTION = re.compile(r"^Proper cube action: (.*?)\s*(?:\(.*\))?$", re.M)
_MOVE = re.compile(r"^\s*\d+\.\s+Cube(?:ful|less)\s+\d+-ply\s+(.+?)\s+Eq\.:\s+([+-]\d+\.\d+).*\n"
                   rf"\s*{_NUM} {_NUM} {_NUM} - {_NUM} {_NUM} {_NUM}", re.M)


def find_cli():
    local = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "gnubg", "gnubg-cli.exe")
    for c in (os.environ.get("GNUBG_CLI"), local, r"C:\Program Files (x86)\gnubg\gnubg-cli.exe",
              shutil.which("gnubg-cli"), shutil.which("gnubg"), "/usr/games/gnubg"):
        if c and os.path.isfile(c):
            return c
    return None


def apply_move(board, text):
    """Resulting position (mover's view) of a move written in gnubg notation."""
    b = [int(x) for x in board]
    for token in text.split():
        m = re.fullmatch(r"([^(]+?)(?:\((\d)\))?", token)
        path, times = m.group(1).split("/"), int(m.group(2) or 1)
        for _ in range(times):
            src = 25 if path[0].rstrip("*") == "bar" else int(path[0].rstrip("*"))
            for step in path[1:]:
                dst = 0 if step.rstrip("*") == "off" else int(step.rstrip("*"))
                b[src] -= 1
                if dst:
                    if b[dst] == -1:
                        b[dst] = 0
                        b[0] += 1
                    b[dst] += 1
                src = dst
    return np.array(b, np.int8)


class Gnubg:
    def __init__(self, plies=0, executable=None, workers=None):
        self.exe = executable or find_cli()
        if not self.exe:
            raise FileNotFoundError("gnubg-cli not found: install GNU Backgammon or set GNUBG_CLI")
        self.plies = plies
        self.workers = workers or max(1, (os.cpu_count() or 4) - 4)
        v = subprocess.run([self.exe, "--version"], capture_output=True, text=True, errors="replace")
        found = re.search(r"GNU Backgammon [^\n]+", v.stdout)
        self.version = found.group(0).strip() if found else "GNU Backgammon (unknown version)"

    def _header(self):
        lines = ["set player 0 human", "set player 1 human", "set automatic game off", "set automatic roll off",
                 "set automatic move off", "set automatic bearoff off", "set automatic doubles 0",
                 "set confirm new off", "set jacoby off", "set beavers 0", "set evaluation sameasanalysis off"]
        for kind in ("chequerplay", "cubedecision"):
            lines += [f"set evaluation {kind} eval plies {self.plies}", f"set evaluation {kind} eval cubeful on",
                      f"set evaluation {kind} eval noise 0"]
        return lines

    @staticmethod
    def _setup(q):
        a, o = q.get("away1", 0), q.get("away2", 0)
        if a:
            length = max(a, o)
            lines = [f"new match {length}", f"set score {length - o} {length - a}",
                     f"set crawford {'on' if q.get('is_crawford') else 'off'}"]
        else:
            lines = ["set jacoby " + ("on" if q.get("jacoby") else "off"), "new session"]
        lines += ["set turn 1", "set board simple " + " ".join(
            str(int(x)) for x in [q["board"][25], *q["board"][1:25], q["board"][0]])]
        if q.get("cube_value", 1) > 1:
            lines += [f"set cube value {q['cube_value']}",
                      f"set cube owner {1 if q.get('cube_owner') == 'player' else 0}"]
        return lines

    def _run(self, blocks):
        """blocks: list of command lists. Returns one output chunk per block."""
        script = self._header()
        for i, block in enumerate(blocks):
            script += [f"set player 0 name bgmark{i}z"] + block
        script.append("set player 0 name bgmarkendz")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cmd.txt")
            with open(path, "w", encoding="ascii") as f:
                f.write("\n".join(script) + "\n")
            r = subprocess.run([self.exe, "-q", "-t", "--no-rc", "-l", "C", "-c", path], capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=120 + 20 * len(blocks) * (1 + 20 * self.plies))
        out = r.stdout + r.stderr
        marks = list(re.finditer(r"known as [`'\"]?bgmark(\d+|end)z", out))
        parts = {m.group(1): out[m.end():n.start()] for m, n in zip(marks, marks[1:])}
        if len(parts) != len(blocks):
            raise RuntimeError(f"gnubg returned {len(parts)} of {len(blocks)} blocks:\n{out[-2000:]}")
        return [parts[str(i)] for i in range(len(blocks))]

    def _batched(self, blocks, size=200):
        chunks = [blocks[i:i + size] for i in range(0, len(blocks), size)]
        with ThreadPoolExecutor(self.workers) as ex:
            return [x for part in ex.map(self._run, chunks) for x in part]

    def evaluate(self, queries):
        """Per query: dict with probs (win, wg, wbg, lg, lbg) and, where gnubg
        offers a cube action, eq_nd / eq_dt / eq_dp / should_double / should_take."""
        out = []
        for text in self._batched([self._setup(q) + ["eval", "hint"] for q in queries]):
            m = _CUBE_PROBS.search(text)
            if m:
                g = [float(x) for x in m.groups()]
                probs = [g[0], g[1], g[2], g[4], g[5]]
            else:
                lines = _EVAL_LINE.findall(text)
                if not lines:
                    raise RuntimeError(f"no evaluation in gnubg output:\n{text}")
                probs = [float(x) for x in lines[-1]]
            r = {"probs": probs}
            eq = {k: rx.search(text) for k, rx in _CUBE_EQ.items()}
            act = _ACTION.search(text)
            if all(eq.values()) and act:
                a = act.group(1).lower()
                r.update({f"eq_{k}": float(v.group(1)) for k, v in eq.items()})
                r["should_double"] = a.startswith(("double", "redouble"))
                r["should_take"] = "pass" not in a if r["should_double"] else r["eq_dt"] < r["eq_dp"]
            out.append(r)
        return out

    def rank(self, items, keep=40):
        """items: (query, d1, d2). Returns per item [(resulting board, probs, equity), ...]
        best first. Equity is gnubg's cubeful move equity."""
        blocks = [self._setup(q) + [f"set dice {d1} {d2}", f"hint {keep}"] for q, d1, d2 in items]
        out = []
        for (q, _, _), text in zip(items, self._batched(blocks, size=50)):
            moves = []
            for m in _MOVE.finditer(text):
                g = [float(x) for x in m.groups()[2:]]
                moves.append((apply_move(q["board"], m.group(1)), [g[0], g[1], g[2], g[4], g[5]],
                              float(m.group(2))))
            out.append(moves)
        return out
