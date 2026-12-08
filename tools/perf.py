"""Speed and memory of inference and search on this machine.

    python tools/perf.py name=PATH [name=PATH ...]
"""
import ctypes
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.engine import Engine  # noqa: E402
from bgengine.expert import sample_positions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def peak_mb():
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class C(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "f")]
    c = C()
    c.cb = ctypes.sizeof(C)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.peak / 1e6)


def main():
    out = []
    first = Engine(sys.argv[1].split("=", 1)[1])
    boards, _, dice = sample_positions(first, 4000, seed=1234)
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        eng = Engine(path)
        eng.net.eval(boards[:10])
        for ply in (0, 1, 2):
            eng.best_move(boards[0], 3, 1, ply=ply)  # compile / warm up
        r = {"model": name, "hidden": eng.net.hidden,
             "parameters": int(sum(getattr(eng.net, k).size for k in ("W1", "b1", "W2", "b2"))),
             "file_kb": round(os.path.getsize(path) / 1e3)}
        t = time.perf_counter()
        for _ in range(10):
            eng.net.eval(boards)
        r["static_evals_per_s_1thread"] = round(10 * len(boards) / (time.perf_counter() - t))
        for ply, n in ((0, 1000), (1, 200), (2, 15)):
            ts = []
            cpu = time.process_time()
            wall = time.perf_counter()
            for b, d in zip(boards[100:100 + n], dice[100:100 + n]):
                t = time.perf_counter()
                eng.best_move(b, int(d[0]), int(d[1]), ply=ply)
                ts.append(time.perf_counter() - t)
            r[f"ply{ply}_ms_mean"] = round(1000 * float(np.mean(ts)), 2)
            r[f"ply{ply}_ms_p95"] = round(1000 * float(np.percentile(ts, 95)), 2)
            r[f"ply{ply}_cores_used"] = round((time.process_time() - cpu) / (time.perf_counter() - wall), 1)
        r["peak_ram_mb"] = peak_mb()
        out.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(ROOT, "logs", "perf.jsonl"), "a") as f:
        for r in out:
            r["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
