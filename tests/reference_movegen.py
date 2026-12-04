"""Deliberately simple, independent pure-Python move generator used only to
cross-check the optimised Numba generator. It enumerates every dice order and
every checker choice recursively, with no pruning or deduplication tricks, and
applies the rules in their textbook form."""


def _all_home(b):
    return b[25] == 0 and all(b[i] <= 0 for i in range(7, 25))


def _single(b, d):
    """All (newboard) after playing one die d."""
    out = []
    if b[25] > 0:
        dest = 25 - d
        if b[dest] >= -1:
            nb = list(b)
            nb[25] -= 1
            if nb[dest] == -1:
                nb[dest] = 0
                nb[0] += 1
            nb[dest] += 1
            out.append(nb)
        return out
    for src in range(1, 25):
        if b[src] <= 0:
            continue
        dest = src - d
        if dest >= 1:
            if b[dest] <= -2:
                continue
        else:
            if not _all_home(b):
                continue
            if dest < 0 and any(b[i] > 0 for i in range(src + 1, 25)):
                continue
        nb = list(b)
        nb[src] -= 1
        if dest >= 1:
            if nb[dest] == -1:
                nb[dest] = 0
                nb[0] += 1
            nb[dest] += 1
        out.append(nb)
    return out


def _seq(b, dice):
    """Yield (final board, dice used list)."""
    if not dice:
        yield b, []
        return
    any_move = False
    for i, d in enumerate(dice):
        rest = dice[:i] + dice[i + 1:]
        for nb in _single(b, d):
            any_move = True
            for fb, used in _seq(nb, rest):
                yield fb, [d] + used
    if not any_move:
        yield b, []


def reference_plays(b, d1, d2):
    b = [int(x) for x in b]
    dice = [d1] * 4 if d1 == d2 else [d1, d2]
    results = list(_seq(b, dice))
    maxn = max(len(u) for _, u in results)
    results = [(fb, u) for fb, u in results if len(u) == maxn]
    if maxn == 1 and d1 != d2:
        hi = max(d1, d2)
        if any(u[0] == hi for _, u in results):
            results = [(fb, u) for fb, u in results if u[0] == hi]
    return {tuple(fb) for fb, _ in results}
