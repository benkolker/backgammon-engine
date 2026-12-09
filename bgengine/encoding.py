"""Neural-network input encoding.

Always from the point of view of the player on roll. Layout (NFEAT = 200):

  0..95    my checkers, 4 units per point 1..24: n>=1, n>=2, n>=3, (n-3)/2
  96..191  opponent checkers, same scheme, on the same point indices
  192,193  my bar / 2, opponent bar / 2
  194,195  my borne off / 15, opponent borne off / 15
  196,197  my pip count / 167, opponent pip count / 167
  198      contact flag (1 if checkers can still interact)
  199      (opponent pips - my pips) / 40, clipped to [-2, 2]

The 196-unit base is the classic Tesauro-style truncated unary encoding
(also used, per its paper, by PureTD); the last 4 units are cheap race
features that a small network otherwise has to learn from scratch.

Inputs are sparse: only ~50 of 200 units are non-zero, which the network
code exploits (see nn.py).
"""
import numpy as np
from numba import njit

from .board import pip_counts, is_contact, checkers_on_board

NFEAT = 200            # the base encoding every network understands
NEXTRA = 34            # hand-made features 200..233, used by networks whose W1 has more than NFEAT rows
NMAX = 256             # buffer size that fits either


@njit(cache=True)
def encode_sparse(b, idx, val):
    """Write non-zero features into idx/val (length >= NFEAT). Returns count."""
    k = 0
    for i in range(1, 25):
        v = b[i]
        if v > 0:
            base = (i - 1) * 4
            n = v
        elif v < 0:
            base = 96 + (i - 1) * 4
            n = -v
        else:
            continue
        idx[k] = base; val[k] = 1.0; k += 1
        if n >= 2:
            idx[k] = base + 1; val[k] = 1.0; k += 1
        if n >= 3:
            idx[k] = base + 2; val[k] = 1.0; k += 1
        if n > 3:
            idx[k] = base + 3; val[k] = (n - 3) / 2.0; k += 1
    if b[25] > 0:
        idx[k] = 192; val[k] = b[25] / 2.0; k += 1
    if b[0] > 0:
        idx[k] = 193; val[k] = b[0] / 2.0; k += 1
    m, o = checkers_on_board(b)
    if m < 15:
        idx[k] = 194; val[k] = (15 - m) / 15.0; k += 1
    if o < 15:
        idx[k] = 195; val[k] = (15 - o) / 15.0; k += 1
    mp, op = pip_counts(b)
    idx[k] = 196; val[k] = mp / 167.0; k += 1
    idx[k] = 197; val[k] = op / 167.0; k += 1
    if is_contact(b):
        idx[k] = 198; val[k] = 1.0; k += 1
    d = (op - mp) / 40.0
    if d > 2.0:
        d = 2.0
    elif d < -2.0:
        d = -2.0
    if d != 0.0:
        idx[k] = 199; val[k] = d; k += 1
    return k


@njit(cache=True)
def encode_dense(b):
    x = np.zeros(NFEAT, dtype=np.float32)
    idx = np.empty(NFEAT, dtype=np.int64)
    val = np.empty(NFEAT, dtype=np.float32)
    k = encode_sparse(b, idx, val)
    for t in range(k):
        x[idx[t]] = val[t]
    return x


@njit(cache=True)
def _shots(b, sign, out):
    """Rolls (of 36) that hit a blot, split into direct (one die) and indirect (a sum, or a
    double stepped through). sign=1: the opponent shoots at my blots; sign=-1: I shoot at
    the opponent's. Made points of the target side block intermediate landings; a bar
    checker is the only shooter while one is on the bar. out[0], out[1] = direct, indirect."""
    step = 1 if sign == 1 else -1
    bar_j = 0 if sign == 1 else 25
    n_bar = b[0] if sign == 1 else b[25]
    direct = 0
    indirect = 0
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            hit_d = False
            hit_i = False
            for i in range(1, 25):
                if b[i] * sign != 1:
                    continue
                for j in range(0, 26):
                    if j == bar_j:
                        have = n_bar > 0
                    elif j >= 1 and j <= 24:
                        have = b[j] * sign < 0 and n_bar == 0
                    else:
                        have = False
                    if not have:
                        continue
                    dist = (i - j) * step
                    if dist < 1:
                        continue
                    if d1 == dist or d2 == dist:
                        hit_d = True
                    elif d1 != d2 and dist == d1 + d2:
                        if b[j + step * d1] * sign < 2 or b[j + step * d2] * sign < 2:
                            hit_i = True
                    elif d1 == d2 and dist % d1 == 0 and dist // d1 <= 4:
                        ok = True
                        for m in range(1, dist // d1):
                            if b[j + step * d1 * m] * sign >= 2:
                                ok = False
                        if ok:
                            hit_i = True
            if hit_d:
                direct += 1
            elif hit_i:
                indirect += 1
    out[0] = direct
    out[1] = indirect

@njit(cache=True)
def _run(b, sign, lo, hi):
    """Longest run of consecutive points in lo..hi held (2+ checkers) by `sign`'s owner."""
    best = 0
    cur = 0
    start = 0
    best_start = 0
    for i in range(lo, hi + 1):
        if b[i] * sign >= 2:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best = cur
                best_start = start
        else:
            cur = 0
    return best, best_start


@njit(cache=True)
def encode_extra(b, idx, val, k):
    """Append the hand-made features (index NFEAT.. NFEAT+NEXTRA-1) to idx/val."""
    f = np.zeros(NEXTRA, dtype=np.float32)
    my_back = 0
    if b[25] > 0:
        my_back = 25
    else:
        for i in range(24, 0, -1):
            if b[i] > 0:
                my_back = i
                break
    opp_back = 25
    if b[0] > 0:
        opp_back = 0
    else:
        for i in range(1, 25):
            if b[i] < 0:
                opp_back = i
                break
    contact = my_back > opp_back
    if contact:
        nme = 0
        nop = 0
        esc_me = 0.0
        esc_op = 0.0
        for i in range(1, 26):
            if b[i] > 0 and i > opp_back:
                nme += b[i]
                esc_me += b[i] * (i - opp_back)
        for i in range(0, 25):
            if b[i] < 0 and i < my_back:
                nop -= b[i]
                esc_op += -b[i] * (my_back - i)
        if b[0] > 0 and 0 < my_back:
            nop += b[0]
            esc_op += b[0] * my_back
        f[0] = nme / 15.0
        f[1] = nop / 15.0
        f[2] = min(esc_me / 100.0, 2.0)
        f[3] = min(esc_op / 100.0, 2.0)
        f[4] = my_back / 25.0
        f[5] = (25 - opp_back) / 25.0
        # containment: made points within six pips in front of the other side's rearmost checker
        c1 = 0
        for j in range(opp_back + 1, opp_back + 7):
            if 1 <= j <= 24 and b[j] >= 2:
                c1 += 1
        c2 = 0
        for j in range(my_back - 6, my_back):
            if 1 <= j <= 24 and b[j] <= -2:
                c2 += 1
        f[14] = c1 / 6.0
        f[15] = c2 / 6.0
        pm, sm = _run(b, 1, 1, 24)
        po, so = _run(b, -1, 1, 24)
        f[12] = (pm if sm > opp_back else 0) / 6.0
        f[13] = (po if so + po - 1 < my_back else 0) / 6.0
        f[26] = 1.0 if (nme > 0 and nop > 0) else 0.0
        f[27] = 1.0 if ((nme > 0) != (nop > 0)) else 0.0
    hm = 0
    om = 0
    for i in range(1, 7):
        if b[i] >= 2:
            hm += 1
    for i in range(19, 25):
        if b[i] <= -2:
            om += 1
    f[6] = hm / 6.0
    f[7] = om / 6.0
    x = 0
    y = 0
    for i in range(7, 13):
        if b[i] >= 2:
            x += 1
    for i in range(13, 19):
        if b[i] <= -2:
            y += 1
    f[8] = x / 6.0
    f[9] = y / 6.0
    pm, sm = _run(b, 1, 1, 24)
    po, so = _run(b, -1, 1, 24)
    f[10] = pm / 6.0
    f[11] = po / 6.0
    bm = 0
    bo = 0
    for i in range(1, 25):
        if b[i] == 1:
            bm += 1
        elif b[i] == -1:
            bo += 1
    f[16] = bm / 5.0
    f[17] = bo / 5.0
    if contact:
        s = np.zeros(2, dtype=np.int64)
        if bm > 0:
            _shots(b, 1, s)
            f[18] = s[0] / 36.0
            f[19] = s[1] / 36.0
        if bo > 0:
            _shots(b, -1, s)
            f[20] = s[0] / 36.0
            f[21] = s[1] / 36.0
    hc = 0
    oc = 0
    dm = 0
    do = 0
    for i in range(1, 7):
        if b[i] > 0:
            hc += b[i]
            if i <= 3:
                dm += b[i]
    for i in range(19, 25):
        if b[i] < 0:
            oc -= b[i]
            if i >= 22:
                do -= b[i]
    f[22] = hc / 15.0
    f[23] = oc / 15.0
    f[24] = dm / 15.0
    f[25] = do / 15.0
    if contact:
        f[28] = 1.0 if dm >= 6 else 0.0
        f[29] = 1.0 if do >= 6 else 0.0
    back_me = b[25]
    anch_me = 0
    for i in range(19, 25):
        if b[i] > 0:
            back_me += b[i]
        if b[i] >= 2:
            anch_me += 1
    back_op = b[0]
    anch_op = 0
    for i in range(1, 7):
        if b[i] < 0:
            back_op -= b[i]
        if b[i] <= -2:
            anch_op += 1
    f[30] = back_me / 15.0
    f[31] = back_op / 15.0
    f[32] = anch_me / 3.0
    f[33] = anch_op / 3.0
    for t in range(NEXTRA):
        if f[t] != 0.0:
            idx[k] = NFEAT + t
            val[k] = f[t]
            k += 1
    return k


@njit(cache=True)
def encode_n(b, idx, val, nf):
    """Base encoding, plus the hand-made features when the network has the rows for them."""
    k = encode_sparse(b, idx, val)
    if nf > NFEAT:
        k = encode_extra(b, idx, val, k)
    return k


def encode_dense_n(b, nf=NFEAT + NEXTRA):
    x = np.zeros(nf, dtype=np.float32)
    idx = np.empty(NMAX, dtype=np.int64)
    val = np.empty(NMAX, dtype=np.float32)
    k = encode_n(np.asarray(b, dtype=np.int8), idx, val, nf)
    x[idx[:k]] = val[:k]
    return x