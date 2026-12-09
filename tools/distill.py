"""Supervised training of the student network on expert-labelled positions.

    python tools/distill.py --data data/expert/sage1 --init models/champion.npz --out models/distill

Modes (--mode):
  distill    all positions equally
  difficult  weight positions where teacher and student disagree
  cube       weight positions near a double or take boundary
Uses PyTorch (and a GPU if present) when installed, otherwise NumPy. Writes
latest.npz / best.npz (lowest validation loss) in the engine's own format and
state.npz for resuming. It never touches models/champion.npz.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bgengine.encoding import NEXTRA, NFEAT, encode_dense_n  # noqa: E402
from bgengine.nn import Net  # noqa: E402

KEYS = ("W1", "b1", "W2", "b2")


def load_split(path, nf=NFEAT):
    z = np.load(path, allow_pickle=False)
    x = np.stack([encode_dense_n(b, nf) for b in z["board"]]).astype(np.float32)
    return x, z["probs"].astype(np.float32), z


def weights_for(z, mode):
    w = np.ones(len(z["probs"]), np.float32)
    if mode == "difficult":
        w += np.minimum(z["disagreement"] / 0.05, 5.0)
    elif mode == "cube":
        close = np.minimum(np.abs(z["eq_nd"] - np.minimum(z["eq_dt"], z["eq_dp"])),
                           np.abs(z["eq_dt"] - z["eq_dp"]))
        w += 4.0 * (close < 0.10)
    return w / w.mean()


def forward(p, x):
    h = 1.0 / (1.0 + np.exp(-(x @ p["W1"] + p["b1"])))
    return h, 1.0 / (1.0 + np.exp(-(h @ p["W2"].T + p["b2"])))


def bce(y, t, w):
    y = np.clip(y, 1e-6, 1 - 1e-6)
    return float((w[:, None] * -(t * np.log(y) + (1 - t) * np.log(1 - y))).mean())


def numpy_grads(p, x, t, w):
    h, y = forward(p, x)
    d = (y - t) * w[:, None] / len(x)  # d(sum-of-outputs cross-entropy)/d(logit)
    dh = (d @ p["W2"]) * h * (1 - h)
    return {"W2": d.T @ h, "b2": d.sum(0), "W1": x.T @ dh, "b1": dh.sum(0)}


class NumpyAdam:
    def __init__(self, p):
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def step(self, x, t, w, lr):
        g = numpy_grads(self.p, x, t, w)
        self.t += 1
        for k in KEYS:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    def params(self):
        return self.p


class TorchAdam:
    """Same model and loss on PyTorch (GPU if available)."""

    def __init__(self, p):
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.p = {k: torch.tensor(v, device=self.dev, requires_grad=True) for k, v in p.items()}
        self.opt = torch.optim.Adam(list(self.p.values()))

    def step(self, x, t, w, lr):
        torch, p = self.torch, self.p
        x, t, w = (torch.from_numpy(np.ascontiguousarray(a)).to(self.dev) for a in (x, t, w))
        z = torch.sigmoid(x @ p["W1"] + p["b1"]) @ p["W2"].T + p["b2"]
        loss = (w[:, None] * torch.nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none"))
        loss = loss.sum() / len(x)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def params(self):
        return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.p.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", help="checkpoint to start from (omit for random)")
    ap.add_argument("--hidden", type=int, default=256, help="only used without --init")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("distill", "difficult", "cube"), default="distill")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="peak rate; 1e-3 moved F's weights ~14% for no validation gain (Round 1)")
    ap.add_argument("--max-minutes", type=float, default=30)
    ap.add_argument("--numpy", action="store_true", help="force the NumPy backend")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--extra-features", action="store_true",
                    help="add the hand-made inputs (zero weights, so the network starts out unchanged)")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    state = os.path.join(args.out, "state.npz")
    start, best = 0, float("inf")
    if args.resume and os.path.exists(state):
        s = np.load(state)
        start, best = int(s["epoch"]), float(s["best"])
        net = Net.load(os.path.join(args.out, "latest.npz"))
    else:
        net = Net.load(args.init) if args.init else Net(hidden=args.hidden)
        if args.extra_features and net.W1.shape[0] == NFEAT:
            net.W1 = np.vstack([net.W1, np.zeros((NEXTRA, net.hidden), np.float32)])
    nf = net.W1.shape[0]
    assert nf in (NFEAT, NFEAT + NEXTRA)
    x, t, z = load_split(os.path.join(args.data, "train.npz"), nf)
    w = weights_for(z, args.mode)
    xv, tv, zv = load_split(os.path.join(args.data, "val.npz"), nf)
    wv = np.ones(len(xv), np.float32)
    p = {k: getattr(net, k).copy() for k in KEYS}
    backend = NumpyAdam
    if not args.numpy:
        try:
            import torch  # noqa: F401
            backend = TorchAdam
        except ImportError:
            pass
    opt = backend(p)
    print(f"{backend.__name__} on {getattr(opt, 'dev', 'cpu')}: {len(x)} train, {len(xv)} val, "
          f"start val loss {bce(forward(p, xv)[1], tv, wv):.5f}", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(start)
    for epoch in range(start, args.epochs):
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * epoch / args.epochs)))
        order = rng.permutation(len(x))
        for s in range(0, len(x) - args.batch + 1, args.batch):
            i = order[s:s + args.batch]
            opt.step(x[i], t[i], w[i], lr)
        cur = opt.params()
        y = forward(cur, xv)[1]
        loss = bce(y, tv, wv)
        eq = lambda a: 2 * a[:, 0] - 1 + a[:, 1] - a[:, 3] + a[:, 2] - a[:, 4]
        mae = float(np.abs(eq(y) - eq(tv)).mean())
        meta = {"trained": "distill", "mode": args.mode, "epoch": epoch + 1, "teacher": json.loads(str(z["meta"]))}
        out = Net(**{k: cur[k] for k in KEYS}, meta=meta)
        out.save(os.path.join(args.out, "latest.npz"))
        if loss < best:
            best = loss
            out.save(os.path.join(args.out, "best.npz"))
        np.savez(state, epoch=epoch + 1, best=best)  # optimiser moments restart on resume
        rec = {"epoch": epoch + 1, "val_loss": round(loss, 5), "val_equity_mae": round(mae, 4),
               "seconds": round(time.time() - t0, 1)}
        with open(os.path.join(args.out, "log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
        if time.time() - t0 > args.max_minutes * 60:
            print("time budget reached")
            break


if __name__ == "__main__":
    main()
