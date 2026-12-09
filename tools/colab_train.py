"""Train a bgengine network on a GPU (Google Colab) with the engine's own encoder, and export a
.npz that bgengine loads as it is. Nothing here is reimplemented: the inputs come from
bgengine.encoding (the 200 base inputs and, with --extra-features, the 34 hand-made ones), the
training loop is tools/distill.py (PyTorch on the GPU when one is present), the file format is
bgengine.nn.Net. The script finishes by loading the file with bgengine and checking that the
engine reproduces the network's outputs on held-out positions.

On this PC:
    python tools/make_colab_bundle.py          # bgengine_colab.zip: code, tests, champion, tables
    copy data/expert/contact3 and data/expert/race (train.npz, val.npz each) to Google Drive
In Colab (Runtime > Change runtime type > GPU), in a notebook:
    from google.colab import drive; drive.mount('/content/drive')
    !unzip -q /content/drive/MyDrive/bgengine_colab.zip -d /content/bg
    !pip -q install numba numpy torch          # usually preinstalled
    %cd /content/bg
    %run tools/colab_train.py --data /content/drive/MyDrive/contact3 --extra-features --epochs 40 \
         --batch 4096 --lr 3e-4 --out /content/drive/MyDrive/colab_contact
    # a race network, attached to the contact network into one file the engine loads:
    %run tools/colab_train.py --data /content/drive/MyDrive/race --epochs 40 --out /content/race
    %run tools/colab_train.py --combine /content/drive/MyDrive/colab_contact/best.npz /content/race/best.npz \
         --out /content/drive/MyDrive/combined.npz
Copy the result back to models/ on this PC and test it with tools/pipeline.py --candidate FILE; it
never replaces models/champion.npz by itself. Bigger networks: --hidden 512 (random start, no --init).

Note from the CPU experiments (BENCHMARKS.md): fitting a teacher's labels more closely did not make
play stronger (Round 1, the supervised features network and the race network were all weaker than F
head to head), so more GPU hours of the same distillation are not expected to help by themselves.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from bgengine.nn import Net  # noqa: E402


def gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def combine(contact, race, out):
    net = Net.load(contact)
    net.race = Net.load(race)
    net.meta = {"combined": [os.path.basename(contact), os.path.basename(race)]}
    net.save(out)
    print("wrote", out, "(contact network + race network)")


def check(path, data):
    """The engine's evaluation of held-out positions must match the training-time network."""
    z = np.load(os.path.join(data, "val.npz"))
    boards, probs = z["board"][:2000], z["probs"][:2000]
    mine = Net.load(path).eval(boards)
    eq = lambda a: 2 * a[:, 0] - 1 + a[:, 1] - a[:, 3] + a[:, 2] - a[:, 4]
    mae = float(np.abs(eq(mine) - eq(probs)).mean())
    print(f"engine check: loaded {path}, equity MAE vs labels on {len(boards)} held-out positions {mae:.4f}")
    assert mae < 0.2, "the exported network does not reproduce the labels: wrong encoder or file"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder with train.npz and val.npz (board, probs, meta)")
    ap.add_argument("--init", default=os.path.join(ROOT, "models", "champion.npz"),
                    help="start from this network ('none' for a random one of --hidden units)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--extra-features", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-minutes", type=float, default=240)
    ap.add_argument("--out", required=True, help="folder (training) or file (--combine)")
    ap.add_argument("--combine", nargs=2, metavar=("CONTACT", "RACE"))
    args = ap.parse_args()
    if args.combine:
        return combine(*args.combine, args.out)
    if not args.data:
        ap.error("--data is required for training")
    print("GPU available:", gpu(), "" if gpu() else "(training on the CPU is slow; pick a GPU runtime)")
    from tools.distill import main as distill
    argv = ["--data", args.data, "--out", args.out, "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--lr", str(args.lr), "--max-minutes", str(args.max_minutes)]
    argv += ["--hidden", str(args.hidden)] if args.init == "none" else ["--init", args.init]
    if args.extra_features:
        argv.append("--extra-features")
    distill(argv)
    check(os.path.join(args.out, "best.npz"), args.data)


if __name__ == "__main__":
    main()
