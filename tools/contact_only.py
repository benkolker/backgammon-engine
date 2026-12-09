"""Keep only the contact positions of a labelled dataset (what the contact network is trained on)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bgengine.board import is_contact

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for name in ("train", "val"):
    z = np.load(os.path.join(src, name + ".npz"))
    keep = np.array([is_contact(b) for b in z["board"]])
    np.savez_compressed(os.path.join(dst, name + ".npz"), board=z["board"][keep], probs=z["probs"][keep], meta=z["meta"])
    print(name, int(keep.sum()), "of", len(keep))
