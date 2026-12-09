"""Train a candidate, test it against the champion and, only if asked, promote it.

    python tools/pipeline.py --out models/new --data data/expert/deep3 [--epochs 30 --lr 3e-4]
    python tools/pipeline.py --candidate models/deep_control/best.npz
    ... add --promote only with the owner's approval

Three checks, all required: stronger than the champion head to head (whole 95%
interval above zero), no more checker error on the held-out set, and no clearly
worse result against Open Sage. Promotion archives the champion first and puts it
back if the new file fails to load and play.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CHAMPION = os.path.join(ROOT, "models", "champion.npz")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def checks(strength, error_new, error_old, sage_new, sage_old):
    """Pass or fail for each requirement. sage_*: (points per game, 95% interval)."""
    return {"stronger head to head": strength[0] - strength[1] > 0,
            "checker error not higher": error_new <= error_old,
            "not worse against Open Sage": sage_new[0] - sage_old[0] > -(sage_new[1] ** 2 + sage_old[1] ** 2) ** 0.5}


def smoke(path):
    """The model must load and choose a legal opening at 0 and 1 ply."""
    from bgengine.board import start_position
    from bgengine.engine import Engine
    from bgengine.movegen import legal_moves
    engine = Engine(path)
    legal = {b.tobytes() for b in legal_moves(start_position(), 3, 1)[0]}
    for ply in (0, 1):
        if engine.best_move(start_position(), 3, 1, ply=ply).board.tobytes() not in legal:
            raise RuntimeError("illegal move")


def promote(candidate, champion=CHAMPION, check=smoke):
    """Replace the champion file; returns the backup path. Restores on any failure."""
    old, new = sha(champion), sha(candidate)
    archive = os.path.join(os.path.dirname(champion), "archive")
    os.makedirs(archive, exist_ok=True)
    backup = os.path.join(archive, f"champion_before_{time.strftime('%Y%m%d_%H%M%S')}_{old[:8]}.npz")
    shutil.copyfile(champion, backup)
    if sha(backup) != old:
        raise RuntimeError("backup does not match the champion; nothing changed")

    def install(source):
        temp = champion + ".new"
        shutil.copyfile(source, temp)
        os.replace(temp, champion)

    try:
        install(candidate)
        if sha(champion) != new:
            raise RuntimeError("installed file does not match the candidate")
        check(champion)
    except BaseException:
        install(backup)
        if sha(champion) != old:
            raise RuntimeError(f"RESTORE FAILED: copy {backup} over {champion} by hand")
        raise
    return backup


def checker_error(path):
    from tools.error_by_type import losses
    values = [v for group in losses(path, 0).values() for v in group]
    if not values:
        raise ValueError("no held-out decisions (data/fresh_*.pkl); build them with tools/fresh_error.py")
    return 1000 * sum(values) / len(values)


def evaluate(candidate, pairs, sage_pairs, folder):
    from bgengine import compete
    from bgengine.arena import head_to_head
    from bgengine.nn import Net
    r = head_to_head(Net.load(candidate), Net.load(CHAMPION), pairs, seed=4242)
    result = {"head_to_head": (r["ppg"], r["ci95"]), "error_candidate": checker_error(candidate),
              "error_champion": checker_error(CHAMPION)}
    sage = [(0.0, 0.0), (0.0, 0.0)]
    # the slow Open Sage games are pointless once a required check has already failed
    result["sage_skipped"] = r["ppg"] - r["ci95"] <= 0 or result["error_candidate"] > result["error_champion"]
    if not result["sage_skipped"]:
        sage = []
        for name, model in (("candidate", candidate), ("champion", CHAMPION)):
            s = compete.run(os.path.join(folder, f"sage_{name}_{sha(model)[:8]}.jsonl"), model, "sage@1ply",
                            sage_pairs, cube=False, seed=20261208)
            sage.append((s["value"], s["ci95"]))
    result.update(sage_candidate=sage[0], sage_champion=sage[1])
    result["checks"] = checks(result["head_to_head"], result["error_candidate"], result["error_champion"], *sage)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--candidate", help="test an existing model")
    what.add_argument("--data", help="train a new one from this dataset (needs --out)")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--pairs", type=int, default=100000)
    ap.add_argument("--sage-pairs", type=int, default=20000)
    ap.add_argument("--promote", action="store_true", help="replace the champion if every check passes")
    args = ap.parse_args(argv)
    candidate = args.candidate
    if args.data:
        if not args.out:
            ap.error("--data needs --out")
        from tools.distill import main as distill
        distill(["--data", args.data, "--init", CHAMPION, "--out", args.out, "--epochs", str(args.epochs),
                 "--lr", str(args.lr), "--max-minutes", str(args.max_minutes)])
        candidate = os.path.join(args.out, "best.npz")
    folder = os.path.join(ROOT, "logs", "pipeline")
    os.makedirs(folder, exist_ok=True)
    result = evaluate(candidate, args.pairs, args.sage_pairs, folder)
    print(f"head to head {result['head_to_head'][0]:+.4f} +/- {result['head_to_head'][1]:.4f} ppg")
    print(f"checker error {result['error_candidate']:.2f} vs champion {result['error_champion']:.2f} millipoints")
    print(f"vs Open Sage {result['sage_candidate'][0]:+.4f} vs champion {result['sage_champion'][0]:+.4f} ppg")
    for name, ok in result["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    passed = all(result["checks"].values())
    backup = promote(candidate) if args.promote and passed else None
    with open(os.path.join(ROOT, "logs", "promotions.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "candidate": candidate,
                            "candidate_sha256": sha(candidate), "promoted": bool(backup), **result}) + "\n")
    if backup:
        print(f"promoted; previous champion saved to {backup}")
    else:
        print("passed; not promoted (use --promote after approval)" if passed else "not promoted")


if __name__ == "__main__":
    main()
