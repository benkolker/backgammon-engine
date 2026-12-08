"""Zip the code, tests, configs and champion for upload to Google Drive."""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bgengine_colab.zip")


def main():
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("bgengine", "tools", "tests", "configs"):
            for dirpath, dirs, names in os.walk(os.path.join(ROOT, folder)):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for n in names:
                    p = os.path.join(dirpath, n)
                    z.write(p, os.path.relpath(p, ROOT))
        for f in ("models/champion.npz", "data/bearoff.npz", "data/met15.npz", "requirements.txt"):
            if os.path.exists(os.path.join(ROOT, f)):
                z.write(os.path.join(ROOT, f), f)
    print(OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
