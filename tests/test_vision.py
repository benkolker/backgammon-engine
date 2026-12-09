import struct
import zlib

import numpy as np
import pytest

from bgengine.board import start_position
from bgengine.cli import main
from bgengine.vision import calibrate, read_board, read_png
from bgengine.xgid import to_xgid
from tools.vision_accuracy import positions, render, run


def write_png(path, img):
    """Uses all five PNG row filters, so reading them is tested."""
    h, w, _ = img.shape
    rows = img.reshape(h, -1).astype(int)
    out = bytearray()
    for y in range(h):
        kind = y % 5
        a = np.concatenate([[0, 0, 0], rows[y, :-3]])
        b = rows[y - 1] if y else np.zeros_like(rows[0])
        c = np.concatenate([[0, 0, 0], b[:-3]])
        q = a + b - c
        pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
        paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        pred = [0 * a, a, b, (a + b) // 2, paeth][kind]
        out.append(kind)
        out += ((rows[y] - pred) % 256).astype(np.uint8).tobytes()
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(bytes(out))) + chunk(b"IEND", b""))


def test_png_roundtrip_and_cli(tmp_path, capsys):
    b = positions(1)[0]
    first, rect = render(start_position(), "wood")
    shot, _ = render(b, "wood")
    write_png(tmp_path / "start.png", first)
    write_png(tmp_path / "now.png", shot)
    assert np.array_equal(read_png(tmp_path / "now.png"), shot)
    main(["see", str(tmp_path / "now.png"), "--calibrate", str(tmp_path / "start.png"),
          "--rect", *map(str, rect), "--cal", str(tmp_path / "cal.json")])
    assert to_xgid(b) in capsys.readouterr().out


def test_accuracy_and_never_silently_wrong():
    t = run(8, verbose=False)
    assert t["certain_wrong"] == 0 and t["points_ok"] / t["points"] > 0.98


def test_unreadable_input_is_refused(tmp_path):
    (tmp_path / "x.png").write_bytes(b"not an image")
    with pytest.raises(ValueError):
        read_png(tmp_path / "x.png")
    first, rect = render(start_position(), "wood")
    cal = calibrate(first, rect)
    blank = np.zeros_like(first)
    assert not read_board(blank, cal).certain
    with pytest.raises(ValueError):
        calibrate(blank, rect)
