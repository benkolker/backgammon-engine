"""Open the GUI, play the opening, and save a screenshot (Windows only; used for docs/QA).

    python tools/gui_screenshot.py out.png
"""
import os
import subprocess
import sys
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bgengine import gui  # noqa: E402


def main(out):
    root = tk.Tk()
    app = gui.App(root)
    root.attributes("-topmost", True)

    def shot():
        if app.busy:
            root.after(500, shot)
            return
        app.hint() if app.g.turn == gui.HUMAN and app.g.dice is not None else None
        root.update()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        w, h = root.winfo_width(), root.winfo_height()
        ps = (f"Add-Type -AssemblyName System.Drawing; $b=New-Object System.Drawing.Bitmap {w},{h}; "
              f"$g=[System.Drawing.Graphics]::FromImage($b); $g.CopyFromScreen({x},{y},0,0,$b.Size); "
              f"$b.Save('{out}')")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
        root.destroy()

    def go():
        if app.g.turn == gui.HUMAN and app.g.dice is None:
            app.human_roll()
        root.after(2500, shot)

    root.after(2500, go)
    root.mainloop()


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
