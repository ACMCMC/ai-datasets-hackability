import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from hackability.data import CFG

W, OUT = CFG["work_dir"], os.path.join(os.path.dirname(__file__), "..", "figures")
BLUE, DEEP, AQUA, PURPLE, GREY = "#007ACC", "#002D72", "#00B8CC", "#C200D6", "#8A8F98"
for f in font_manager.findSystemFonts():
    if "IBMPlex" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["IBM Plex Sans", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name, text, annotated=False, note=None):
    os.makedirs(OUT, exist_ok=True)
    stem = f"{OUT}/{name}{'.annotated' if annotated else ''}"
    fig.savefig(stem + ".pdf")
    open(stem + ".txt", "w").write(text + (f"\n\nAnnotations: {note}" if note else "") + "\n")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
