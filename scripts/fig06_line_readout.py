# -*- coding: utf-8 -*-
"""
================================================================================
FIGURE 6 - NET PEAK HEIGHT AND LOCAL BASELINE (paper Section 2.7)
================================================================================
Illustrates the measurement used for every brine number in the paper, on the
final mine-brine titration point (737 ppm Li, 1400 ppm K in the loop).

The net peak height is the maximum intensity inside a narrow on-line window
minus a sloped local baseline, the straight line joining the median levels of
two background windows placed either side of the line. The sloped baseline
matters because the VIS-NIR continuum is tilted under both analyte lines.

INPUT   ../raw_data/brine/Calibration series 3/30brine_5Hz_028.h5
OUTPUT  ../output/fig06_line_readout.pdf  (+ .png preview)

USAGE   python fig06_line_readout.py       (requires numpy, matplotlib, h5py)
================================================================================
"""

import io
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass

import h5py

PKG = Path(__file__).resolve().parent.parent
BRINE_ROOT = PKG / "raw_data" / "brine"
OUT = PKG / "output"
OUT.mkdir(exist_ok=True)

SPECTRUM = BRINE_ROOT / "Calibration series 3" / "30brine_5Hz_028.h5"

# identical to fig08_09_10_brine.py / lod_table3.py
LI = {"win": (669.5, 672.0), "bgL": (668.0, 669.2), "bgR": (672.3, 673.5)}
K = {"win": (766.0, 767.0), "bgL": (764.6, 765.6), "bgR": (767.5, 768.5)}

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110,
    "savefig.dpi": 300, "legend.frameon": False,
})


def cols(wl, lo, hi):
    return (wl >= lo) & (wl <= hi)


def load_mean(path):
    with h5py.File(path, "r") as f:
        wl = np.asarray(f["wavelength"][:], float)
        I = np.asarray(f["intensity"][:], np.float64)
    return wl, np.nanmean(np.where(I == -9999, np.nan, I), axis=0)


def panel(ax, wl, spec, cfg, span, title):
    m = cols(wl, *span)
    mL = np.median(spec[cols(wl, *cfg["bgL"])])
    mR = np.median(spec[cols(wl, *cfg["bgR"])])
    cL, cR = 0.5 * sum(cfg["bgL"]), 0.5 * sum(cfg["bgR"])
    base = mL + (mR - mL) * (wl - cL) / (cR - cL)

    won = cols(wl, *cfg["win"])
    k = int(np.argmax(np.where(won, spec - base, -np.inf)))

    ax.axvspan(*cfg["win"], color="tab:green", alpha=0.12, label="on-line window")
    ax.axvspan(*cfg["bgL"], color="tab:orange", alpha=0.12)
    ax.axvspan(*cfg["bgR"], color="tab:orange", alpha=0.12,
               label="background windows")
    ax.plot(wl[m], spec[m], "-", color="k", lw=0.9, zorder=3)
    ax.plot(wl[m], base[m], "--", color="tab:orange", lw=1.4, zorder=4,
            label="local baseline (sloped)")
    ax.annotate("", xy=(wl[k], spec[k]), xytext=(wl[k], base[k]),
                arrowprops=dict(arrowstyle="<->", color="tab:blue", lw=1.8),
                zorder=5)
    ax.text(wl[k] + 0.12, 0.5 * (spec[k] + base[k]), "net peak\nheight",
            color="tab:blue", fontsize=8.5, va="center", ha="left")
    ax.set(xlim=span, xlabel="Wavelength (nm)", title=title)
    ax.set_ylim(min(spec[m].min(), base[m].min()) * 0.97, spec[k] * 1.10)


def main():
    wl, spec = load_mean(SPECTRUM)
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    panel(axs[0], wl, spec, LI, (666.5, 675.0), "(a) Li I 670.8 nm")
    panel(axs[1], wl, spec, K, (763.5, 769.5), "(b) K I 766.49 nm")
    axs[0].set_ylabel("Mean intensity (counts)")
    axs[0].legend(fontsize=8, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / ("fig06_line_readout." + ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig06_line_readout.pdf  +  fig06_line_readout.png")


if __name__ == "__main__":
    main()
