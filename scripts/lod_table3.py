# -*- coding: utf-8 -*-
"""
================================================================================
TABLE 3 - calibration performance and limits of detection for Li and K
================================================================================

Computes the values reported in Table 3 of the paper from the raw brine-campaign
HDF5 files (../raw_data/brine/, same data as Figures 8-10): the synthetic
KCl/LiCl spike series (0-82 ppm Li, folder "Calibration series 2") and the
mine-brine titration (0-737 ppm Li, folder "Calibration series 3").

LIMIT OF DETECTION
    LOD = 3.3 * s_y/x / slope
where s_y/x is the residual standard deviation of the linear calibration fit.
The factor 3.3 is the IUPAC detection limit for equal 5 % false-positive and
false-negative rates (Currie, IUPAC Recommendations 1995, k = 3.29); it is used
here with the residual scatter of the calibration in place of the standard
deviation of a blank, which is the calibration-curve estimate of ICH Q2(R2)
section 3.2.3.3 ("the residual standard deviation of a regression line, i.e.
root mean square error"). Everything comes from the calibration line itself, so
no separate blank statistics are needed, and the value carries the window drift
and matrix scatter that actually limit the method. The same figure is annotated
on Figures 9 and 10.

The line metric, normalizations and dilution-corrected concentration model are
identical to fig08_09_10_brine.py (see the comments there); they are repeated
compactly below so this script runs on its own.

OUTPUT
    ../output/lod_results.txt   formatted table (Table 3 values, all metrics)
    ../output/lod_results.csv   the same numbers, machine-readable

USAGE
    python lod_table3.py               (requires numpy, h5py)
================================================================================
"""
from pathlib import Path
import csv
import re

import numpy as np
import h5py

# ------------------------------------------------------------------ paths ----
PKG = Path(__file__).resolve().parent.parent
BRINE = PKG / "raw_data" / "brine"
OUT = PKG / "output"
OUT.mkdir(exist_ok=True)

# ---- spectral windows (identical to fig08_09_10_brine.py) -------------------
# K I 766.49 alone against close symmetric backgrounds; Halpha intentionally a
# raw peak (internal standard, no line-free continuum nearby).
LI_WIN, LI_BG_L, LI_BG_R = (669.5, 672.0), (668.0, 669.2), (672.3, 673.5)
K_WIN, K_BG_L, K_BG_R = (766.0, 767.0), (764.6, 765.6), (767.5, 768.5)
CONT_W = (675.0, 678.0)
HA_W = (655.0, 657.0)

# ---- concentration model (dilution-corrected, see fig08_09_10_brine.py) -----
V0_L, VA_L = 50.0, 0.080          # reservoir volume (L), aliquot volume (L)
PPM_LI_SYN, PPM_K_SYN = 2.620, 8.391   # naive ppm per synthetic aliquot
ICP_MGL = {"Li": 16090.0, "K": 30560.0}   # mine brine, ICP-OES (mg/L)
PPM_BRINE = {e: c * VA_L / V0_L for e, c in ICP_MGL.items()}


def cconc(n, ppm_lin):
    """Dilution-corrected in-loop concentration after n cumulative aliquots."""
    return n * ppm_lin * V0_L / (V0_L + n * VA_L)


def cols(wl, lo, hi):
    return (wl >= lo) & (wl <= hi)


def net_sloped(wl, block, win, bgL, bgR):
    """Per-frame net peak above a sloped local baseline (see Methods 2.7)."""
    mL = np.nanmedian(block[:, cols(wl, *bgL)], axis=1)
    mR = np.nanmedian(block[:, cols(wl, *bgR)], axis=1)
    cL, cR = 0.5 * sum(bgL), 0.5 * sum(bgR)
    won = cols(wl, *win)
    frac = (wl[won] - cL) / (cR - cL)
    base = mL[:, None] + (mR - mL)[:, None] * frac[None, :]
    return np.nanmax(block[:, won] - base, axis=1)


def metrics(path):
    """Per-shot Li/K metrics (all normalizations) for one HDF5 file."""
    with h5py.File(path, "r") as f:
        wl = np.asarray(f["wavelength"][:], float)
        I = np.asarray(f["intensity"][:], np.float64)
    I = np.where(I == -9999, np.nan, I)
    li = net_sloped(wl, I, LI_WIN, LI_BG_L, LI_BG_R)
    k = net_sloped(wl, I, K_WIN, K_BG_L, K_BG_R)
    ha = np.nanmax(I[:, cols(wl, *HA_W)], axis=1)
    tot = np.nansum(I, axis=1)
    cont = np.nanmean(I[:, cols(wl, *CONT_W)], axis=1)
    mu, sd = np.nanmean(I, axis=1), np.nanstd(I, axis=1)
    snv = (I - mu[:, None]) / sd[:, None]
    return {
        "Li_raw": li, "K_raw": k,
        "Li_Ha": li / ha, "K_Ha": k / ha,
        "Li_TAN": li / tot, "K_TAN": k / tot,
        "Li_cont": li / cont, "K_cont": k / cont,
        "Li_SNV": net_sloped(wl, snv, LI_WIN, LI_BG_L, LI_BG_R),
        "K_SNV": net_sloped(wl, snv, K_WIN, K_BG_L, K_BG_R),
    }


SYN_FOLDER = "Calibration series 2"      # synthetic KCl/LiCl series, 0-82 ppm Li
BRI_FOLDER = "Calibration series 3"      # mine-brine titration, 0-737 ppm Li


def load_series(folder, pattern, group):
    """Calibration points of one data set (no window-state controls, no darks)."""
    pts = []
    for p in sorted((BRINE / folder).glob("*.h5")):
        st = p.stem
        if st.startswith("dark"):
            continue
        if "afterRinse" in st or "afterManualClean" in st or "withSoap" in st:
            continue
        m = re.match(pattern, st)
        if not m:
            continue
        pts.append({"n": int(m.group(group)), "m": metrics(p), "file": st})
    pts.sort(key=lambda r: r["n"])
    return pts


def analyse(name, pts, elem, ppm_per, key):
    """Calibration and detection limit for one data set / element / metric."""
    x = np.array([cconc(p["n"], ppm_per) for p in pts])
    y = np.array([np.nanmean(p["m"][key]) for p in pts])
    a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    syx = np.sqrt(np.sum(resid ** 2) / (len(x) - 2))
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
    return {"series": name, "elem": elem, "metric": key, "npts": len(x),
            "range": x.max(), "slope": a, "intercept": b, "R2": r2, "syx": syx,
            "LOD": 3.3 * syx / a}


# ================================================================== run ======
print("loading data sets ...")
SYN = load_series(SYN_FOLDER, r"^(\d+)K_(\d+)Li", 2)
S3 = load_series(BRI_FOLDER, r"^(\d+)brine", 1)
print("   synthetic %d pts, mine brine %d pts" % (len(SYN), len(S3)))

rows = []
for nm, pts, li_ppm, k_ppm in [
    ("Synthetic KCl/LiCl (0-82 ppm Li)", SYN, PPM_LI_SYN, PPM_K_SYN),
    ("Mine brine (0-737 ppm Li)", S3, PPM_BRINE["Li"], PPM_BRINE["K"]),
]:
    for metric in ["Li_raw", "Li_Ha", "Li_TAN", "Li_cont", "Li_SNV"]:
        rows.append(analyse(nm, pts, "Li", li_ppm, metric))
    for metric in ["K_raw", "K_Ha", "K_TAN", "K_cont", "K_SNV"]:
        rows.append(analyse(nm, pts, "K", k_ppm, metric))

# --------------------------------------------------------- text report ------
L = []
L.append("=" * 96)
L.append("CALIBRATIONS AND LIMITS OF DETECTION      LOD = 3.3 * s_y/x / slope")
L.append("=" * 96)
L.append("%-32s %-8s %5s %8s %12s %7s %10s" %
         ("data set", "metric", "npts", "range", "slope /ppm", "R2", "LOD (ppm)"))
L.append("-" * 96)
for r in rows:
    L.append("%-32s %-8s %5d %8.0f %12.4g %7.3f %10.1f" %
             (r["series"], r["metric"], r["npts"], r["range"], r["slope"],
              r["R2"], r["LOD"]))
L.append("")
L.append("Table 3 of the paper reports the Halpha rows (Li_Ha, K_Ha); the others")
L.append("support the preprocessing comparison of Figure 9.")
L.append("range   = highest calibrated concentration (ppm of the analyte).")
L.append("s_y/x   = residual standard deviation of the fit, so the LOD carries the")
L.append("          window drift and matrix scatter seen across the calibration.")
L.append("")

L.append("=" * 96)
L.append("FULL CALIBRATION PARAMETERS (Halpha internal standard)")
L.append("=" * 96)
for r in rows:
    if r["metric"] in ("Li_Ha", "K_Ha"):
        L.append("%-32s %-6s  slope=%.4g /ppm  intercept=%.4g  R2=%.4f  "
                 "s_y/x=%.4g  LOD=%.1f ppm"
                 % (r["series"], r["metric"], r["slope"], r["intercept"],
                    r["R2"], r["syx"], r["LOD"]))

txt = "\n".join(L)
(OUT / "lod_results.txt").write_text(txt, encoding="utf-8")

with open(OUT / "lod_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT / "lod_results.txt", "and lod_results.csv")
