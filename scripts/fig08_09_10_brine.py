# -*- coding: utf-8 -*-
r"""
================================================================================
FIGURES 8, 9 AND 10 - brine campaign (Spectral Industries, Delft, 30-31 Jan 2025)
================================================================================

This script regenerates, directly from the raw HDF5 measurement files, the
three data-derived brine figures of the paper:

    Figure 8   Raw (un-normalized) Li and K response of the synthetic
               KCl/LiCl series, with the after-rinse and after-wipe controls:
               the window-fouling diagnostic.
    Figure 9   Effect of spectral preprocessing (raw, SNV, total-area,
               local-continuum, Halpha ratio) on the synthetic Li and K
               calibrations; the Halpha column is the calibration retained in
               the paper and carries its R2 and detection limit.
    Figure 10  Mine-brine titration against the ICP-OES characterization of
               the brine (Supplementary Data S2).

The two data sets used in the paper are the synthetic KCl/LiCl spike series
(0-82 ppm Li, raw folder "Calibration series 2") and the mine-brine titration
(0-737 ppm Li, raw folder "Calibration series 3"). An earlier low-range
synthetic series (0-10 ppm Li) was dropped as redundant: it is fully contained
in the range of the retained series and added nothing to the calibrations.

Each figure is written as a vector PDF (journal deliverable) plus a 300-dpi
PNG preview into ../output/.

--------------------------------------------------------------------------------
RAW DATA      ../raw_data/brine/<series>/*.h5
--------------------------------------------------------------------------------
One HDF5 file per concentration step, each holding the datasets
    "wavelength"  Avantes VIS-NIR channel, 438-980 nm, 4094 channels
    "intensity"   (n_shots x 4094) single-shot spectra, counts
The sentinel value -9999 marks dropped frames and is converted to NaN.
File-name tokens encode the composition and acquisition settings, e.g.
    "12K_12Li_5Hz_006.h5"  -> 12 aliquots K + 12 aliquots Li, 5 Hz
    "30brine_5Hz_*.h5"     -> 30 aliquots of the natural mine brine, 5 Hz
    "...afterRinse..." / "...afterManualClean..." -> window-state controls
Every acquisition used the same trigger delay of about 1 us (paper Sections 2.4
and 2.6.1); "dark" files are skipped.

--------------------------------------------------------------------------------
PEAK / LINE METRICS   (identical for every figure; see paper Section 2.7)
--------------------------------------------------------------------------------
A line "net peak height" is the maximum intensity inside a narrow on-line
window minus a SLOPED local baseline: the straight line joining the median
levels of two symmetric off-line background windows. This tracks the tilted
VIS-NIR continuum under the Li 670.8 nm line correctly, whereas a single flat
median would sit off the continuum on the sloped side.

    Li I 670.8   on-line 669.5-672.0, backgrounds 668.0-669.2 / 672.3-673.5 nm
    K  I 766.49  on-line 766.0-767.0, backgrounds 764.6-765.6 / 767.5-768.5 nm

K I 766.49 nm is measured on its own, against tight background windows placed
just either side of it. (A wider 764-768 nm window against a 770.5-772 nm
background sits on the red wing of K I 769.90 and on the rising blue flank of
the O I 777 nm triplet, so the baseline climbs with the signal and suppresses
the slope; measuring 766.49 alone improves both K calibrations, e.g. the mine
brine from R2 = 0.977 to 0.989.)

The detector background alternates by 50-90 counts between even and odd pixels,
so on a blank the maximum inside the window lands on the high pixels of that
pattern and the metric reads a small positive value where there is no line.
That offset shifts the intercept of a calibration but not its slope, which is
why the detection limits below are taken from the calibration line itself
rather than from the scatter of the blank.

Halpha 656.28 nm is the one deliberate exception: it is taken as the raw peak
with NO baseline subtraction, because it serves as an intensity/transmission
reference (internal standard) rather than as a concentration measurement, and
its Stark-broadened profile has no line-free continuum within +-15 nm.
Subtracting one anyway makes every calibration worse (mine-brine K
0.989 -> 0.812).

Metrics are computed per single shot and then averaged; the standard deviation
across shots is the per-shot scatter (error bars show the SEM of 1000 shots).

--------------------------------------------------------------------------------
NORMALIZATION STRATEGIES  (Figure 9)
--------------------------------------------------------------------------------
For each single-shot spectrum the Li (or K) net peak is divided by one of:
    RAW        no normalization (counts)
    SNV        standard-normal variate of the whole spectrum, then net peak
    TAN        total-area normalization (divide spectrum by its integral)
    CONTINUUM  divide by the mean intensity in a line-free 675-678 nm window
    Li/Halpha  internal standard: divide by the Halpha 656.28 nm peak that
               originates from the carrier water itself (no spiking needed)
The Halpha internal standard is the key result: it removes the multiplicative
drift caused by progressive fouling of the inner optical window.

--------------------------------------------------------------------------------
CONCENTRATION AXES  (dilution-corrected)
--------------------------------------------------------------------------------
* Synthetic spikes: 80 mL of 10 g/L LiCl (resp. KCl) stock per aliquot into a
  ~50 L recirculating reservoir -> +2.620 ppm Li and +8.391 ppm K per aliquot
  (naive increments). The actual in-loop concentration after n aliquots is
  dilution-corrected for the added volume:
      c_n = n * C * VA / (V0 + n * VA)     (see cconc() below)
* Mine brine (CTP ICP-OES report P4253/2025-R5773, sample EWD-180716:
  Li 16.09 g/L, K 30.56 g/L, Na 1.13 g/L, SO4 153.4 g/L, As 9, Ca 730,
  Mg 170, W 70 mg/L): 80 mL per aliquot into ~50 L. Thirty aliquots give
  737 ppm Li / 1400 ppm K in the loop after dilution correction.

--------------------------------------------------------------------------------
LIMIT OF DETECTION  (values annotated on Figures 9 and 10)
--------------------------------------------------------------------------------
Taken from the calibration line itself: LOD = 3.3 * s_y/x / slope, where s_y/x
is the residual standard deviation of the linear fit. The factor 3.3 is the
IUPAC detection limit for equal 5 % false-positive and false-negative rates
(Currie, IUPAC 1995), applied to the residual scatter of the calibration rather
than to a blank, as in ICH Q2(R2) 3.2.3.3. It needs no separate blank
statistics and carries the window drift and matrix scatter that limit the
method.
lod_table3.py produces the same values for Table 3 of the paper.

USAGE
    python fig08_09_10_brine.py        (requires numpy, matplotlib, h5py)
================================================================================
"""

import sys
import io
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Make console output UTF-8 safe on Windows terminals.
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass

import h5py

# ------------------------------------------------------------------ paths ----
PKG = Path(__file__).resolve().parent.parent          # package root
BRINE_ROOT = PKG / "raw_data" / "brine"
OUT = PKG / "output"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------- publication style ----
# pdf.fonttype = 42 embeds TrueType fonts so text stays editable/selectable in
# the vector PDF (required by most journals).
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 110,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

# Consistent colour palette across all figures.
C_SYN, C_BRI = "#e07b00", "#2a7e43"                    # synthetic / mine brine
C_FIT, C_RINSE, C_WIPE = "0.25", "#c23b22", "#7a1fa2"  # fit / rinse / wipe
CMAP = plt.cm.viridis


def save(fig, stem):
    """Write a figure as both a vector PDF (deliverable) and a PNG preview."""
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"   wrote {pdf.name}  +  {png.name}")


# ============================================================================
# GENERIC HELPERS
# ============================================================================
def linfit(x, y):
    """Ordinary least-squares line y = a*x + b with coefficient of determination."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    a, b = np.polyfit(x, y, 1)
    yhat = a * x + b
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    syx = np.sqrt(ss_res / (len(x) - 2))       # residual SD, used for the LOD
    return {"a": a, "b": b, "R2": r2, "n": len(x), "syx": syx}


# ============================================================================
# SPECTRAL WINDOWS AND CONCENTRATION MODEL  (see module docstring)
# ============================================================================
LI_WIN, LI_BG_L, LI_BG_R = (669.5, 672.0), (668.0, 669.2), (672.3, 673.5)
K_WIN, K_BG_L, K_BG_R = (766.0, 767.0), (764.6, 765.6), (767.5, 768.5)
CONT_W = (675.0, 678.0)   # line-free continuum window (CONTINUUM normalization)
HA_W = (655.0, 657.0)     # Halpha internal standard (raw peak, no baseline)

V0_L = 50.0               # nominal recirculating-reservoir volume (L)
VA_L = 0.080              # aliquot volume added per spike (L)
PPM_LI_SYN = 2.620        # naive ppm Li per synthetic aliquot (C*VA/V0)
PPM_K_SYN = 8.391         # naive ppm K per synthetic aliquot
F_DIL = VA_L / V0_L
# Mine-brine composition from the ICP-OES report (mg/L; Supplementary Data S2)
ICP_MGL = {"Li": 16090.0, "K": 30560.0, "Na": 1130.0, "SO4": 153400.0,
           "As": 9.0, "Ca": 730.0, "Mg": 170.0, "W": 70.0}
PPM_BRINE = {el: c * F_DIL for el, c in ICP_MGL.items()}


def cconc(n, ppm_lin):
    """Dilution-corrected in-loop concentration after n cumulative aliquots.

    ppm_lin is the naive per-aliquot increment C*VA/V0; the V0/(V0+n*VA)
    factor corrects for the added aliquot volume so that
    c_n = n*C*VA / (V0 + n*VA).
    """
    return n * ppm_lin * V0_L / (V0_L + n * VA_L)


# ============================================================================
# DATA LOADING AND PER-SHOT METRICS
# ============================================================================
def cols(wl, lo, hi):
    return (wl >= lo) & (wl <= hi)


def h5_load(path):
    """Return (wavelength, intensity[frames, channels]) with -9999 -> NaN."""
    with h5py.File(path, "r") as f:
        wl = np.asarray(f["wavelength"][:], dtype=float)
        I = np.asarray(f["intensity"][:], dtype=np.float64)
    return wl, np.where(I == -9999, np.nan, I)


def net_sloped(wl, block, win, bgL, bgR):
    """Per-frame net peak height above a SLOPED local baseline.

    The baseline is the straight line joining the median level of the left
    background window (at its center wavelength) to that of the right window,
    evaluated pixel-by-pixel across the on-line window; the net peak is the
    maximum of (signal - baseline) inside the on-line window. block is
    (frames, channels).
    """
    mL = np.nanmedian(block[:, cols(wl, *bgL)], axis=1)      # (frames,)
    mR = np.nanmedian(block[:, cols(wl, *bgR)], axis=1)
    cL, cR = 0.5 * (bgL[0] + bgL[1]), 0.5 * (bgR[0] + bgR[1])
    won = cols(wl, *win)
    frac = (wl[won] - cL) / (cR - cL)                        # (n_on,)
    base = mL[:, None] + (mR - mL)[:, None] * frac[None, :]  # (frames, n_on)
    return np.nanmax(block[:, won] - base, axis=1)


def frame_metrics(wl, I):
    """Per-frame line metrics and normalizations for a stack of single shots."""
    li = net_sloped(wl, I, LI_WIN, LI_BG_L, LI_BG_R)
    k = net_sloped(wl, I, K_WIN, K_BG_L, K_BG_R)
    ha = np.nanmax(I[:, cols(wl, *HA_W)], axis=1)   # raw peak, no baseline
    tot = np.nansum(I, axis=1)
    cont = np.nanmean(I[:, cols(wl, *CONT_W)], axis=1)
    mu = np.nanmean(I, axis=1)
    sd = np.nanstd(I, axis=1)
    snv = (I - mu[:, None]) / sd[:, None]
    li_snv = net_sloped(wl, snv, LI_WIN, LI_BG_L, LI_BG_R)
    k_snv = net_sloped(wl, snv, K_WIN, K_BG_L, K_BG_R)
    return {"Li_raw": li, "K_raw": k, "Ha": ha,
            "Li_TAN": li / tot, "Li_cont": li / cont, "Li_Ha": li / ha,
            "Li_SNV": li_snv,
            "K_TAN": k / tot, "K_cont": k / cont, "K_Ha": k / ha,
            "K_SNV": k_snv}


def aggregate(path):
    """Mean spectrum and (mean, std) of every per-frame metric for one file."""
    wl, I = h5_load(path)
    m = frame_metrics(wl, I)
    stats = {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in m.items()}
    return wl, np.nanmean(I, axis=0), stats


def lod_calib(fit):
    """Detection limit from the calibration line, 3.3 * s_y/x / slope."""
    return 3.3 * fit["syx"] / fit["a"]


# ============================================================================
# DATA-SET COLLECTION
# ============================================================================
SYN_FOLDER = "Calibration series 2"      # synthetic KCl/LiCl series, 0-82 ppm Li
BRI_FOLDER = "Calibration series 3"      # mine-brine titration, 0-737 ppm Li


def collect_synthetic(folder=SYN_FOLDER):
    """Synthetic KCl/LiCl spike points from the series folder."""
    rows = []
    for p in sorted((BRINE_ROOT / folder).glob("*.h5")):
        st = p.stem
        if st.startswith("dark"):
            continue
        m = re.match(r"^(\d+)K_(\d+)Li", st)
        if not m:
            continue
        tag = ("rinse" if "afterRinse" in st else
               "wipe" if "afterManualClean" in st else "")
        wl, spec, stats = aggregate(p)
        rows.append({"n": int(m.group(2)), "tag": tag, "wl": wl, "spec": spec, **stats})
    rows.sort(key=lambda r: (r["n"], r["tag"]))
    return rows


def collect_brine():
    """Mine-brine titration points."""
    rows = []
    for p in sorted((BRINE_ROOT / BRI_FOLDER).glob("*.h5")):
        st = p.stem
        m = re.match(r"^(\d+)brine", st)
        if not m or st.startswith("dark"):
            continue
        tag = "soap" if "withSoap" in st else ""
        wl, spec, stats = aggregate(p)
        rows.append({"n": int(m.group(1)), "tag": tag, "wl": wl, "spec": spec, **stats})
    rows.sort(key=lambda r: (r["n"], r["tag"]))
    return rows


# ============================================================================
# FIGURE 8 - raw response of the synthetic series (window-fouling drift)
# ============================================================================
def figure_08_raw_response(S2):
    """Raw Li and K peak heights against concentration, with window controls.

    Only the raw (un-normalized) response is shown: it is the fouling
    diagnostic. The normalized calibrations of the same data are Figure 9.
    """
    print("Figure 8 - raw response and window-fouling drift ...")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.7), constrained_layout=True)

    def raw_panel(ax, key, ppm_per, xl, yl, title):
        cl = [r for r in S2 if r["tag"] == ""]
        x = [cconc(r["n"], ppm_per) for r in cl]
        y = [r[key][0] for r in cl]
        e = [r[key][1] / np.sqrt(1000) for r in cl]        # SEM over 1000 shots
        ax.errorbar(x, y, yerr=e, fmt="s", color=C_SYN, ms=5, capsize=2.5,
                    lw=0, elinewidth=1, label="spike points")
        for tag, col, lab in [("rinse", C_RINSE, "after rinse"),
                              ("wipe", C_WIPE, "after wipe")]:
            rr = [r for r in S2 if r["tag"] == tag]
            if rr:
                ax.plot([cconc(r["n"], ppm_per) for r in rr], [r[key][0] for r in rr],
                        "D", color=col, ms=7, label=lab)
        ax.set(xlabel=xl, ylabel=yl, title=title)

    raw_panel(axs[0], "Li_raw", PPM_LI_SYN, "Li concentration (ppm)",
              "Li I peak, raw (counts)", "(a) Li I 670.8 nm")
    raw_panel(axs[1], "K_raw", PPM_K_SYN, "K concentration (ppm)",
              "K I peak, raw (counts)", "(b) K I 766.49 nm")
    axs[0].legend(loc="upper left")

    # window-state diagnostic quoted in the Results
    end = max((r for r in S2 if r["tag"] == ""), key=lambda r: r["n"])
    for lab, rows in (("end of run", [end]),
                      ("after rinse", [r for r in S2 if r["tag"] == "rinse"]),
                      ("after wipe", [r for r in S2 if r["tag"] == "wipe"])):
        for r in rows:
            mu, sd = r["Li_raw"]
            print("   raw Li I at %.0f ppm, %-11s %6.0f counts (RSD %3.0f %%)"
                  % (cconc(r["n"], PPM_LI_SYN), lab, mu, 100 * sd / mu))
    save(fig, "fig08_synthetic_calibration")


# ============================================================================
# FIGURE 9 - effect of spectral preprocessing on the synthetic calibrations
# ============================================================================
def figure_09_preprocessing(S2):
    """Five preprocessing strategies on the synthetic Li and K calibrations.

    This is also where the retained calibration is reported: the Halpha column
    carries the R2 and the detection limit, and the slope and intercept of that
    fit are printed to the console.
    """
    print("Figure 9 - preprocessing comparison ...")
    s2 = [r for r in S2 if r["tag"] == ""]
    METHODS = ["Raw", "SNV", "TAN", "Continuum", r"H$\alpha$ ratio"]
    ROWS = [
        ("Li", PPM_LI_SYN, "Li (ppm)",
         ["Li_raw", "Li_SNV", "Li_TAN", "Li_cont", "Li_Ha"]),
        ("K", PPM_K_SYN, "K (ppm)",
         ["K_raw", "K_SNV", "K_TAN", "K_cont", "K_Ha"]),
    ]
    fig, axs = plt.subplots(2, 5, figsize=(12.5, 5.4), constrained_layout=True)
    for i, (elem, ppm_per, xl, keys) in enumerate(ROWS):
        x2 = np.array([cconc(r["n"], ppm_per) for r in s2])
        for j, key in enumerate(keys):
            ax = axs[i, j]
            y2 = np.array([r[key][0] for r in s2])
            f = linfit(x2, y2)
            ax.plot(x2, y2, "s", color=C_SYN, ms=4)
            xx = np.linspace(0, x2.max(), 40)
            ax.plot(xx, f["a"] * xx + f["b"], "-", color=C_FIT, lw=1.0)
            note = f"$R^2$={f['R2']:.2f}"
            if key.endswith("_Ha"):        # the retained calibration
                lod = lod_calib(f)
                note += f"\nLOD {lod:.0f} ppm"
                print("   %-3s %-10s R2=%.3f slope=%.3ge-4 intercept=%.4g "
                      "LOD=%.1f ppm" %
                      (elem, key, f["R2"], f["a"] * 1e4, f["b"], lod))
            else:
                print("   %-3s %-10s R2=%.3f" % (elem, key, f["R2"]))
            ax.text(0.05, 0.95, note, transform=ax.transAxes, va="top",
                    fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.7))
            if i == 0:
                ax.set_title(METHODS[j])
            if j == 0:
                ax.set_ylabel(f"Synthetic series\n{elem} metric", fontsize=9)
            ax.set_xlabel(xl)
    save(fig, "fig09_preprocessing")


# ============================================================================
# FIGURE 10 - mine-brine titration
# ============================================================================
def figure_10_mine_brine(BRI):
    """Labelled final-point spectrum + Li/K Halpha-normalized calibrations."""
    print("Figure 10 - mine-brine titration ...")
    r0 = next(r for r in BRI if r["n"] == 0)
    r30 = next(r for r in BRI if r["n"] == 30)
    fit_li = linfit([cconc(r["n"], PPM_BRINE["Li"]) for r in BRI], [r["Li_Ha"][0] for r in BRI])
    fit_k = linfit([cconc(r["n"], PPM_BRINE["K"]) for r in BRI], [r["K_Ha"][0] for r in BRI])
    lod_li = lod_calib(fit_li)
    lod_k = lod_calib(fit_k)
    print(f"   brine Li/Ha: R2={fit_li['R2']:.3f} slope={fit_li['a']*1e4:.2f}e-4 "
          f"LOD={lod_li:.1f} ppm | K/Ha: R2={fit_k['R2']:.3f} "
          f"slope={fit_k['a']*1e4:.2f}e-4 LOD={lod_k:.1f} ppm")

    fig = plt.figure(figsize=(11.5, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 0.55, 1])
    axA = fig.add_subplot(gs[0, :])                     # brine spectrum
    axK = fig.add_subplot(gs[1, :], sharex=axA)         # tap-water blank
    axB = fig.add_subplot(gs[2, 0])
    axC = fig.add_subplot(gs[2, 1])

    nmax = r30["n"]
    axA.plot(r30["wl"], r30["spec"], color=C_BRI, lw=1.0,
             label=f"30 brine aliquots ({cconc(nmax, PPM_BRINE['Li']):.0f} ppm Li in loop)")
    # Labelled features: (name, label-x, concentration, [peak wavelengths]);
    # more than one peak wavelength draws a forked leader line.
    # Only features that survive checking are labelled. Two earlier labels
    # were misassignments and have been dropped: the feature at 517.7 nm
    # ("Mg I 517-518") is 2.0 nm wide where the instrument resolves 0.14 nm
    # and is no stronger at 737 ppm than in the blank; and the 860-872 nm
    # group ("Ca II 866.2") matches the N I multiplet across six peaks and
    # has no Ca II 849.8/854.2 partners. Both are carrier-water / purge-gas
    # features, not brine analytes.
    LINES = [
        ("Na I 589.0/589.6", 589.3, f"{cconc(nmax, PPM_BRINE['Na']):.0f} ppm", [589.0, 589.6]),
        (r"H$\alpha$ 656.28", 656.28, "(water)", [656.28]),
        ("Li I 670.8", 670.78, f"{cconc(nmax, PPM_BRINE['Li']):.0f} ppm", [670.78]),
        ("K I 766.5/769.9", 767.0, f"{cconc(nmax, PPM_BRINE['K']):.0f} ppm", [766.49, 769.90]),
        ("O I 777.4", 779.0, "(water)", [777.4]),
        ("N I 863–872", 868.0, "(purge gas)", [862.9, 868.0, 871.2]),
    ]
    ymax = np.nanmax(r30["spec"])
    axA.set_ylim(bottom=0, top=ymax * 1.6)
    for i, (name, lx, conc, peaks) in enumerate(LINES):
        ytxt = ymax * (1.40 if i % 2 == 0 else 1.18)
        lab = f"{name}\n{conc}" if conc else name
        axA.annotate(lab, xy=(lx, ytxt), ha="center", va="bottom",
                     fontsize=8, color="0.15")
        for w in peaks:                                # fork: one leader per peak
            m = cols(r30["wl"], w - 1.2, w + 1.2)
            ypk = np.nanmax(r30["spec"][m])
            axA.plot([w, lx], [ypk + ymax * 0.03, ytxt * 0.99],
                     color="0.55", lw=0.7, zorder=1)
    axA.set(ylabel="Mean intensity (counts)",
            title=f"(a) Final titration point ({cconc(nmax, PPM_BRINE['Li']):.0f} ppm Li in loop) — mine brine")
    axA.tick_params(labelbottom=False)
    axA.legend(loc="upper right")

    axK.plot(r0["wl"], r0["spec"], color="0.5", lw=0.8,
             label="tap-water blank (0 aliquots)")
    axK.set_ylim(bottom=0, top=np.nanmax(r0["spec"]) * 1.3)
    axK.set(xlabel="Wavelength (nm)", ylabel="Intensity\n(counts)")
    axK.legend(loc="upper right", fontsize=8)

    # (b) Li titration
    x3 = np.array([cconc(r["n"], PPM_BRINE["Li"]) for r in BRI])
    y3 = np.array([r["Li_Ha"][0] for r in BRI])
    e3 = np.array([r["Li_Ha"][1] / np.sqrt(1000) for r in BRI])
    axB.errorbar(x3, y3, yerr=e3, fmt="o", color=C_BRI, ms=5, capsize=2.5, elinewidth=1)
    xx = np.linspace(0, x3.max(), 40)
    axB.plot(xx, fit_li["a"] * xx + fit_li["b"], "-", color=C_FIT, lw=1.2)
    axB.set(xlabel="Li concentration (ppm)", ylabel=r"Li I / H$\alpha$",
            title=f"(b) Li titration, 0–{x3.max():.0f} ppm")
    axB.text(0.04, 0.96, f"$R^2$ = {fit_li['R2']:.3f}\nLOD ≈ {lod_li:.0f} ppm Li",
             transform=axB.transAxes, va="top", fontsize=8.5,
             bbox=dict(fc="white", ec="0.8", alpha=0.85))

    # (c) K titration
    xk = np.array([cconc(r["n"], PPM_BRINE["K"]) for r in BRI])
    yk = np.array([r["K_Ha"][0] for r in BRI])
    ek = np.array([r["K_Ha"][1] / np.sqrt(1000) for r in BRI])
    axC.errorbar(xk, yk, yerr=ek, fmt="s", color=C_BRI, ms=5, capsize=2.5, elinewidth=1)
    xx = np.linspace(0, xk.max(), 40)
    axC.plot(xx, fit_k["a"] * xx + fit_k["b"], "-", color=C_FIT, lw=1.2)
    axC.set(xlabel="K concentration (ppm)", ylabel=r"K I / H$\alpha$",
            title=f"(c) K titration, 0–{xk.max():.0f} ppm")
    axC.text(0.04, 0.96, f"$R^2$ = {fit_k['R2']:.3f}\nLOD ≈ {lod_k:.0f} ppm K",
             transform=axC.transAxes, va="top", fontsize=8.5,
             bbox=dict(fc="white", ec="0.8", alpha=0.85))
    save(fig, "fig10_mine_brine")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 70)
    print("Regenerating paper Figures 8, 9 and 10 ->", OUT)
    print("=" * 70)
    print("Loading brine-campaign HDF5 files ...")
    S2 = collect_synthetic()
    S3 = collect_brine()
    SYN = [r for r in S2 if r["tag"] == ""]        # synthetic spike points
    BRI = [r for r in S3 if r["tag"] == ""]        # mine-brine clean points
    print(f"   synthetic series: {len(S2)} files ({len(SYN)} calibration points) | "
          f"mine brine: {len(S3)} files ({len(BRI)} calibration points)")
    figure_08_raw_response(S2)
    figure_09_preprocessing(S2)
    figure_10_mine_brine(BRI)
    print("=" * 70)
    print("Done. PDF figures (and PNG previews) are in:", OUT)
    print("=" * 70)


if __name__ == "__main__":
    main()
