# -*- coding: utf-8 -*-
"""
================================================================================
FIGURE 7 - LIBS spectra of the circulating Trooz Zn-smelting scoria slurry
           (K-UTEC recirculation rig, Ibsen UV-Vis channel, 188-445 nm)
================================================================================

Baseline-corrected mean of the brightest ~15 % of spectra ("best SNR
spectra", selected on total emission above the 85th percentile), with the
retained line identifications. A short unlabeled panel directly below shows
the tap-water blank on the same wavelength axis (layout as in the mine-brine
figure).

RAW DATA
    ../raw_data/scoria_slurry/test_water_.scorie.csv
        One acquisition of 580 spectra at 1 Hz (~10 min) on the circulating
        scoria slurry. Column 0 is the wavelength axis (Ibsen UV channel,
        188-445 nm); every further column is one recorded spectrum (counts).
    ../raw_data/scoria_slurry/water_blank.csv
        Tap-water blank recorded on the same rig before the scoria was added:
        a single dark-corrected averaged spectrum, semicolon-separated
        (column 0 = wavelength, column 1 = counts). It is shown in a short
        panel under the slurry spectrum, on the same wavelength axis, after the same
        recalibration and baseline correction. In the blank only the Ca II
        doublet is clearly detected (dissolved calcium in the tap water); in
        the difference spectrum (slurry minus blank) the Mg II, Mg I, Si I,
        Fe II, Fe I and Al I lines show a >= 5 sigma excess, supporting
        their attribution to the scoria (only the weaker Al I components at
        309.3 / 394.4 nm remain marginal).

WAVELENGTH RECALIBRATION
    The factory wavelength axis of the Ibsen channel is accurate to <= 0.1 nm
    below 290 nm but drifts to about +2 nm near 395-400 nm. This is
    established from the emission lines themselves: on the recorded axis the
    Mg II / Mg I / Si I lines sit within 0.1 nm of their reference values,
    while the strong red-end group appears at 395.29 / 396.38 / 398.19 /
    398.92 nm - offset by +1.92 to +2.07 nm from Ca II 393.37, Al I 394.40,
    Al I 396.15 and Ca II 396.85 nm, with relative spacings matching that
    four-line pattern to better than 0.1 nm. A quadratic recorded->true
    mapping is therefore fitted on these anchor lines (residuals < 0.1 nm)
    and applied to the axis before plotting, so every peak appears at its
    true wavelength.

BASELINE CORRECTION
    The displayed spectrum has a rolling-minimum baseline (12 nm window)
    subtracted, which removes the broad continuum pedestal and leaves the net
    line emission. The same net signal is used for line detection.

LINE DETECTION
    The noise yardstick is a robust MAD estimate taken in line-free windows
    flanking each candidate line (a single global noise figure would not be
    valid across the band). A candidate is labelled "firm" at SNR >= 5 and
    "tentative" at SNR >= 3.

LINE LIST (see paper Section 3.1)
    Si I 251.6 nm; the Fe II multiplet at 274.6-275.6 nm (three components
    at 7-10 sigma); Mg II 279.6 / 280.3, Mg I 285.2 and Si I 288.2 in the UV;
    the Al I resonance pair 308.2 / 309.3 nm; a dense blended Fe I group near
    344 nm; and at the red end the Ca II resonance doublet (H & K, 393.4 /
    396.8 nm) with the Al I doublet (394.4 / 396.2 nm) in between. Note that
    the Ca II emission is not diagnostic of the scoria: the slurry was
    prepared with tap water, which itself carries dissolved calcium.
    Deliberately absent:
      Mn I  - the 403 nm triplet stays at 3-4 sigma and its component ratios
              are wrong;
      Pb I  - the 405.8 nm bump is no larger than the neighbouring Fe I
              features and the rest of the Pb I system stays below threshold.

OUTPUT
    ../output/fig07_scoria_slurry.pdf  (vector, for the journal)
    ../output/fig07_scoria_slurry.png  (300 dpi preview)

USAGE
    python fig07_scoria_slurry.py      (requires numpy, pandas, scipy,
                                        matplotlib)
================================================================================
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d

# ------------------------------------------------------------------ paths ----
PKG = Path(__file__).resolve().parent.parent          # package root
SRC = PKG / "raw_data" / "scoria_slurry" / "test_water_.scorie.csv"
# Tap-water blank (same rig, no scoria): single dark-corrected averaged
# spectrum, semicolon-separated with one header line.
BLANK = PKG / "raw_data" / "scoria_slurry" / "water_blank.csv"
OUT = PKG / "output"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------- publication plot style ----
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 110,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})
C_SIG = "#1f77b4"

WLO, WHI = 188.0, 445.0        # displayed wavelength band (nm)
SNR_FIRM, SNR_TENT = 5.0, 3.0  # detection thresholds (local sigma units)

# ---------------------------------------------- wavelength recalibration -----
# Anchor pairs (recorded peak position, true line wavelength) measured on the
# best-SNR mean spectrum. UV anchors confirm the axis there; the four
# red-end anchors carry the ~+2 nm correction (see module docstring).
WL_ANCHORS = [
    (279.594, 279.553),   # Mg II
    (280.301, 280.270),   # Mg II
    (285.308, 285.213),   # Mg I
    (288.257, 288.158),   # Si I
    (395.290, 393.366),   # Ca II K
    (396.379, 394.401),   # Al I
    (398.192, 396.152),   # Al I
    (398.916, 396.847),   # Ca II H
]

# Retained line identifications: (true wavelength nm, label, label x-position)
# The label x-position spreads crowded labels apart; the leader lines still
# point at the actual peaks. The Fe II entry is anchored on the strongest
# component (274.93 nm) of the 273.96/274.65/274.93/275.57 nm multiplet, and
# the Fe I entry on the strongest peak of the dense blended group near 344 nm.
LINES = [
    (251.611, "Si I\n251.6", 251.6),
    (274.932, "Fe II\n274.6\u2013275.6", 269.0),
    (279.553, "Mg II\n279.6", 276.0),
    (280.270, "Mg II\n280.3", 282.2),
    (285.213, "Mg I\n285.2", 288.0),
    (288.158, "Si I\n288.2", 294.0),
    (308.215, "Al I\n308.2", 305.0),
    (309.271, "Al I\n309.3", 314.0),
    (344.060, "Fe I\n~344\n(blend)", 344.1),
    (393.366, "Ca II\n393.4", 382.0),
    (394.401, "Al I\n394.4", 390.0),
    (396.152, "Al I\n396.2", 400.0),
    (396.847, "Ca II\n396.8", 410.0),
]

# ------------------------------------------------------------ load spectra ---
df = pd.read_csv(SRC)
wl_rec = pd.to_numeric(df.iloc[:, 0], errors="coerce").values   # recorded axis
I = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values  # (chan, frame)
tot = np.nansum(I, axis=0)                                       # counts/frame

# recalibrate the wavelength axis (quadratic recorded -> true)
rec = np.array([a[0] for a in WL_ANCHORS])
tru = np.array([a[1] for a in WL_ANCHORS])
coef = np.polyfit(rec, tru, 2)
wl = np.polyval(coef, wl_rec)
resid = np.polyval(coef, rec) - tru
print("wavelength recalibration: max |residual| = %.3f nm" % np.max(np.abs(resid)))

# best-SNR frames: total emission >= 85th percentile (brightest ~15 %)
thr = np.nanpercentile(tot, 85)
hi = tot >= thr
sig = np.nanmean(I[:, hi], axis=1)   # mean best-SNR spectrum

# ------------------- baseline correction (rolling minimum, ~12 nm window) ----
pix = max(3, int(round(12.0 / np.median(np.diff(wl)))))
sig_bc = np.clip(sig - minimum_filter1d(sig, size=pix, mode="nearest"), 0, None)


def local_noise(wc, inner=1.5, outer=6.0):
    """Robust (MAD) noise estimated in line-free windows flanking wc (nm).

    Pixels within 0.7 nm of any other identified line are excluded from the
    flanking windows: in the crowded Ca II / Al I group the neighbouring lines
    would otherwise inflate the noise estimate and bias the SNR down.
    """
    m = (np.abs(wl - wc) > inner) & (np.abs(wl - wc) < outer)
    for wother, _, _ in LINES:
        if abs(wother - wc) > 1e-6:
            m &= np.abs(wl - wother) > 0.7
    v = sig_bc[m][np.isfinite(sig_bc[m])]
    if v.size < 20:
        return np.inf
    return 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12


# ================================================================== figure ===
# Layout mirrors the mine-brine figure: the tap-water blank sits in a short
# unlabeled panel directly under the slurry spectrum, on the same wavelength
# axis, so water/rig-borne emission can be told apart from scoria emission.
fig = plt.figure(figsize=(10.5, 5.2), constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 0.55])
axA = fig.add_subplot(gs[0])
axK = fig.add_subplot(gs[1], sharex=axA)

# ---- tap-water blank (same recalibration and baseline correction) -----------
dfb = pd.read_csv(BLANK, sep=";", skiprows=1, header=None, names=["wl", "I"])
wlb = np.polyval(coef, dfb["wl"].values)     # same recalibration as the slurry
blank = dfb["I"].values.astype(float)
blank_bc = np.clip(blank - minimum_filter1d(blank, size=pix, mode="nearest"),
                   0, None)

# ---- baseline-corrected mean of the best-SNR frames -------------------------
axA.plot(wl, sig_bc, color=C_SIG, lw=0.9)
band = (wl >= WLO) & (wl <= WHI)
ypeak = np.nanpercentile(sig_bc[band], 99.9)
axA.set_ylim(0, ypeak * 2.05)

# annotate the retained lines; stagger labels over three rows so neighbours
# do not collide
ROWS = (1.88, 1.63, 1.38)
prev_w, row = -1e9, 0
for w, name, lx in LINES:
    m = np.abs(wl - w) <= 0.25
    if not m.any():
        continue
    snr = np.nanmax(sig_bc[m]) / local_noise(w)
    if snr < SNR_TENT:
        continue          # would not survive the 3-sigma test -> no label
    tentative = snr < SNR_FIRM
    idx = np.where(m)[0][np.argmax(sig_bc[m])]
    ypk = min(sig_bc[idx], ypeak)
    row = (row + 1) % len(ROWS) if (w - prev_w) < 18.0 else 0
    prev_w = w
    axA.annotate(name + ("\n(tentative)" if tentative else ""),
                 xy=(wl[idx], ypk + ypeak * 0.03), xytext=(lx, ypeak * ROWS[row]),
                 ha="center", va="top", fontsize=8,
                 color="0.45" if tentative else "0.15",
                 arrowprops=dict(arrowstyle="-", color="0.6", lw=0.7,
                                 ls=":" if tentative else "-",
                                 shrinkA=2, shrinkB=0))

axA.set(ylabel="Net intensity above local\nbaseline (counts)",
        title="Baseline-corrected LIBS spectrum of the circulating Trooz scoria slurry")
axA.set_xlim(WLO, WHI)
axA.tick_params(labelbottom=False)

# ---- blank panel (under the slurry spectrum, same wavelength axis) ----------
axK.plot(wlb, blank_bc, color="0.5", lw=0.8,
         label="tap-water blank")
mK = (wlb >= WLO) & (wlb <= WHI)
axK.set_ylim(0, np.nanmax(blank_bc[mK]) * 1.30)
axK.set(xlabel="Wavelength (nm)", ylabel="Net intensity\n(counts)")
axK.legend(loc="upper right", fontsize=8)

fig.savefig(OUT / "fig07_scoria_slurry.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig07_scoria_slurry.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print("wrote", OUT / "fig07_scoria_slurry.pdf", "and .png")

# ------------------------------------------------ console line report --------
print()
print("line report (local MAD noise, +-0.25 nm window, recalibrated axis):")
for w, name, _ in LINES:
    m = np.abs(wl - w) <= 0.25
    snr = np.nanmax(sig_bc[m]) / local_noise(w)
    tag = "firm" if snr >= SNR_FIRM else ("tentative" if snr >= SNR_TENT else "dropped")
    print("   %-9.3f %-14s SNR=%5.1f  %s" % (w, name.replace("\n", " "), snr, tag))

# --------------------------------------- blank comparison (excess) report ----
# Difference spectrum = slurry (best-SNR mean) minus the blank interpolated on
# the slurry axis; excess significance uses the same local-MAD yardstick
# evaluated on the difference. Lines with excess >= 5 sigma are attributable
# to the scoria; lines equally strong in the blank come from the tap water or
# the rig.
diff = sig_bc - np.interp(wl, wlb, blank_bc)


def diff_noise(wc, inner=1.5, outer=6.0):
    m = (np.abs(wl - wc) > inner) & (np.abs(wl - wc) < outer)
    for wother, _, _ in LINES:
        if abs(wother - wc) > 1e-6:
            m &= np.abs(wl - wother) > 0.7
    v = diff[m][np.isfinite(diff[m])]
    if v.size < 20:
        return np.inf
    return 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12


print()
print("excess above the tap-water blank (difference spectrum):")
for w, name, _ in LINES:
    m = np.abs(wl - w) <= 0.25
    snr = np.nanmax(diff[m]) / diff_noise(w)
    tag = ("scoria excess" if snr >= SNR_FIRM
           else ("marginal" if snr >= SNR_TENT else "no excess (water/rig)"))
    print("   %-9.3f %-14s excess SNR=%5.1f  %s"
          % (w, name.replace("\n", " "), snr, tag))
