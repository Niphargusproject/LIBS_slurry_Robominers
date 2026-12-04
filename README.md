# LIBS_slurry_Robominers

Raw data, analysis scripts and 3D models for the paper:

> C. Burlet, B. de Waard, T. Pinkse, G. Stasi, Y. Vanbrabant, J. Aaltonen, T. Salomaa, K. Hakonen-Milosevic, K. Nikolov, C. Rossi and E. Pirard.
> **Development of a LIBS spectrometer for in-line chemical analysis of confined mining brines and slurries.**
> *Journal of Analytical Atomic Spectrometry* (under review).

The analyzer is a DN80 stainless-steel pipe section with optical viewports and a compact LIBS head (1064 nm pulsed laser, fiber-coupled spectrometers). A gas pocket keeps the slurry away from the window, so the plasma forms on the gas–liquid interface inside the closed pipe.

This repository mirrors the Zenodo archive: [doi:10.5281/zenodo.21965951](https://doi.org/10.5281/zenodo.21965951).

## Contents

```
LIBS_slurry_Robominers/
├── 3D_models/
│   ├── Slurry_tube.step                    LIBS slurry pipe section (assembly)
│   ├── PRINTED_tube_adapter.step           3D-printed adapter, 80 mm pipe to 50 mm hose
│   └── PRINTED_tube_adapter_sensor.step    same adapter with a G1/4 sensor port
├── raw_data/
│   ├── scoria_slurry/
│   │   ├── test_water_.scorie.csv          580 spectra of the circulating scoria slurry
│   │   └── water_blank.csv                 tap-water blank, same rig
│   └── brine/
│       ├── Calibration series 2/           synthetic KCl/LiCl series, 0–82 ppm Li, 0–263 ppm K
│       └── Calibration series 3/           mine-brine titration, 0–737 ppm Li, 0–1400 ppm K
├── scripts/
│   ├── fig06_line_readout.py               Figure 6
│   ├── fig07_scoria_slurry.py              Figure 7
│   ├── fig08_09_10_brine.py                Figures 8, 9 and 10
│   └── lod_table3.py                       Table 3
├── output/                                 figures and tables written by the scripts
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Data

**Scoria slurry** (K-UTEC AG, Sondershausen, Germany). Trooz Zn-smelting scoria circulated as a slurry. Ibsen UV channel, 188–445 nm.

- `test_water_.scorie.csv`: one acquisition of 580 spectra at 1 Hz (about 10 min). Column 0 is the wavelength (nm), each further column is one spectrum (counts).
- `water_blank.csv`: tap-water blank recorded on the same rig before the scoria was added. One dark-corrected averaged spectrum, semicolon-separated (column 0 = wavelength, column 1 = counts).

**Brine** (Spectral Industries, Delft, The Netherlands, 30–31 January 2025). Avantes VIS-NIR channel, 438–980 nm, 4094 channels.

- One HDF5 file per concentration step, with two datasets:
  - `wavelength`: wavelength axis (nm)
  - `intensity`: single-shot spectra, shape (n_shots, 4094), counts. The value −9999 marks a dropped frame.
- File names give the composition and settings, for example `12K_12Li_5Hz_006.h5` (12 aliquots of K and 12 of Li, 5 Hz) or `30brine_5Hz_028.h5` (30 aliquots of mine brine). `afterRinse` and `afterManualClean` are the window-state controls; `dark_*.h5` are dark spectra.
- All acquisitions used the same trigger delay of about 1 µs.
- The folder names come from the acquisition archive. An earlier low-range synthetic series (series 1, 0–10 ppm Li) was not used in the paper and is not included.

Quick look at one file in Python:

```python
import h5py
with h5py.File("raw_data/brine/Calibration series 3/30brine_5Hz_028.h5") as f:
    wl = f["wavelength"][:]
    I = f["intensity"][:]     # n_shots x 4094
```

## 3D models

STEP files (ISO 10303), readable in FreeCAD, SolidWorks, Fusion 360 and most CAD software.

- `Slurry_tube.step`: assembly of the DN80 LIBS measurement section.
- `PRINTED_tube_adapter.step`: 3D-printed adapter from the 80 mm pipe to the 50 mm flexible hoses (brine loop).
- `PRINTED_tube_adapter_sensor.step`: the same adapter with a G1/4 threaded port for a sensor.

## Running the scripts

Python 3.10 or newer.

```bash
pip install -r requirements.txt
cd scripts
python fig06_line_readout.py
python fig07_scoria_slurry.py
python fig08_09_10_brine.py
python lod_table3.py
```

Each script reads from `raw_data/` and writes to `output/`: figures as vector PDF plus a 300 dpi PNG, and Table 3 as `lod_results.txt` and `lod_results.csv`. The processing steps (line windows, local baseline, normalizations, concentration model, detection limit) are documented in the header of each script.

| Script | Output | Paper |
|---|---|---|
| `fig06_line_readout.py` | `fig06_line_readout.pdf/.png` | Fig. 6, net peak height and local baseline |
| `fig07_scoria_slurry.py` | `fig07_scoria_slurry.pdf/.png` | Fig. 7, scoria slurry spectrum and line identification |
| `fig08_09_10_brine.py` | `fig08_synthetic_calibration`, `fig09_preprocessing`, `fig10_mine_brine` | Figs. 8–10, synthetic series, preprocessing, mine brine |
| `lod_table3.py` | `lod_results.txt/.csv` | Table 3, calibrations and detection limits |

## Citation

If you use these data or scripts, please cite the paper above and the dataset:

> C. Burlet (2026). Development of a LIBS spectrometer for real-time chemical analysis of confined mining brines and slurries dataset. Zenodo. https://doi.org/10.5281/zenodo.21965951

## License

[CC BY 4.0](LICENSE), the same as the Zenodo archive.

## Funding

This work was supported by the European Union's Horizon 2020 research and innovation program through the ROBOMINERS project (grant agreement No. 820971), and continued under the Horizon Europe PERSEPHONE project (grant agreement No. 101138451).

## Contact

Christian Burlet, Geological Survey of Belgium, Royal Belgian Institute of Natural Sciences, Brussels. christian.burlet@naturalsciences.be
