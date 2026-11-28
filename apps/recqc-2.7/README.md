# ReCQC 2.7

ReCQC 2.7 adds a downloadable COCONUT reference library to the 2.6 carbon, HSQC,
and joint matching workflows. Both database sources use the same 2.6 peak
assignment, scoring, and result plots.

## Windows

1. Download and open `ReCQC2.7.exe` from the
   [ReCQC 2.7 release](https://github.com/Qing-ui/ReCQC/releases/tag/ReCQC2.7).
2. Choose the matching mode. In the reference row, use **Select the SDF file**
   for your own library or **Use system library** for COCONUT.
3. Choose **Download and use** at the first installation. ReCQC checks the
   downloaded parts and installs the SQLite library. Select **Use system
   library** on subsequent runs, including offline.
4. For a manual installation, keep `recqc-coconut-20260704.json` and both
   `.sqlite.gz` parts in the same folder. Choose **Install from files…** and
   select the JSON file. ReCQC assembles the parts.

The download is about 1.22 GB and the installed SQLite file is about 1.58 GB.
Allow about 3 GB of local disk space for installation. By default, the library
and analysis results are under `%LOCALAPPDATA%\ReCQC`. The optional
`RECQC_DATA_DIR` environment variable can point to a different drive.

## Reference library

The July 2026 library retains all 738,823 COCONUT source records, including
stereochemical variants. It contains 738,534 usable predicted ¹³C spectra,
including 738,311 records with usable carbon–proton coordinates. The 289 records
without a usable carbon spectrum remain in the catalog. Spectral observations
are Mnova default predictions. The original atom assignments and source IDs are
retained. The data files contain structures, molecular weights and spectra
required for matching.

See [COCONUT](https://coconut.naturalproducts.net/download) for source attribution
and the CC0 terms for its structures. Cite the associated ReCQC article from the
repository README and record the release and library edition in reports.

## Run from source

Install the repository requirements in a Python 3.11+ environment that provides
Tkinter, then run from the repository root:

```powershell
python apps/recqc-2.7/recqc27.py
```

To build the Windows executable:

```powershell
python -m pip install -r apps/recqc-2.6/requirements-build.txt
python -m PyInstaller --onefile --windowed --name ReCQC2.7 --paths apps/recqc-2.6 --hidden-import matplotlib.backends.backend_tkagg --hidden-import rdkit.Chem.Draw.rdMolDraw2D apps/recqc-2.7/recqc27.py
```

The reference library is read-only during analysis. ReCQC reads it in bounded
batches and saves each run in a separate output directory.
