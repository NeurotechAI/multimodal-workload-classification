"""paper_style.py -- shared figure style for the Q1-paper figures (06_paper_analyses).

Same conventions as methods_figures.py: Palatino serif, Okabe-Ito palette,
90/190 mm widths, spines off top/right, 300 dpi, PNG + PDF.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
OKABE = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
         "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00",
         "purple": "#CC79A7", "grey": "#7F7F7F", "black": "#000000"}
MODALITY_COLOR = {"eeg": OKABE["blue"], "et": OKABE["green"], "ecg": OKABE["verm"]}
MODALITY_LABEL = {"eeg": "EEG", "et": "Eye tracking", "ecg": "ECG"}

# Same rule as 05_models/data_loader.classify_modality (copied, not imported,
# so this module does not pull in the Step 05 config).
_ET_PREFIXES = ("pupil_", "blink_", "fix_", "sacc_", "gaze_")
_EEG_PREFIXES = ("EEG_", "EEGREG_", "EEGASYM_")


def classify_modality(name):
    if name.startswith(_EEG_PREFIXES):
        return "eeg"
    if name.startswith(_ET_PREFIXES):
        return "et"
    return "ecg"


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino Linotype", "Palatino", "TeX Gyre Pagella",
                       "URW Palladio L", "P052", "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  -> {out_dir / name}.png|pdf")


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")
