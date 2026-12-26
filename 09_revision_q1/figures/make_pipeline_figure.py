"""Preprocessing pipelines of the three modalities (one figure, three panels).

Parameter values are those of 02_process_raw_data/config.py and
02_process_raw_data/preprocessing/eyetracking.py.

    python make_pipeline_figure.py [output_dir]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "pdf.use14corefonts": True, "savefig.dpi": 300})
MM = 1 / 25.4

PIPELINES = [
    ("a", "EEG", "#0072B2", [
        ("Uniform 256-Hz grid", "short gaps interpolated"),
        ("Filtering", "notch 50 Hz; band-pass 1-40 Hz"),
        ("Re-referencing", "common average"),
        ("ICA", "Picard, extended Infomax"),
        ("Ocular component removal", "ICLabel probability at least 0.80"),
    ], "Clean EEG"),
    ("b", "Eye tracking", "#009E73", [
        ("Uniform 50-Hz grid", "missing data preserved"),
        ("Blink detection", "gaps of 100-500 ms"),
        ("Pupil cleaning", "blink margins 100 ms; range 1.5-9 mm;\n"
                           "interpolation up to 500 ms; low-pass 4 Hz"),
        ("Pupil baseline", "first 0.5 s of each block; mean of both eyes"),
        ("Fixations and saccades", "I-VT 30 deg/s + I-DT 1 deg;\n"
                                   "fixation at least 100 ms"),
    ], "Pupil, gaze and events"),
    ("c", "ECG", "#D55E00", [
        ("Uniform 256-Hz grid", "short gaps interpolated"),
        ("Filtering", "band-pass 0.5-40 Hz; notch 50 Hz"),
        ("R-peak detection", "Pan-Tompkins stages, Lead II"),
        ("Beat quality", "template correlation at least 0.85"),
        ("RR intervals", "clean beats only; 300-1500 ms"),
    ], "Clean beats and RR intervals"),
]


def main(out_dir):
    fig = plt.figure(figsize=(190 * MM, 98 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 190)
    ax.set_ylim(0, 98)
    ax.axis("off")
    w, h, gap, top = 58, 12.2, 3.2, 90
    for ci, (letter, title, color, steps, output) in enumerate(PIPELINES):
        x = 3 + ci * 63
        ax.text(x, 95, letter, fontsize=10, fontweight="bold", va="center")
        ax.text(x + w / 2, 95, title, fontsize=10, fontweight="bold",
                color=color, ha="center", va="center")
        y = top
        for name, detail in steps:
            ax.add_patch(FancyBboxPatch(
                (x, y - h), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                fc=matplotlib.colors.to_rgba(color, 0.09), ec=color, lw=0.8))
            two = "\n" in detail
            ax.text(x + w / 2, y - (2.7 if two else 4.0), name, fontsize=8,
                    fontweight="bold", ha="center", va="center")
            ax.text(x + w / 2, y - (7.9 if two else 8.4), detail, fontsize=7,
                    ha="center", va="center", linespacing=1.05)
            ax.annotate("", xy=(x + w / 2, y - h - gap),
                        xytext=(x + w / 2, y - h),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555",
                                        mutation_scale=7, shrinkA=0, shrinkB=0))
            y -= h + gap
        ax.add_patch(FancyBboxPatch(
            (x, y - 8), w, 8, boxstyle="round,pad=0,rounding_size=1.2",
            fc=color, ec=color, lw=0.8))
        ax.text(x + w / 2, y - 4, output, fontsize=8, fontweight="bold",
                color="white", ha="center", va="center")
    for ext in ("pdf", "png"):
        fig.savefig(Path(out_dir) / f"fig_pipelines.{ext}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
