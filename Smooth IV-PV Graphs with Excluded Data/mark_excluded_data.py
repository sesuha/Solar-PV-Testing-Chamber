"""
Smooth I-V / P-V graphs with the excluded readings marked.

Run in VS Code (Run Python File) or from a terminal:
    python mark_excluded_data.py

What it does
------------
The smooth curves are produced by the script in the sibling folder
"Smooth IV-PV Graphs" (five-parameter single-diode model). That script is only
read and used here, never changed: the fitting, the smooth curves, the marked
points (Isc, Voc, Imp, Vmp, Pmp) and the table/notes below each graph are
exactly the same.

On top of each smooth graph this script marks two kinds of excluded readings
from the 1 Nov / 18 Oct .md data files:
    1. readings left out (as off-sequence points) to make the curve smooth
       -> hollow circle on the I-V curve, hollow square on the P-V curve
    2. readings removed earlier by the voltage filter, listed in the
       '## Removed points' table of the .md files
       -> small "x" on the I-V curve (blue) and on the P-V curve (orange)
Each reading is drawn at its measured (V, I) on the I-V curve and at
(V, V x I) on the P-V curve. Nothing is written inside the plot; the legend
below the graph explains the markers.

Inputs : ../PV_18_Oct_Filtered_Separate_Sample_Tables.md
         ../PV_01_November_Filtered_Separate_Sample_Tables.md
         ../Smooth IV-PV Graphs/generate_smooth_iv_pv_graphs.py  (used, not changed)
Outputs: Graphs/<dataset>/<dataset>_Sample_<n>.png
         Graphs/Excluded_readings.csv   (every marked reading, both kinds, traceable
                                         to the original point number and CSV row)
"""
from pathlib import Path
import csv
import importlib.util
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SMOOTH_SCRIPT = PROJECT / "Smooth IV-PV Graphs" / "generate_smooth_iv_pv_graphs.py"
OUT_DIR = HERE / "Graphs"
DPI = 300
BELOW_SHIFT = 0.07       # how far the title/table/notes move down for the larger legend

C_EXCL_EDGE = "#191919"  # excluded readings: hollow markers with a dark outline


def load_smooth_module():
    """Import the smooth-graph script without running it or writing any files
    (no __pycache__) into its folder."""
    if not SMOOTH_SCRIPT.exists():
        sys.exit(f"Cannot find {SMOOTH_SCRIPT}")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("smooth_iv_pv", SMOOTH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def filtered_rows(sm, md_path):
    """Original point number and CSV row of every filtered reading, per sample,
    in the same order as the data used for fitting."""
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    hdr, rows = sm._md_table(lines, "Filtered data")
    cs = sm._col(hdr, "Sample No.", "Sample")
    cp, cr = sm._col(hdr, "Original point"), sm._col(hdr, "CSV row")
    out = {}
    for r in rows:
        out.setdefault(int(r[cs]), []).append((int(r[cp]), int(r[cr])))
    return out


def removed_points(sm, md_path):
    """Readings removed by the voltage filter ('## Removed points' table), per sample:
    list of (original point, CSV row, V, I, reason)."""
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    hdr, rows = sm._md_table(lines, "Removed points")
    cs = sm._col(hdr, "Sample No.", "Sample")
    cp, cr = sm._col(hdr, "Original point"), sm._col(hdr, "CSV row")
    cV, cI = sm._col(hdr, "V (V)"), sm._col(hdr, "I (A)")
    cw = sm._col(hdr, "Reason", "Removal reason")
    out = {}
    for r in rows:
        out.setdefault(int(r[cs]), []).append(
            (int(r[cp]), int(r[cr]), float(r[cV]), float(r[cI]), r[cw]))
    return out


def add_excluded(fig, sm, smp, r, removed):
    """Mark both kinds of excluded readings on the smooth graph made by the smooth script."""
    ax, axp = fig.axes[0], fig.axes[1]          # current axis, power axis
    excl = ~r["keep"]
    Vx, Ix = smp["V"][excl], smp["I"][excl]
    Px = Vx * Ix
    Vr = np.array([p[2] for p in removed])
    Ir = np.array([p[3] for p in removed])
    Pr = Vr * Ir

    # removed by the voltage filter: small crosses, drawn underneath
    cross = dict(ls="none", marker="x", ms=4.5, mew=1.1, alpha=0.75, zorder=4, clip_on=False)
    ax.plot(Vr, Ir, color=sm.C_I, **cross)
    axp.plot(Vr, Pr, color=sm.C_P, **cross)
    # left out to make the curve smooth: hollow markers, drawn on top
    hollow = dict(ls="none", ms=7, mew=1.4, zorder=6, clip_on=False)
    ax.plot(Vx, Ix, marker="o", mfc="white", mec=sm.C_I, **hollow)
    axp.plot(Vx, Px, marker="s", mfc="white", mec=sm.C_P, **hollow)

    # make sure every marked reading is inside the plotted area
    allV, allI, allP = np.r_[Vx, Vr], np.r_[Ix, Ir], np.r_[Px, Pr]
    if len(allV):
        ax.set_ylim(0, max(ax.get_ylim()[1], 1.05 * allI.max()))
        axp.set_ylim(0, max(axp.get_ylim()[1], 1.05 * allP.max()))
        ax.set_xlim(0, max(ax.get_xlim()[1], 1.02 * allV.max()))

    # make room under the graph for the extra legend rows: move the sample
    # title, results table and notes (everything below the legend) down
    for t in fig.texts:
        x, y = t.get_position()
        t.set_position((x, y - BELOW_SHIFT))
    for extra_ax in fig.axes[2:]:
        p = extra_ax.get_position()
        extra_ax.set_position([p.x0, p.y0 - BELOW_SHIFT, p.width, p.height])

    # rebuild the legend below the graph with the extra entries
    old = fig.legends[0]
    handles = list(old.legend_handles)
    labels = [t.get_text() for t in old.get_texts()]
    old.remove()
    handles += [Line2D([], [], marker="o", mfc="white", mec=sm.C_I, mew=1.4, ls="none", ms=7),
                Line2D([], [], marker="s", mfc="white", mec=sm.C_P, mew=1.4, ls="none", ms=7),
                Line2D([], [], marker="x", color=sm.C_I, mew=1.1, ls="none", ms=5),
                Line2D([], [], marker="x", color=sm.C_P, mew=1.1, ls="none", ms=5)]
    labels += [f"Left out for smoothing, on I–V ({int(excl.sum())})",
               f"Left out for smoothing, on P–V ({int(excl.sum())})",
               f"Removed by voltage filter (.md), on I–V ({len(removed)})",
               f"Removed by voltage filter (.md), on P–V ({len(removed)})"]
    # original 8 entries in 4 columns x 2 rows, then the 4 new ones as 2 columns
    fig.legend(handles=handles[:8], labels=labels[:8], loc="upper center",
               bbox_to_anchor=(0.5, 0.345), ncol=4, frameon=False, fontsize=8.5,
               handlelength=1.8, columnspacing=1.2)
    fig.legend(handles=handles[8:], labels=labels[8:], loc="upper center",
               bbox_to_anchor=(0.5, 0.300), ncol=2, frameon=False, fontsize=8.5,
               handlelength=1.8, columnspacing=1.6)


def main():
    sm = load_smooth_module()
    sm.self_check()
    rows = []
    for tag, ds_name, fname in sm.DATASETS:
        data = sm.load_dataset(PROJECT / fname)
        trace = filtered_rows(sm, PROJECT / fname)
        filt = removed_points(sm, PROJECT / fname)
        (OUT_DIR / tag).mkdir(parents=True, exist_ok=True)
        print(f"\n{ds_name}: {len(data)} samples", flush=True)
        for s, smp in data.items():
            r = sm.analyse(smp)
            fig = sm.make_figure(tag, ds_name, s, smp, r)
            removed = filt.get(s, [])
            add_excluded(fig, sm, smp, r, removed)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI,
                        facecolor="white", bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)

            n_ex = 0
            for k, kept in enumerate(r["keep"]):
                if kept:
                    continue
                n_ex += 1
                orig, csv_row = trace[s][k]
                V, I = smp["V"][k], smp["I"][k]
                rows.append([tag, s, "Left out for smoothing (off-sequence)", orig, csv_row,
                             f"{V:.3f}", f"{I:.4f}", f"{V * I:.4f}"])
            for orig, csv_row, V, I, why in removed:
                rows.append([tag, s, f"Removed by voltage filter (.md: {why})", orig, csv_row,
                             f"{V:.3f}", f"{I:.4f}", f"{V * I:.4f}"])
            print(f"  S{s:>2}: {n_ex:2d} left out for smoothing, "
                  f"{len(removed):3d} removed by voltage filter", flush=True)

    with open(OUT_DIR / "Excluded_readings.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Sample", "Excluded by", "Original point", "CSV row",
                    "V (V)", "I (A)", "P (W)"])
        w.writerows(sorted(rows, key=lambda x: (x[0], x[1], x[3])))
    print(f"\nSaved graphs and Excluded_readings.csv ({len(rows)} marked readings) to {OUT_DIR}")


if __name__ == "__main__":
    main()
