"""
Shunt resistance by the slope-triangle method, drawn on the smooth I-V / P-V
graphs from "Smooth IV-PV Graphs".

Run in VS Code (Run Python File) or from a terminal:
    python shunt_resistance_slope_method.py

Method (as in the reference figure)
-----------------------------------
The slope triangle sits on the smooth I-V curve from "Smooth IV-PV Graphs"
(five-parameter single-diode model), near Isc:
    1. One corner is Isc on the smooth curve, (0, Isc).
    2. Go across to V1 = 40 % of Vmp; the smooth curve has the current Isc1
       there. Isc1 is marked horizontally across to the I axis.
    3. The slope is the straight line through those two points on the curve,
       (0, Isc) and (V1, Isc1); it is drawn (dashed) and is the triangle's
       hypotenuse:
           dVsc = V1 - 0      dIsc = Isc1 - Isc
           slope dIsc / dVsc (A/V)
    4. Rsh = -dVsc / dIsc

The triangle stays below 40 % of Vmp because the curve starts to bend towards
the knee beyond that: a wider triangle would reach into the bend and
understate Rsh. At this size the result is close to the slope of the curve at
Isc ("Shunt Resistance Graphs" draws that tangent).

The results table under the graph shows the fill factor with its formula,
FF = Pmp / (Voc x Isc).

Nothing is written inside the plot; the legend, the tables and notes below the
graph explain the construction.

Used, not changed:
    ../Smooth IV-PV Graphs/generate_smooth_iv_pv_graphs.py   (smooth curves and graphs)
    ../PV_18_Oct_Filtered_Separate_Sample_Tables.md
    ../PV_01_November_Filtered_Separate_Sample_Tables.md
Outputs:
    Graphs/<dataset>/<dataset>_Sample_<n>.png
    Graphs/Shunt_resistance_slope_method.csv
"""
from pathlib import Path
import csv
import importlib.util
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SMOOTH_SCRIPT = PROJECT / "Smooth IV-PV Graphs" / "generate_smooth_iv_pv_graphs.py"
OUT_DIR = HERE / "Graphs"
DPI = 300

TRI_WIDTH = 0.40         # triangle width V1 (its horizontal leg from Isc), as a fraction of Vmp

LEGEND_SHIFT = 0.025     # room for the extra legend row
TABLE_GAP = 0.075        # room for the shunt-resistance table under the results table
C_LINE = "#191919"       # slope line, triangle edge and Isc1 mark
C_TRI = "#9dc3e6"        # triangle fill
LINE_LS = (0, (5, 3))    # dashed slope line
MARK_LS = (0, (1.5, 2))  # dotted horizontal mark at Isc1
SLOPE_REACH = 0.85       # the slope line is drawn up to this fraction of Vmp
FF_HEADER = "FF = Pmp / (Voc × Isc)"


def load_module(name, path):
    """Import a sibling script without running it or writing __pycache__ into its folder."""
    if not path.exists():
        sys.exit(f"Cannot find {path}")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def triangle_near_isc(r):
    """Slope triangle on the smooth curve between (0, Isc) and (V1, Isc1)."""
    Vc, Ic, isc = r["Vc"], r["Ic"], r["isc"]
    v1 = TRI_WIDTH * r["vmp"]
    isc1 = float(np.interp(v1, Vc, Ic))
    dV, dI = v1 - 0.0, isc1 - isc
    return dict(isc=isc, v1=v1, isc1=isc1, dV=dV, dI=dI, slope=dI / dV, rsh=-dV / dI)


def rsh_cautions(sm, smp, r, t):
    out = []
    V = smp["V"]
    if V.min() > sm.ISC_EXTRAP_LIMIT * V.max():
        out.append(f"the sweep starts at {V.min():.1f} V, so the smooth curve between 0 and "
                   f"{V.min():.1f} V is carried on from the readings and the triangle "
                   + ("lies partly" if V.min() < t["v1"] else "lies wholly")
                   + " on that extended part")
    if r["rms"] > sm.SHAPE_MISFIT:
        out.append("the readings have steps/shoulders that the smooth curve cannot follow, so "
                   "its slope near Isc may differ from the measured one")
    if not r["smooth_ok"]:
        out.append("the smooth-curve check did not pass")
    return out


def _fmt_r(R):
    return f"{R:.0f}" if R >= 100 else f"{R:.1f}"


def show_ff_formula(fig):
    """Write the FF formula in the FF heading of the results table (widening that column)."""
    tbl = fig.axes[2].tables[0]
    widths = [0.14, 0.14, 0.14, 0.14, 0.14, 0.30]
    for (row, c), cell in tbl.get_celld().items():
        cell.set_width(widths[c])
    tbl.get_celld()[(0, 5)].get_text().set_text(FF_HEADER)


def add_triangle(fig, sm, r, t, cautions):
    """Draw the slope triangle on the smooth curve and the Isc1 mark;
    add legend, table and notes below the graph."""
    ax = fig.axes[0]                               # current axis
    isc, isc1, v1 = t["isc"], t["isc1"], t["v1"]
    # the slope: straight line through (0, Isc) and (V1, Isc1) on the curve, carried on
    # past Isc1 so its direction can be seen against the curve
    v_end = SLOPE_REACH * r["vmp"]
    ax.plot([0.0, v_end], [isc, isc + t["slope"] * v_end], ls=LINE_LS, lw=1.3,
            color=C_LINE, zorder=5)
    tri = Polygon([(0.0, isc), (v1, isc), (v1, isc1)], closed=True, facecolor=C_TRI,
                  edgecolor=C_LINE, lw=1.0, alpha=0.65, zorder=4)
    ax.add_patch(tri)
    # Isc1: the triangle's corner on the curve, marked horizontally across to the I axis
    ax.plot([0.0, v1], [isc1, isc1], ls=MARK_LS, lw=1.3, color=C_LINE, zorder=6)
    ax.plot(v1, isc1, ls="none", marker="o", ms=6.5, mfc="white", mec=C_LINE, mew=1.5,
            zorder=7)
    ax.plot(0.0, isc1, ls="none", marker=">", ms=7, mfc="white", mec=C_LINE, mew=1.4,
            zorder=7, clip_on=False)

    show_ff_formula(fig)

    # ---------------- below the graph ----------------
    title, note = fig.texts[0], fig.texts[1]
    table_ax = fig.axes[2]                         # results table
    for txt in (title, note):
        x0, y0 = txt.get_position()
        txt.set_position((x0, y0 - LEGEND_SHIFT))
    p = table_ax.get_position()
    table_ax.set_position([p.x0, p.y0 - LEGEND_SHIFT, p.width, p.height])

    low = min(lg.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y0
              for lg in fig.legends)
    handles = [Line2D([], [], color=C_LINE, lw=1.3, ls=LINE_LS),
               Polygon([(0, 0)], closed=True, facecolor=C_TRI, edgecolor=C_LINE, lw=1.0,
                       alpha=0.65),
               Line2D([], [], ls=MARK_LS, lw=1.3, color=C_LINE, marker=">", ms=6.5,
                      mfc="white", mec=C_LINE, mew=1.4)]
    labels = ["Slope through Isc and Isc1",
              "Slope triangle: ΔVsc across, ΔIsc down",
              "Isc1, marked across to the I axis"]
    fig.legend(handles=handles, labels=labels, loc="upper center",
               bbox_to_anchor=(0.5, low - 0.043), ncol=3, frameon=False,
               fontsize=8.5, handlelength=2.0, columnspacing=1.6)

    p = table_ax.get_position()
    sax = fig.add_axes([p.x0, p.y0 - TABLE_GAP + 0.01, p.width, 0.06])
    sax.axis("off")
    col = ["Isc1 (A)", "ΔIsc (A)\n= Isc1 − Isc", "ΔVsc (V)\n= V(Isc1) − 0",
           "Slope (A/V)\n= ΔIsc / ΔVsc", "Rsh (Ω)\n= −ΔVsc / ΔIsc"]
    vals = [f"{isc1:.3f}", f"{t['dI']:.4f}", f"{t['dV']:.2f}", f"{t['slope']:.4g}",
            _fmt_r(t["rsh"])]
    tbl = sax.table(cellText=[vals], colLabels=col, loc="center", cellLoc="center",
                    colWidths=[0.16, 0.21, 0.21, 0.21, 0.21])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    for (row, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(weight="bold", color=sm.C_INK, fontsize=9.5)
            cell.set_height(cell.get_height() * 1.8)
        elif c == 4:
            cell.set_text_props(weight="bold", color=sm.C_INK)

    x0, y0 = note.get_position()
    note.set_position((x0, y0 - TABLE_GAP))
    extra = ("Shunt resistance (slope-triangle method): the triangle sits on the smooth I–V "
             "curve near Isc. From Isc it goes across to V = "
             f"{100 * TRI_WIDTH:.0f}% of Vmp, where the curve is at Isc1; "
             "ΔVsc = V(Isc1) − 0, ΔIsc = Isc1 − Isc and "
             "Rsh = −ΔVsc / ΔIsc. The dashed slope is the straight line "
             "through Isc and Isc1, the triangle's hypotenuse. The triangle stays clear of the "
             "knee so that this slope stays close to the slope of the curve at Isc.")
    if cautions:
        extra += " Caution for Rsh: " + "; ".join(cautions) + "."
    note.set_text(textwrap.fill(extra, 115, break_long_words=False) + "\n" + note.get_text())


def main(only=None):
    """only: optional {tag: {sample numbers}} to draw a subset (for quick checks)."""
    sm = load_module("smooth_iv_pv", SMOOTH_SCRIPT)
    sm.self_check()
    rows = []
    for tag, ds_name, fname in sm.DATASETS:
        if only is not None and tag not in only:
            continue
        data = sm.load_dataset(PROJECT / fname)
        (OUT_DIR / tag).mkdir(parents=True, exist_ok=True)
        print(f"\n{ds_name}: {len(data)} samples", flush=True)
        for s, smp in data.items():
            if only is not None and s not in only[tag]:
                continue
            r = sm.analyse(smp)
            t = triangle_near_isc(r)
            cautions = rsh_cautions(sm, smp, r, t)
            fig = sm.make_figure(tag, ds_name, s, smp, r)
            add_triangle(fig, sm, r, t, cautions)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI,
                        facecolor="white", bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            rows.append([tag, s, f"{r['isc']:.4f}", f"{r['vmp']:.3f}", f"{r['ff']:.4f}",
                         f"{t['v1']:.3f}", f"{t['isc1']:.4f}", f"{t['dV']:.4f}",
                         f"{t['dI']:.6f}", f"{t['slope']:.7f}", f"{t['rsh']:.2f}", f"{1000 / t['rsh']:.4f}",
                         "; ".join(cautions), "; ".join(r["warnings"])])
            print(f"  S{s:>2}: Isc1 = {t['isc1']:6.3f} A, Rsh = {t['rsh']:9.1f} ohm"
                  + (f"  [caution: {len(cautions)}]" if cautions else ""), flush=True)

    if only is None:
        with open(OUT_DIR / "Shunt_resistance_slope_method.csv", "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["Dataset", "Sample", "Isc (A)", "Vmp (V)", "FF = Pmp / (Voc x Isc)",
                        f"V1 = {100 * TRI_WIDTH:.0f}% of Vmp (V)", "Isc1 (A)",
                        "dVsc = V1 - 0 (V)", "dIsc = Isc1 - Isc (A)",
                        "Slope dIsc / dVsc (A/V)",
                        "Rsh = -dVsc / dIsc (ohm)", "Shunt conductance (mS)",
                        "Rsh caution", "Other notes on the smooth curve"])
            w.writerows(rows)
        print(f"\nSaved {len(rows)} graphs and Shunt_resistance_slope_method.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
