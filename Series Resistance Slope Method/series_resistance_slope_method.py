"""
Series resistance by the slope-triangle method, drawn on the smooth I-V / P-V
graphs from "Smooth IV-PV Graphs".

Run in VS Code (Run Python File) or from a terminal:
    python series_resistance_slope_method.py

Method (as in the reference figure)
-----------------------------------
The slope triangle sits on the smooth I-V curve from "Smooth IV-PV Graphs"
(five-parameter single-diode model), near Voc:
    1. One corner is Voc on the smooth curve, (Voc, 0).
    2. Go up to I1 = 10 % of Isc; the smooth curve has that current at Voc1.
       Voc1 is marked vertically down to the V axis.
    3. The slope is the straight line through those two points on the curve,
       (Voc, 0) and (Voc1, I1); it is drawn (dashed) and is the triangle's
       hypotenuse:
           dVoc = Voc - Voc1      dIoc = 0 - I1
           slope dIoc / dVoc (A/V)
    4. Rs = -dVoc / dIoc

The triangle is kept small (10 % of Isc) because the curve bends near Voc: a
larger triangle would cut inside the bend and overstate Rs. At this size the
result is close to the slope of the curve at Voc ("Series Resistance Slope
Graphs" draws that tangent).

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
    Graphs/Series_resistance_slope_method.csv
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

TRI_HEIGHT = 0.10        # triangle height I1 (its vertical leg at Voc), as a fraction of Isc
FF_STRAIGHT = 0.43       # below this the I-V curve is far from a normal diode shape
LOW_CURRENT = 0.10       # A; below this the diode's own resistance dominates near Voc
SHAPE_MISFIT = 0.01      # average misfit of the readings to the smooth curve that marks steps

LEGEND_SHIFT = 0.025     # room for the extra legend row
TABLE_GAP = 0.075        # room for the series-resistance table under the results table
C_LINE = "#191919"       # slope line, triangle edge and Voc1 mark
C_TRI = "#9dc3e6"        # triangle fill
LINE_LS = (0, (5, 3))    # dashed slope line
MARK_LS = (0, (1.5, 2))  # dotted vertical mark at Voc1
SLOPE_REACH = 3.5        # the slope line is drawn up to this many times I1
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


def triangle_near_voc(r):
    """Slope triangle on the smooth curve between (Voc, 0) and (Voc1, I1)."""
    Vc, Ic, voc, isc = r["Vc"], r["Ic"], r["voc"], r["isc"]
    i1 = TRI_HEIGHT * isc
    voc1 = float(np.interp(i1, Ic[::-1], Vc[::-1]))   # Ic falls from Isc to 0 along Vc
    dV, dI = voc - voc1, 0.0 - i1
    return dict(voc=voc, voc1=voc1, i1=i1, dV=dV, dI=dI, slope=dI / dV, rs=-dV / dI)


def rs_cautions(r):
    out = []
    if r["isc"] < LOW_CURRENT:
        out.append(f"very low current (Isc {r['isc']:.3f} A): near Voc the slope is set mostly "
                   "by the diode itself, so −ΔVoc/ΔIoc greatly overstates Rs")
    if r["ff"] < FF_STRAIGHT:
        out.append(f"low fill factor (FF {r['ff']:.2f}): the curve is far from a normal diode "
                   "shape, so the slope near Voc includes more than the series resistance")
    if r["rms"] > SHAPE_MISFIT:
        out.append("the readings have steps/shoulders that the smooth curve cannot follow, so "
                   "its slope near Voc may differ from the measured one")
    if not r["smooth_ok"]:
        out.append("the smooth-curve check did not pass")
    return out


def show_ff_formula(fig):
    """Write the FF formula in the FF heading of the results table (widening that column)."""
    tbl = fig.axes[2].tables[0]
    widths = [0.14, 0.14, 0.14, 0.14, 0.14, 0.30]
    for (row, c), cell in tbl.get_celld().items():
        cell.set_width(widths[c])
    tbl.get_celld()[(0, 5)].get_text().set_text(FF_HEADER)


def add_triangle(fig, sm, r, t, cautions):
    """Draw the slope triangle on the smooth curve and the Voc1 mark;
    add legend, table and notes below the graph."""
    ax = fig.axes[0]                               # current axis
    voc, voc1, i1 = t["voc"], t["voc1"], t["i1"]
    # the slope: straight line through (Voc, 0) and (Voc1, I1) on the curve, carried on
    # past Voc1 so its direction can be seen against the curve
    i_end = min(SLOPE_REACH * i1, 0.97 * ax.get_ylim()[1])
    v_end = voc + (i_end - 0.0) / t["slope"]
    if v_end < 0:
        v_end, i_end = 0.0, -voc * t["slope"]
    ax.plot([voc, v_end], [0.0, i_end], ls=LINE_LS, lw=1.3, color=C_LINE, zorder=5)
    tri = Polygon([(voc, 0.0), (voc, i1), (voc1, i1)], closed=True, facecolor=C_TRI,
                  edgecolor=C_LINE, lw=1.0, alpha=0.65, zorder=4)
    ax.add_patch(tri)
    # Voc1: the triangle's corner on the curve, marked vertically down to the V axis
    ax.plot([voc1, voc1], [0.0, i1], ls=MARK_LS, lw=1.3, color=C_LINE, zorder=6)
    ax.plot(voc1, i1, ls="none", marker="o", ms=6.5, mfc="white", mec=C_LINE, mew=1.5,
            zorder=7)
    ax.plot(voc1, 0.0, ls="none", marker="^", ms=7, mfc="white", mec=C_LINE, mew=1.4,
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
               Line2D([], [], ls=MARK_LS, lw=1.3, color=C_LINE, marker="^", ms=6.5,
                      mfc="white", mec=C_LINE, mew=1.4)]
    labels = ["Slope through Voc and Voc1",
              "Slope triangle: ΔVoc across, ΔIoc down",
              "Voc1, marked down to the V axis"]
    fig.legend(handles=handles, labels=labels, loc="upper center",
               bbox_to_anchor=(0.5, low - 0.043), ncol=3, frameon=False,
               fontsize=8.5, handlelength=2.0, columnspacing=1.6)

    p = table_ax.get_position()
    sax = fig.add_axes([p.x0, p.y0 - TABLE_GAP + 0.01, p.width, 0.06])
    sax.axis("off")
    col = ["Voc1 (V)", "ΔVoc (V)\n= Voc − Voc1", "ΔIoc (A)\n= 0 − I(Voc1)",
           "Slope (A/V)\n= ΔIoc / ΔVoc", "Rs (Ω)\n= −ΔVoc / ΔIoc"]
    vals = [f"{voc1:.2f}", f"{t['dV']:.3f}", f"{t['dI']:.4f}", f"{t['slope']:.4g}",
            f"{t['rs']:.3f}"]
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
    extra = ("Series resistance (slope-triangle method): the triangle sits on the smooth I–V "
             "curve near Voc. From Voc it goes up to I1 = "
             f"{100 * TRI_HEIGHT:.0f}% of Isc, where the curve is at Voc1; "
             "ΔVoc = Voc − Voc1, ΔIoc = 0 − I1 and "
             "Rs = −ΔVoc / ΔIoc. The dashed slope is the straight line "
             "through Voc and Voc1, the triangle's hypotenuse. The triangle is kept small so "
             "that this slope stays close to the slope of the curve at Voc.")
    if cautions:
        extra += " Caution for Rs: " + "; ".join(cautions) + "."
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
            t = triangle_near_voc(r)
            cautions = rs_cautions(r)
            fig = sm.make_figure(tag, ds_name, s, smp, r)
            add_triangle(fig, sm, r, t, cautions)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI,
                        facecolor="white", bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            rows.append([tag, s, f"{r['isc']:.4f}", f"{r['voc']:.3f}", f"{r['ff']:.4f}",
                         f"{t['i1']:.4f}", f"{t['voc1']:.3f}", f"{t['dV']:.4f}",
                         f"{t['dI']:.5f}", f"{t['slope']:.6f}", f"{t['rs']:.4f}",
                         "; ".join(cautions), "; ".join(r["warnings"])])
            print(f"  S{s:>2}: Voc1 = {t['voc1']:6.2f} V, Rs = {t['rs']:8.3f} ohm"
                  + (f"  [caution: {len(cautions)}]" if cautions else ""), flush=True)

    if only is None:
        with open(OUT_DIR / "Series_resistance_slope_method.csv", "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["Dataset", "Sample", "Isc (A)", "Voc (V)", "FF = Pmp / (Voc x Isc)",
                        f"I1 = {100 * TRI_HEIGHT:.0f}% of Isc (A)", "Voc1 (V)",
                        "dVoc = Voc - Voc1 (V)", "dIoc = 0 - I1 (A)",
                        "Slope dIoc / dVoc (A/V)",
                        "Rs = -dVoc / dIoc (ohm)", "Rs caution",
                        "Other notes on the smooth curve"])
            w.writerows(rows)
        print(f"\nSaved {len(rows)} graphs and Series_resistance_slope_method.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
