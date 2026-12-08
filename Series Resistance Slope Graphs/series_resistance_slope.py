"""
Series resistance from the slope of the I-V curve at Voc, drawn on the smooth
I-V / P-V graphs that have the excluded readings marked.

Run in VS Code (Run Python File) or from a terminal:
    python series_resistance_slope.py

Construction (same as the hand sketch, slope method of the methods paper)
--------------------------------------------------------------------------
    1. Draw the tangent to the I-V curve at Voc (the steep, nearly straight end).
    2. Extend it upwards until it meets the horizontal Imp line, at V1.
    3. Drop a dotted line from that point to the voltage axis.
    4. dV = Voc - V1  and  Rs = dV / Imp      (= -dV/dI at Voc)

The slope at Voc is taken from the smooth curve (the five-parameter
single-diode model fitted in "Smooth IV-PV Graphs"):
    -dV/dI |Voc = Rs_model + 1 / ( I0/a * exp(Voc/a) + 1/Rsh )
and checked against a numerical derivative of the same curve.
Because the I-V curve bends one way only, V1 always lies between Vmp and Voc.

Nothing is written inside the plot; the legend, a results table and notes
below the graph explain the construction.

Used, not changed:
    ../Smooth IV-PV Graphs/generate_smooth_iv_pv_graphs.py           (smooth curves)
    ../Smooth IV-PV Graphs with Excluded Data/mark_excluded_data.py  (excluded readings)
    ../PV_18_Oct_Filtered_Separate_Sample_Tables.md
    ../PV_01_November_Filtered_Separate_Sample_Tables.md
Outputs:
    Graphs/<dataset>/<dataset>_Sample_<n>.png
    Graphs/Series_resistance.csv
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

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EXCL_SCRIPT = PROJECT / "Smooth IV-PV Graphs with Excluded Data" / "mark_excluded_data.py"
OUT_DIR = HERE / "Graphs"
DPI = 300

LEGEND_SHIFT = 0.025     # room for the extra legend row (tangent, V1, dV)
TABLE_GAP = 0.075        # room for the series-resistance table under the results table
FF_STRAIGHT = 0.43       # below this the I-V curve is far from a normal diode shape
LOW_CURRENT = 0.10       # A; below this the diode's own resistance dominates at Voc
C_TAN = "#191919"        # tangent line and its construction marks


def load_module(name, path):
    """Import a sibling script without running it or writing __pycache__ into its folder."""
    if not path.exists():
        sys.exit(f"Cannot find {path}")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slope_at_voc(sm, r):
    """-dV/dI of the smooth I-V curve at Voc (ohm), analytical and numerical."""
    Iph, I0, Rs, Rsh, a, voc = r["Iph"], r["I0"], r["Rs"], r["Rsh"], r["a"], r["voc"]
    g_diode = I0 / a * np.exp(voc / a)                 # diode conductance at Voc
    analytic = Rs + 1.0 / (g_diode + 1.0 / Rsh)
    h = 1e-5 * max(r["isc"], 1e-6)                    # tiny current step up from I = 0
    v_h = sm.sdm_voltage(h, Iph, I0, Rs, Rsh, a)
    v_0 = sm.sdm_voltage(0.0, Iph, I0, Rs, Rsh, a)
    numeric = -(v_h - v_0) / h
    return float(analytic), float(numeric)


def series_resistance(sm, r):
    rs_slope, rs_num = slope_at_voc(sm, r)
    if not np.isclose(rs_slope, rs_num, rtol=1e-3):
        raise RuntimeError(f"slope check failed: {rs_slope} vs {rs_num}")
    v1 = r["voc"] - r["imp"] * rs_slope
    return dict(rs_slope=rs_slope, v1=v1, dv=r["voc"] - v1)


def rs_cautions(sm, smp, r):
    """Cases where dV/Imp from the slope at Voc should not be read as the series resistance."""
    out = []
    if r["isc"] < LOW_CURRENT:
        out.append(f"very low current (Isc {r['isc']:.3f} A): near Voc the slope is set mostly "
                   "by the diode itself, so ΔV/Imp greatly overstates Rs")
    if r["ff"] < FF_STRAIGHT:
        out.append(f"low fill factor (FF {r['ff']:.2f}): the curve is far from a normal diode shape, "
                   "so the slope at Voc includes more than the series resistance and ΔV/Imp overstates Rs")
    d_voc = r["voc"] - smp["voc_inst"]
    if abs(d_voc) > 0.03 * smp["voc_inst"]:
        out.append(f"the tangent is drawn at the curve's Voc, {d_voc:+.2f} V from the instrument Voc")
    if r["rms"] > sm.SHAPE_MISFIT:
        out.append("the readings have steps, so the slope is that of the smooth curve, "
                   "not of the readings near Voc")
    return out


def add_slope(fig, sm, r, rs, cautions):
    """Draw the tangent at Voc, the V1 point and the dV bracket; add legend/table/notes."""
    ax = fig.axes[0]                               # current axis
    voc, vmp, imp = r["voc"], r["vmp"], r["imp"]
    v1, R = rs["v1"], rs["rs_slope"]

    # 1. tangent at Voc, extended a little past the Imp line (as in the sketch)
    i_top = min(1.18 * imp, 0.97 * ax.get_ylim()[1])
    v_top = max(voc - i_top * R, 0.0)
    ax.plot([voc, v_top], [0.0, (voc - v_top) / R], color=C_TAN, lw=1.3, zorder=4,
            solid_capstyle="round")
    # 2. Imp line carried on from the MPP to the tangent
    ax.plot([vmp, v1], [imp, imp], ls="--", lw=1, color=sm.C_I, alpha=0.6, zorder=1)
    # 3. dotted drop from the crossing point to the voltage axis
    ax.plot([v1, v1], [0.0, imp], ls=":", lw=1.3, color=C_TAN, zorder=2)
    ax.plot(v1, imp, ls="none", marker="o", ms=7, mfc="white", mec=C_TAN, mew=1.6, zorder=7)
    # 4. dV bracket between V1 and Voc, just above the voltage axis
    y = 0.045 * ax.get_ylim()[1]
    ax.annotate("", xy=(voc, y), xytext=(v1, y), zorder=7,
                arrowprops=dict(arrowstyle="<|-|>", color=C_TAN, lw=1.1,
                                shrinkA=0, shrinkB=0, mutation_scale=9))
    for x in (v1, voc):
        ax.plot([x, x], [0.0, 2 * y], color=C_TAN, lw=0.9, zorder=7)

    # ---------------- below the graph ----------------
    title, note = fig.texts[0], fig.texts[1]
    table_ax = fig.axes[2]

    # one more legend row, under the two the excluded-data script made
    low = min(lg.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y0
              for lg in fig.legends)
    handles = [Line2D([], [], color=C_TAN, lw=1.3),
               Line2D([], [], ls="none", marker="o", ms=7, mfc="white", mec=C_TAN, mew=1.6),
               Line2D([], [], color=C_TAN, lw=1.1, marker="|", ms=8, mew=1.1)]
    labels = ["Tangent to I–V at Voc (slope = −1/Rs)",
              "V1 (tangent meets Imp line)",
              "ΔV = Voc − V1"]
    for t in (title, note):
        x0, y0 = t.get_position()
        t.set_position((x0, y0 - LEGEND_SHIFT))
    p = table_ax.get_position()
    table_ax.set_position([p.x0, p.y0 - LEGEND_SHIFT, p.width, p.height])
    fig.legend(handles=handles, labels=labels, loc="upper center",
               bbox_to_anchor=(0.5, low - 0.043), ncol=3, frameon=False,
               fontsize=8.5, handlelength=1.8, columnspacing=1.6)

    # series-resistance table under the results table
    p = table_ax.get_position()
    sax = fig.add_axes([p.x0, p.y0 - TABLE_GAP + 0.01, p.width, 0.06])
    sax.axis("off")
    col = ["V1 (V)", "ΔV = Voc − V1 (V)", "Imp (A)", "Rs = ΔV / Imp (Ω)"]
    vals = [f"{v1:.2f}", f"{rs['dv']:.2f}", f"{imp:.3f}", f"{R:.3f}"]
    tbl = sax.table(cellText=[vals], colLabels=col, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    for (row, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(weight="bold", color=sm.C_INK)
        elif c == 3:
            cell.set_text_props(weight="bold", color=sm.C_INK)

    x0, y0 = note.get_position()
    note.set_position((x0, y0 - TABLE_GAP))
    extra = ("Series resistance (slope method): the tangent to the smooth I–V curve at "
             f"Voc meets the Imp line at V1; Rs = ΔV / Imp ="
             f" (Voc − V1) / Imp = −dV/dI at Voc.")
    if cautions:
        extra += " Caution for Rs: " + "; ".join(cautions) + "."
    note.set_text(textwrap.fill(extra, 115, break_long_words=False) + "\n" + note.get_text())


def main(only=None):
    """only: optional {tag: {sample numbers}} to draw a subset (for quick checks)."""
    ex = load_module("mark_excluded_data", EXCL_SCRIPT)
    sm = ex.load_smooth_module()
    sm.self_check()
    rows = []
    for tag, ds_name, fname in sm.DATASETS:
        if only is not None and tag not in only:
            continue
        data = sm.load_dataset(PROJECT / fname)
        filt = ex.removed_points(sm, PROJECT / fname)
        (OUT_DIR / tag).mkdir(parents=True, exist_ok=True)
        print(f"\n{ds_name}: {len(data)} samples", flush=True)
        for s, smp in data.items():
            if only is not None and s not in only[tag]:
                continue
            r = sm.analyse(smp)
            rs = series_resistance(sm, r)
            fig = sm.make_figure(tag, ds_name, s, smp, r)
            ex.add_excluded(fig, sm, smp, r, filt.get(s, []))
            cautions = rs_cautions(sm, smp, r)
            add_slope(fig, sm, r, rs, cautions)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI,
                        facecolor="white", bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            rows.append([tag, s, f"{r['voc']:.3f}", f"{r['vmp']:.3f}", f"{r['imp']:.4f}",
                         f"{rs['v1']:.3f}", f"{rs['dv']:.3f}", f"{rs['rs_slope']:.4f}",
                         "yes" if r["smooth_ok"] else "no",
                         "; ".join(cautions), "; ".join(r["warnings"])])
            print(f"  S{s:>2}: V1 = {rs['v1']:6.2f} V, dV = {rs['dv']:5.2f} V, "
                  f"Imp = {r['imp']:.3f} A, Rs = {rs['rs_slope']:.3f} ohm, FF = {r['ff']:.2f}"
                  + (f"  [caution: {len(cautions)}]" if cautions else ""), flush=True)

    if only is None:
        with open(OUT_DIR / "Series_resistance.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Dataset", "Sample", "Voc (V)", "Vmp (V)", "Imp (A)", "V1 (V)",
                        "dV = Voc - V1 (V)", "Rs = dV / Imp (ohm)", "Smooth curve check passed",
                        "Rs caution", "Other notes on the smooth curve"])
            w.writerows(rows)
        print(f"\nSaved {len(rows)} graphs and Series_resistance.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
