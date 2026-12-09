"""
Shunt resistance from the slope of the I-V curve at Isc, drawn on the smooth
I-V / P-V graphs that have the excluded readings marked.

Run in VS Code (Run Python File) or from a terminal:
    python shunt_resistance.py

Construction (as in the corrected hand sketch, slope method)
------------------------------------------------------------
    1. Draw the tangent to the I-V curve at Isc (along the flat part),
       carried on a little past Vmp.
    2. Go up the vertical line at Vmp, past the maximum power point, to the
       tangent. Carry that point across to the current axis: that current is I1.
    3. dI = Isc - I1, the bracket on the current axis between Isc and I1.
    4. Rsh = Vmp / dI = Vmp / (Isc - I1)
       (= -dV/dI at Isc; dI / Vmp itself is the shunt conductance)

The slope at Isc is taken from the smooth curve (five-parameter single-diode
model fitted in "Smooth IV-PV Graphs"):
    -dV/dI |V=0 = Rs_model + 1 / ( I0/a * exp(Isc Rs_model / a) + 1/Rsh_model )
and checked against a numerical derivative of the same curve.

Nothing is written inside the plot; the legend, a results table and notes
below the graph explain the construction.

Used, not changed:
    ../Smooth IV-PV Graphs/generate_smooth_iv_pv_graphs.py           (smooth curves)
    ../Smooth IV-PV Graphs with Excluded Data/mark_excluded_data.py  (excluded readings)
    ../PV_18_Oct_Filtered_Separate_Sample_Tables.md
    ../PV_01_November_Filtered_Separate_Sample_Tables.md
Outputs:
    Graphs/<dataset>/<dataset>_Sample_<n>.png
    Graphs/Shunt_resistance.csv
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

LEGEND_SHIFT = 0.025     # room for the extra legend row (tangent at Isc, I1, dI)
TABLE_GAP = 0.075        # room for the shunt-resistance table under the results table
FLAT_LIMIT = 0.01        # dI below 1 % of Isc: flat part practically level
C_SH = "#191919"         # shunt construction lines and marks
TANGENT_LS = (0, (6, 2, 1.5, 2))   # dash-dot, so the tangent shows where it lies on the curve
I1_LS = (0, (4, 3))      # dashed line carrying I1 across to the current axis
DI_X = 0.035             # dI bracket position, as a fraction of the voltage axis (next to the I axis)


def load_module(name, path):
    """Import a sibling script without running it or writing __pycache__ into its folder."""
    if not path.exists():
        sys.exit(f"Cannot find {path}")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slope_at_isc(sm, r):
    """-dV/dI of the smooth I-V curve at V = 0 (ohm), analytical and numerical."""
    Iph, I0, Rs, Rsh, a, isc = r["Iph"], r["I0"], r["Rs"], r["Rsh"], r["a"], r["isc"]
    g = I0 / a * np.exp(isc * Rs / a) + 1.0 / Rsh     # diode + shunt conductance at V = 0
    analytic = Rs + 1.0 / g
    h = 1e-4 * max(r["voc"], 1e-3)                   # tiny voltage step up from V = 0
    i_h = sm.sdm_current(h, Iph, I0, Rs, Rsh, a)
    i_0 = sm.sdm_current(0.0, Iph, I0, Rs, Rsh, a)
    numeric = -h / (i_h - i_0) if i_h != i_0 else np.inf
    return float(analytic), float(numeric)


def shunt_resistance(sm, r):
    rsh, rsh_num = slope_at_isc(sm, r)
    if not np.isclose(rsh, rsh_num, rtol=5e-3):
        raise RuntimeError(f"shunt slope check failed: {rsh} vs {rsh_num}")
    i1 = r["isc"] - r["vmp"] / rsh
    return dict(rsh=rsh, i1=i1, di=r["isc"] - i1)


def rsh_cautions(sm, smp, r, sh):
    """Cases where Vmp / dI from the slope at Isc should be read with care."""
    out = []
    V = smp["V"]
    if V.min() > sm.ISC_EXTRAP_LIMIT * V.max():
        out.append(f"the sweep starts at {V.min():.1f} V, so the curve from 0 V to "
                   f"{V.min():.1f} V, and its slope at Isc, are extrapolated by the smooth curve")
    if sh["di"] < FLAT_LIMIT * r["isc"]:
        out.append("the flat part is almost level (ΔI under 1% of Isc), so Rsh is very large "
                   "and only roughly determined")
    d_isc = 100 * (r["isc"] - smp["isc_inst"]) / smp["isc_inst"]
    if abs(d_isc) > sm.ISC_TOLERANCE:
        out.append(f"the tangent starts at the curve's Isc, {d_isc:+.1f}% from the instrument Isc")
    if r["rms"] > sm.SHAPE_MISFIT:
        out.append("the readings have steps, so the slope is that of the smooth curve, "
                   "not of the readings near Isc")
    return out


def add_shunt(fig, sm, r, sh, cautions):
    """Draw the tangent at Isc, the I1 point and the dI bracket; add legend/table/notes."""
    ax = fig.axes[0]                               # current axis
    isc, vmp = r["isc"], r["vmp"]
    i1, di, R = sh["i1"], sh["di"], sh["rsh"]
    xmax = ax.get_xlim()[1]

    # 1. tangent at Isc along the flat part, carried a little past Vmp
    v_end = min(vmp + 0.12 * xmax, xmax)
    ax.plot([0.0, v_end], [isc, isc - v_end / R], ls=TANGENT_LS, lw=1.3, color=C_SH, zorder=4)
    # 2. up the Vmp line from the maximum power point to the tangent ...
    ax.plot([vmp, vmp], [r["imp"], i1], color=C_SH, lw=1.1, zorder=4)
    ax.plot(vmp, i1, ls="none", marker="h", ms=8, mfc="white", mec=C_SH, mew=1.6, zorder=7)
    #    ... and that point carried across to the current axis: I1
    ax.plot([0.0, vmp], [i1, i1], ls=I1_LS, lw=1.1, color=C_SH, zorder=2)
    # 3. dI bracket on the current axis, between Isc and I1
    x = DI_X * xmax
    ax.annotate("", xy=(x, isc), xytext=(x, i1), zorder=7,
                arrowprops=dict(arrowstyle="<|-|>", color=C_SH, lw=1.1,
                                shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.plot([0.0, x + 0.012 * xmax], [isc, isc], color=C_SH, lw=0.9, zorder=7)
    ax.plot([0.0, x + 0.012 * xmax], [i1, i1], color=C_SH, lw=0.9, zorder=7)

    # ---------------- below the graph ----------------
    title, note = fig.texts[0], fig.texts[1]
    table_ax = fig.axes[2]                         # results table
    for t in (title, note):
        x0, y0 = t.get_position()
        t.set_position((x0, y0 - LEGEND_SHIFT))
    p = table_ax.get_position()
    table_ax.set_position([p.x0, p.y0 - LEGEND_SHIFT, p.width, p.height])

    # one more legend row, under the two the excluded-data script made
    low = min(lg.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y0
              for lg in fig.legends)
    handles = [Line2D([], [], color=C_SH, lw=1.3, ls=TANGENT_LS),
               Line2D([], [], ls=I1_LS, lw=1.1, color=C_SH, marker="h", ms=8, mfc="white",
                      mec=C_SH, mew=1.6),
               Line2D([], [], color=C_SH, ls="none", marker=r"$\updownarrow$", ms=11)]
    labels = ["Tangent to I–V at Isc (slope = −1/Rsh)",
              "I1 (tangent at Vmp, read on the I axis)",
              "ΔI = Isc − I1 (on the I axis)"]
    fig.legend(handles=handles, labels=labels, loc="upper center",
               bbox_to_anchor=(0.5, low - 0.043), ncol=3, frameon=False,
               fontsize=8.5, handlelength=2.4, columnspacing=1.6)

    # shunt-resistance table under the results table
    p = table_ax.get_position()
    shax = fig.add_axes([p.x0, p.y0 - TABLE_GAP + 0.01, p.width, 0.06])
    shax.axis("off")
    col = ["I1 (A)", "ΔI = Isc − I1 (A)", "Vmp (V)", "Rsh = Vmp / ΔI (Ω)"]
    vals = [f"{i1:.4f}", f"{di:.4f}", f"{vmp:.2f}", f"{R:.0f}" if R >= 100 else f"{R:.1f}"]
    tbl = shax.table(cellText=[vals], colLabels=col, loc="center", cellLoc="center")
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
    extra = ("Shunt resistance (slope method): the tangent to the smooth I–V curve at Isc "
             "is met by the vertical line at Vmp and that point is carried across to the "
             f"current axis as I1; ΔI = Isc − I1 on the current axis; Rsh = Vmp / ΔI = Vmp"
             f" / (Isc − I1) = −dV/dI at Isc "
             "(ΔI / Vmp is the shunt conductance).")
    if cautions:
        extra += " Caution for Rsh: " + "; ".join(cautions) + "."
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
            sh = shunt_resistance(sm, r)
            cautions = rsh_cautions(sm, smp, r, sh)
            fig = sm.make_figure(tag, ds_name, s, smp, r)
            ex.add_excluded(fig, sm, smp, r, filt.get(s, []))
            add_shunt(fig, sm, r, sh, cautions)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI,
                        facecolor="white", bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            rows.append([tag, s, f"{r['isc']:.4f}", f"{r['vmp']:.3f}", f"{r['imp']:.4f}",
                         f"{sh['i1']:.5f}", f"{sh['di']:.5f}", f"{sh['rsh']:.2f}",
                         f"{1000 * sh['di'] / r['vmp']:.4f}",
                         "yes" if r["smooth_ok"] else "no",
                         "; ".join(cautions), "; ".join(r["warnings"])])
            print(f"  S{s:>2}: I1 = {sh['i1']:.4f} A, dI = {sh['di']:.4f} A, "
                  f"Rsh = {sh['rsh']:9.1f} ohm"
                  + (f"  [caution: {len(cautions)}]" if cautions else ""), flush=True)

    if only is None:
        with open(OUT_DIR / "Shunt_resistance.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Dataset", "Sample", "Isc (A)", "Vmp (V)", "Imp (A)", "I1 (A)",
                        "dI = Isc - I1 (A)", "Rsh = Vmp / dI (ohm)",
                        "Shunt conductance dI / Vmp (mS)", "Smooth curve check passed",
                        "Rsh caution", "Other notes on the smooth curve"])
            w.writerows(rows)
        print(f"\nSaved {len(rows)} graphs and Shunt_resistance.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
