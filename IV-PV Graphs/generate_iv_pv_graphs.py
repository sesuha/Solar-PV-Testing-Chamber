"""
Smooth I-V / P-V graphs for every sample of the Solar PV Testing Chamber.

Run in VS Code (Run Python File) or from a terminal:
    python generate_iv_pv_graphs.py

Inputs : the *_Filtered_Separate_Sample_Tables.md files in this folder
Outputs: IV_PV_Graphs/<dataset>/<dataset>_Sample_<n>.png   (one graph per sample)
         IV_PV_Graphs/IV_PV_parameters.csv                  (all extracted values)
         IV_PV_Graphs/QA/...                                 (check sheets, optional)

Method (per sample)
-------------------
1. Read the '## Filtered data' table (points already filtered so voltage only
   decreases) and the instrument Voc / Isc from the '## Summary' table.
2. A cubic smoothing spline I(V) is fitted with its shape locked in, so the
   line can never be crooked:
     - first choice: I always falls and bends one way only (ideal I-V shape);
     - if that misses the measured maximum power by more than 2 % (the curve
       has real steps/shoulders, e.g. bypass diodes or shading), a spline
       that only has to fall steadily is used instead.
3. Points that do not follow the sequence (sit above or below the curve) are
   found by their distance to the fitted curve (robust MAD threshold), left out
   completely, and the curve is refitted (max 2 passes, max 10 % of points).
4. P = I x V is computed from the smooth curve (so Pmp = Vmp x Imp exactly).
   Voc = V where the smooth curve reaches I = 0; Isc = smooth curve at V = 0;
   MPP = maximum of the smooth P. If the sweep stopped above 5 % of Voc, the
   instrument Isc is added as an anchor point at V = 0.
6. Graph: I and P against V on one figure. Nothing is written inside the plot;
   the legend, sample details and the results table are placed below it.
"""
from pathlib import Path
import csv
import textwrap

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "IV_PV_Graphs"

DATASETS = [  # (label used in file names, display name, markdown file)
    ("Oct18", "18 October 2026", "PV_18_Oct_Filtered_Separate_Sample_Tables.md"),
    ("Nov01", "1 November 2026", "PV_01_November_Filtered_Separate_Sample_Tables.md"),
]

N_KNOTS = 24             # interior knots of the smoothing spline
SMOOTH_CONCAVE = 1e-4    # smoothing strength for the single-bend fit
SMOOTH_MONOTONE = 3e-3   # smoothing strength for the monotone fit (stepped curves)
PMP_TOLERANCE = 2.0      # % allowed between smooth Pmp and highest measured P
ISC_TOLERANCE = 3.0      # % allowed between smooth-curve Isc and instrument Isc
OUTLIER_Z = 3.5          # robust z-score above which a point is left out
MAX_LEFT_OUT = 0.10      # never leave out more than 10 % of a sample's points
ISC_EXTRAP_LIMIT = 0.05  # sweep must reach below 5 % of Voc, else instrument Isc is used
ANCHOR_WEIGHT = 5.0      # weight of the instrument Isc point for short sweeps
MAKE_QA_SHEETS = True    # extra check sheets with the points shown (not the graphs)
DPI = 300

C_I = "#257de0"          # current curve (blue)
C_P = "#f47230"          # power curve (orange)
C_INK = "#191919"
C_INK2 = "#666666"
C_GRID = "#e6e6e6"


# ----------------------------------------------------------------------------
# Reading the markdown tables
# ----------------------------------------------------------------------------
def _md_table(lines, heading):
    """Header and rows of the markdown table directly under '## heading'."""
    rows, inside = [], False
    for line in lines:
        s = line.strip()
        if s.startswith("## "):
            if inside:
                break
            inside = s[3:].strip().lower() == heading.lower()
            continue
        if inside and s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set(":- ") for c in cells):  # separator row
                continue
            rows.append(cells)
    if not rows:
        raise ValueError(f"No '## {heading}' table found")
    return rows[0], rows[1:]


def _col(header, *names):
    low = [h.lower() for h in header]
    for n in names:
        if n.lower() in low:
            return low.index(n.lower())
    raise KeyError(f"None of {names} found in header {header}")


def load_dataset(md_path):
    """{sample: dict(V, I, voc_inst, isc_inst, datetime)} from one .md file."""
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()

    hdr, rows = _md_table(lines, "Summary")
    cs, cv = _col(hdr, "Sample No.", "Sample"), _col(hdr, "Voc (V)", "Vopen (V)")
    ci, ct = _col(hdr, "Isc (A)", "Ishort (A)"), _col(hdr, "Date & Time")
    summary = {int(r[cs]): dict(voc_inst=float(r[cv]), isc_inst=float(r[ci]), datetime=r[ct])
               for r in rows if r[cs].isdigit()}          # skips the 'Total' row

    hdr, rows = _md_table(lines, "Filtered data")
    cs, cV, cI = _col(hdr, "Sample No.", "Sample"), _col(hdr, "V (V)"), _col(hdr, "I (A)")
    pts = {}
    for r in rows:
        pts.setdefault(int(r[cs]), []).append((float(r[cV]), float(r[cI])))

    data = {}
    for s, p in sorted(pts.items()):
        a = np.array(p)
        data[s] = dict(V=a[:, 0], I=a[:, 1],
                       **summary.get(s, dict(voc_inst=np.nan, isc_inst=np.nan, datetime="")))
    return data


# ----------------------------------------------------------------------------
# Cleaning and smoothing
# ----------------------------------------------------------------------------
def _bspline_basis(x, knots, k=3):
    """Design matrix of all cubic B-splines on `knots`, evaluated at x."""
    n_coef = len(knots) - k - 1
    return BSpline(knots, np.eye(n_coef), k, extrapolate=True)(x)


def fit_iv(V, I, w, v_end, shape):
    """Least-squares cubic spline I(V) on [0, v_end] with a guaranteed shape.

    shape = "concave"  : I falls steadily and bends only one way (ideal I-V shape)
    shape = "monotone" : I falls steadily (allows genuine steps/shoulders)

    The constraints are placed on the B-spline control polygon: its slopes
    (divided differences over the Greville abscissae) are exactly the
    coefficients of I'(V), so  slopes <= 0  ->  I' <= 0  everywhere, and
    non-increasing slopes  ->  I'' <= 0  everywhere.
    """
    k = 3
    # evenly spaced knots, plus extra knots where the measurements are dense
    # (the steep drop towards Voc), so the curve can bend as sharply as the data do
    inner = np.r_[np.linspace(0, v_end, N_KNOTS + 2)[1:-1],
                  np.quantile(V[V > 0], np.linspace(0, 1, N_KNOTS // 2 + 2)[1:-1])]
    inner = np.sort(inner[(inner > 0.005 * v_end) & (inner < 0.995 * v_end)])
    inner = inner[np.r_[True, np.diff(inner) > 0.004 * v_end]]
    knots = np.r_[[0.0] * (k + 1), inner, [v_end] * (k + 1)]
    m = len(knots) - k - 1
    grev = np.array([knots[j + 1:j + k + 1].mean() for j in range(m)])
    h = np.diff(grev)

    # coefficients c = T @ p, with p = [c0, a_0 .. a_{m-2}], all a >= 0
    T = np.zeros((m, m))
    T[:, 0] = 1.0
    for j in range(m - 1):              # slope s_j as a combination of the a's
        s = np.zeros(m)
        if shape == "concave":
            s[1:j + 2] = -1.0           # s_j = -(a_0 + ... + a_j)
        else:
            s[j + 1] = -1.0             # s_j = -a_j
        T[j + 1:, :] += np.outer(np.ones(m - j - 1), s * h[j])

    B = _bspline_basis(V, knots) * w[:, None]
    D2 = np.diff(np.eye(m), 2, axis=0)
    lam = SMOOTH_CONCAVE if shape == "concave" else SMOOTH_MONOTONE
    A = np.vstack([B @ T, np.sqrt(lam * len(V)) * D2 @ T])
    b = np.r_[I * w, np.zeros(D2.shape[0])]
    lb = np.r_[-np.inf, np.zeros(m - 1)]
    sol = lsq_linear(A, b, bounds=(lb, np.inf), method="bvls")
    return BSpline(knots, T @ sol.x, k, extrapolate=True)


def distance_to_curve(V, I, spl, v_end, i_scale):
    """Distance of each point to the fitted curve, with V and I both scaled to 0-1."""
    vg = np.linspace(0, v_end, 1500)
    ig = spl(vg)
    dv = (V[:, None] - vg[None, :]) / v_end
    di = (I[:, None] - ig[None, :]) / i_scale
    return np.sqrt(dv ** 2 + di ** 2).min(axis=1)


def robust_fit(V, I, shape, anchor):
    """Fit, leave out the off-sequence points, refit (at most 2 passes, <=10 % of points)."""
    keep = np.ones(len(V), bool)
    v_end, i_scale = V.max(), I.max()
    budget = int(MAX_LEFT_OUT * len(V))
    for _ in range(2):
        Vf, If, wf = V[keep], I[keep], np.ones(keep.sum())
        if anchor is not None:                       # instrument Isc at V = 0
            Vf, If, wf = np.r_[0.0, Vf], np.r_[anchor, If], np.r_[ANCHOR_WEIGHT, wf]
        spl = fit_iv(Vf, If, wf, v_end, shape)
        d = distance_to_curve(V, I, spl, v_end, i_scale)
        scale = 1.4826 * np.median(d[keep]) + 1e-4
        cand = np.where(keep & (d > OUTLIER_Z * scale))[0]
        room = budget - int((~keep).sum())
        if len(cand) == 0 or room <= 0:
            break
        worst = cand[np.argsort(d[cand])[::-1][:room]]
        keep[worst] = False
    Vf, If, wf = V[keep], I[keep], np.ones(keep.sum())
    if anchor is not None:
        Vf, If, wf = np.r_[0.0, Vf], np.r_[anchor, If], np.r_[ANCHOR_WEIGHT, wf]
    return fit_iv(Vf, If, wf, v_end, shape), keep


def curve_parameters(spl, v_end):
    """Dense smooth curve from V = 0 to Voc and the key points on it."""
    vg = np.linspace(0, v_end, 6000)
    ig = spl(vg)
    if ig[-1] > 0:                                   # carry on with the end slope to I = 0
        slope = spl.derivative()(v_end)
        voc = v_end + ig[-1] / -slope if slope < 0 else v_end
    else:
        j = int(np.argmax(ig <= 0))
        voc = float(np.interp(0, [ig[j], ig[j - 1]], [vg[j], vg[j - 1]]))
    Vc = np.linspace(0, voc, 6000)
    Ic = np.clip(spl(Vc), 0, None)
    Ic[-1] = 0.0
    if v_end < voc:                                  # straight continuation beyond the data
        slope = spl.derivative()(v_end)
        beyond = Vc > v_end
        Ic[beyond] = np.clip(spl(v_end) + slope * (Vc[beyond] - v_end), 0, None)
    Pc = Vc * Ic
    k = int(np.argmax(Pc))
    return dict(Vc=Vc, Ic=Ic, Pc=Pc, voc=float(voc), isc=float(Ic[0]),
                vmp=float(Vc[k]), imp=float(Ic[k]), pmp=float(Pc[k]))


def analyse(sample):
    V, I = sample["V"], sample["I"]
    pmax_points = float(np.max(V * I))              # from the filtered input data
    v0 = V.max()
    short_sweep = V.min() > ISC_EXTRAP_LIMIT * v0
    anchor = sample["isc_inst"] if short_sweep else None

    # The single-bend fit is kept only if it agrees with the measurements at
    # both ends that matter: the maximum power and (when the sweep reaches 0 V)
    # the directly measured short-circuit current. Otherwise the monotone fit,
    # which can follow real shoulders and the rise near 0 V, is used.
    result, best_score = None, np.inf
    for shape in ("concave", "monotone"):
        spl, keep = robust_fit(V, I, shape, anchor)
        r = curve_parameters(spl, v0)
        r["gap"] = 100 * (r["pmp"] - pmax_points) / pmax_points
        isc_gap = 0.0 if short_sweep else 100 * (r["isc"] - sample["isc_inst"]) / sample["isc_inst"]
        r.update(shape=shape, keep=keep)
        score = max(abs(r["gap"]) / PMP_TOLERANCE, abs(isc_gap) / ISC_TOLERANCE)
        if score < best_score:
            result, best_score = r, score
        if score <= 1.0:                            # concave is preferred when it fits
            result = r
            break

    r = result
    r["ff"] = r["pmp"] / (r["voc"] * r["isc"]) if r["voc"] > 0 and r["isc"] > 0 else np.nan
    r["V_used"], r["I_used"] = V[r["keep"]], I[r["keep"]]
    r["removed"] = int((~r["keep"]).sum())
    r["pmax_points"] = pmax_points
    r["isc_source"] = "instrument (sweep ended at %.1f V)" % V.min() if short_sweep else "smooth curve"
    r["fit_name"] = ("single-bend I–V shape" if r["shape"] == "concave"
                     else "monotone (curve has steps/shoulders)")
    # warnings for the user
    notes = []
    if abs(r["gap"]) > PMP_TOLERANCE:
        why = (" (that reading was left out as off-sequence)"
               if not r["keep"][int(np.argmax(V * I))] else "")
        notes.append(f"Pmp {r['gap']:+.1f}% vs highest measured P{why}")
    if V.min() > 0.5 * v0:
        notes.append("sweep covers only the top of the curve; Isc side is extrapolated")
    d_isc = 100 * (r["isc"] - sample["isc_inst"]) / sample["isc_inst"]
    if not short_sweep and abs(d_isc) > ISC_TOLERANCE:
        notes.append(f"smooth-curve Isc is {d_isc:+.1f}% vs instrument Isc")
    if sample["voc_inst"] and abs(r["voc"] - sample["voc_inst"]) > 0.03 * sample["voc_inst"]:
        notes.append(f"Voc differs from instrument by {r['voc'] - sample['voc_inst']:+.2f} V")
    r["warnings"] = notes
    return r


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def _style_axes(ax):
    for side in ("top",):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=C_INK2, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#b3b3b3")


def make_figure(tag, ds_name, s, smp, r, show_points=False):
    fig = plt.figure(figsize=(8, 8.2))
    ax = fig.add_axes([0.11, 0.42, 0.78, 0.53])   # the graph
    axp = ax.twinx()

    voc, isc, vmp, imp, pmp = r["voc"], r["isc"], r["vmp"], r["imp"], r["pmp"]
    xmax, imax, pmax = 1.06 * voc, 1.12 * isc, 1.12 * pmp

    # guide lines through the maximum power point
    ax.plot([vmp, vmp], [0, imp], ls="--", lw=1, color=C_INK2, zorder=1)
    ax.plot([0, vmp], [imp, imp], ls="--", lw=1, color=C_I, alpha=0.6, zorder=1)
    axp.plot([vmp, vmp], [0, pmp], ls="--", lw=1, color=C_INK2, zorder=1)
    axp.plot([vmp, xmax], [pmp, pmp], ls="--", lw=1, color=C_P, alpha=0.6, zorder=1)

    ax.plot(r["Vc"], r["Ic"], color=C_I, lw=2.2, zorder=3, solid_capstyle="round")
    axp.plot(r["Vc"], r["Pc"], color=C_P, lw=2.2, zorder=3, solid_capstyle="round")
    if show_points:
        ax.plot(smp["V"], smp["I"], ".", color="#999999", ms=3, zorder=2)
        ax.plot(r["V_used"], r["I_used"], ".", color=C_I, ms=3, alpha=0.5, zorder=2)
        axp.plot(r["V_used"], r["V_used"] * r["I_used"], ".", color=C_P, ms=3, alpha=0.5, zorder=2)

    mk = dict(ms=9, mec="white", mew=1.5, zorder=5, clip_on=False, ls="none")
    ax.plot(0, isc, marker="s", color=C_INK, **mk)          # Isc
    ax.plot(voc, 0, marker="D", color=C_INK, **mk)          # Voc
    ax.plot(vmp, imp, marker="o", color=C_I, **mk)          # Imp / Vmp on I-V
    axp.plot(vmp, pmp, marker="*", color=C_P, **{**mk, "ms": 15})  # Pmp on P-V
    ax.plot(vmp, 0, marker="^", color=C_INK2, **mk)         # Vmp on V axis
    ax.plot(0, imp, marker=">", color=C_I, **mk)            # Imp on I axis

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, imax)
    axp.set_ylim(0, pmax)
    ax.set_xlabel("Voltage, V (V)", color=C_INK, fontsize=10)
    ax.set_ylabel("Current, I (A)", color=C_INK, fontsize=10)
    axp.set_ylabel("Power, P (W)", color=C_INK, fontsize=10)
    ax.grid(True, color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for a in (ax, axp):
        _style_axes(a)
    ax.set_zorder(axp.get_zorder() + 1)    # current curve/markers above power grid
    ax.patch.set_visible(False)

    # ---------------- everything below the graph ----------------
    handles = [
        Line2D([], [], color=C_I, lw=2.2, label="I–V curve"),
        Line2D([], [], color=C_P, lw=2.2, label="P–V curve"),
        Line2D([], [], marker="s", color=C_INK, ls="none", ms=8, label="Isc"),
        Line2D([], [], marker="D", color=C_INK, ls="none", ms=7, label="Voc"),
        Line2D([], [], marker="o", color=C_I, ls="none", ms=8, label="MPP on I–V (Vmp, Imp)"),
        Line2D([], [], marker="*", color=C_P, ls="none", ms=12, label="Pmp on P–V"),
        Line2D([], [], marker="^", color=C_INK2, ls="none", ms=8, label="Vmp"),
        Line2D([], [], marker=">", color=C_I, ls="none", ms=8, label="Imp"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.335),
               ncol=4, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.4)

    fig.text(0.5, 0.245, f"Sample {s}  |  {ds_name} dataset  |  measured {smp['datetime']}",
             ha="center", fontsize=11, color=C_INK, weight="bold")

    col = ["Isc (A)", "Voc (V)", "Imp (A)", "Vmp (V)", "Pmp (W)", "FF"]
    vals = [f"{isc:.3f}", f"{voc:.2f}", f"{imp:.3f}", f"{vmp:.2f}", f"{pmp:.2f}",
            f"{r['ff']:.3f}"]
    tax = fig.add_axes([0.11, 0.115, 0.78, 0.11])
    tax.axis("off")
    tbl = tax.table(cellText=[vals], colLabels=col, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(weight="bold", color=C_INK)

    lines = [
        f"Instrument readings: Voc = {smp['voc_inst']:.2f} V, Isc = {smp['isc_inst']:.3f} A.   "
        f"Isc on the graph taken from: {r['isc_source']}.",
        f"Smooth curve: {r['fit_name']}; {len(r['I_used'])} of {len(smp['I'])} filtered points "
        f"used ({r['removed']} off-sequence points left out).   FF = Pmp / (Voc × Isc).",
    ]
    if r["warnings"]:
        lines.append("Note: " + "; ".join(r["warnings"]) + ".")
    note = "\n".join(textwrap.fill(t, 115) for t in lines)
    fig.text(0.5, 0.085, note, ha="center", va="top", fontsize=8, color=C_INK2, linespacing=1.6)
    return fig


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    rows, warnings = [], []
    for tag, ds_name, fname in DATASETS:
        data = load_dataset(HERE / fname)
        (OUT_DIR / tag).mkdir(exist_ok=True)
        if MAKE_QA_SHEETS:
            (OUT_DIR / "QA" / tag).mkdir(parents=True, exist_ok=True)
        print(f"\n{ds_name}: {len(data)} samples")
        for s, smp in data.items():
            r = analyse(smp)
            fig = make_figure(tag, ds_name, s, smp, r)
            fig.savefig(OUT_DIR / tag / f"{tag}_Sample_{s:02d}.png", dpi=DPI, facecolor="white",
                        bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            if MAKE_QA_SHEETS:
                fig = make_figure(tag, ds_name, s, smp, r, show_points=True)
                fig.savefig(OUT_DIR / "QA" / tag / f"QA_{tag}_Sample_{s:02d}.png", dpi=110,
                            facecolor="white")
                plt.close(fig)

            if r["warnings"]:
                warnings.append(f"{tag} S{s}: " + "; ".join(r["warnings"]))
            print(f"  S{s:>2}: Voc={r['voc']:6.2f}  Isc={r['isc']:.3f}  Vmp={r['vmp']:6.2f}  "
                  f"Imp={r['imp']:.3f}  Pmp={r['pmp']:6.2f}  FF={r['ff']:.3f}  "
                  f"{r['shape']:8s} left out={r['removed']:2d}  Pmp vs data {r['gap']:+.1f}%")
            rows.append([tag, s, smp["datetime"], f"{r['isc']:.4f}", f"{r['voc']:.3f}",
                         f"{r['imp']:.4f}", f"{r['vmp']:.3f}", f"{r['pmp']:.3f}", f"{r['ff']:.4f}",
                         r["isc_source"], smp["isc_inst"], smp["voc_inst"], r["fit_name"],
                         f"{r['gap']:+.2f}", len(smp["I"]), len(r["I_used"]), r["removed"],
                         "; ".join(r["warnings"])])

    with open(OUT_DIR / "IV_PV_parameters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Sample", "Date & time", "Isc (A)", "Voc (V)", "Imp (A)",
                    "Vmp (V)", "Pmp (W)", "FF", "Isc source", "Instrument Isc (A)",
                    "Instrument Voc (V)", "Curve shape", "Pmp vs highest measured P (%)",
                    "Filtered points", "Points used", "Points left out", "Notes"])
        w.writerows(rows)

    print(f"\nSaved {len(rows)} graphs and IV_PV_parameters.csv to {OUT_DIR}")
    if warnings:
        print("\nWorth a look:\n  " + "\n  ".join(warnings))


if __name__ == "__main__":
    main()
