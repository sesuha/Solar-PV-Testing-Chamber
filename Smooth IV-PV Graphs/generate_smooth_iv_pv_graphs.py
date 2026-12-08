"""
Fully smooth I-V / P-V graphs for every sample of the Solar PV Testing Chamber.

Run in VS Code (Run Python File) or from a terminal:
    python generate_smooth_iv_pv_graphs.py

Inputs : the *_Filtered_Separate_Sample_Tables.md files in the project folder
         (one level above this folder)
Outputs: IV_PV_Graphs/<dataset>/<dataset>_Sample_<n>.png   (one graph per sample)
         IV_PV_Graphs/IV_PV_parameters.csv                  (all extracted values)
         IV_PV_Graphs/QA/...                                 (check images, optional)

Method (per sample)
-------------------
1. Read the '## Filtered data' table (points already filtered so voltage only
   decreases) and the instrument Voc / Isc from the '## Summary' table.
2. Fit the five-parameter single-diode model (methods paper, Eq. 3):
       I = Iph - I0 [exp((V + I Rs)/a) - 1] - (V + I Rs)/Rsh
   Its curve always has the textbook I-V shape: it only falls, bends one way,
   and the power curve has exactly one peak. So the line can never be wavy
   or crooked, whatever the scatter in the readings.
   - fitted in both directions (current error in the flat part, voltage
     error in the steep part), robust loss, 25 starting points;
   - the instrument Isc is included as an anchor point at V = 0.
3. Points that do not follow the sequence (sit above or below the curve) are
   left out completely (robust MAD rule, max 10 % of points) and the model
   is fitted again.
4. Isc = I(0), Voc = V(I = 0), MPP = maximum of P = V x I on the model curve,
   FF = Pmp / (Voc x Isc).
5. Graph: I and P against V on one figure. Nothing is written inside the plot;
   the legend, sample details and the results table are placed below it.
"""
from pathlib import Path
import csv
import textwrap

import numpy as np
from scipy.optimize import least_squares
from scipy.special import wrightomega
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent                 # the .md data files are in the project folder
OUT_DIR = HERE / "IV_PV_Graphs"

DATASETS = [  # (label used in file names, display name, markdown file)
    ("Oct18", "18 October 2026", "PV_18_Oct_Filtered_Separate_Sample_Tables.md"),
    ("Nov01", "1 November 2026", "PV_01_November_Filtered_Separate_Sample_Tables.md"),
]

N_CELLS = 36               # cells in series (only used for starting guesses)
PMP_TOLERANCE = 2.0        # % between model Pmp and highest measured P before a note
ISC_TOLERANCE = 3.0        # % between model Isc and instrument Isc before a note
SHAPE_MISFIT = 0.01        # average misfit (fraction of full scale) before a note
OUTLIER_Z = 3.5            # robust z-score above which a point is left out
MAX_LEFT_OUT = 0.10        # never leave out more than 10 % of a sample's points
MIN_SCATTER = 0.005        # a point must be > 3.5 x 0.5 % of full scale off to be left out
ISC_EXTRAP_LIMIT = 0.05    # sweep ending above 5 % of Voc counts as a short sweep
ANCHOR_WEIGHT = 3.0        # weight of the instrument Isc point at V = 0
ANCHOR_WEIGHT_SHORT = 5.0  # ... for short sweeps (no readings near 0 V)
MAKE_QA_SHEETS = True      # extra check images with the points shown (not the graphs)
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
# ----------------------------------------------------------------------------
# Five-parameter single-diode model (methods paper, Eq. 3)
#   I = Iph - I0 [exp((V + I Rs)/a) - 1] - (V + I Rs)/Rsh,   a = n Ns Vt
# Explicit forms via the Lambert W function, written with the Wright omega
# function  w(x) = W(exp(x))  so that nothing overflows.
# ----------------------------------------------------------------------------
def sdm_current(V, Iph, I0, Rs, Rsh, a):
    """I(V) of the single-diode model."""
    x = (np.log(Rs * I0 * Rsh / (a * (Rs + Rsh)))
         + Rsh * (Rs * (Iph + I0) + V) / (a * (Rs + Rsh)))
    return (Rsh * (Iph + I0) - V) / (Rs + Rsh) - (a / Rs) * np.real(wrightomega(x))


def sdm_voltage(I, Iph, I0, Rs, Rsh, a):
    """V(I) of the single-diode model."""
    x = np.log(I0 * Rsh / a) + Rsh * (Iph + I0 - I) / a
    return Rsh * (Iph + I0 - I) - I * Rs - a * np.real(wrightomega(x))


def _unpack(p):
    Iph, lI0, lRs, lRsh, la = p
    return Iph, 10 ** lI0, 10 ** lRs, 10 ** lRsh, 10 ** la


def _residuals(p, V, I, isc_n, voc_n, anchor):
    Iph, I0, Rs, Rsh, a = _unpack(p)
    rI = (I - sdm_current(V, Iph, I0, Rs, Rsh, a)) / isc_n     # good in the flat part
    rV = (V - sdm_voltage(I, Iph, I0, Rs, Rsh, a)) / voc_n     # good in the steep part
    r = [rI, rV]
    if anchor is not None:                                    # instrument Isc at V = 0
        value, weight = anchor
        r.append([weight * (value - sdm_current(0.0, Iph, I0, Rs, Rsh, a)) / isc_n])
    r = np.concatenate([np.atleast_1d(x) for x in r])
    return np.where(np.isfinite(r), r, 10.0)


def _point_misfit(p, V, I, isc_n, voc_n):
    """How far each point is from the curve (scaled 0-1 in both directions)."""
    Iph, I0, Rs, Rsh, a = _unpack(p)
    rI = np.abs(I - sdm_current(V, Iph, I0, Rs, Rsh, a)) / isc_n
    rV = np.abs(V - sdm_voltage(I, Iph, I0, Rs, Rsh, a)) / voc_n
    return np.minimum(rI, rV)


def fit_single_diode(V, I, anchor):
    """Multi-start robust least-squares fit; returns (params, keep mask, rms misfit)."""
    isc_n = max(I.max(), 1e-6)
    voc_n = V.max()
    low = V < 0.3 * voc_n
    if low.sum() >= 3:
        slope = np.polyfit(V[low], I[low], 1)[0]
        iph0 = float(I[low][np.argmin(V[low])])
    else:
        slope, iph0 = -isc_n / voc_n * 0.05, float(anchor[0] if anchor else isc_n)
    rsh0 = float(np.clip(-1.0 / slope if slope < 0 else 100 * voc_n / isc_n,
                         0.5 * voc_n / isc_n, 1e5))

    lo = np.array([0.5 * isc_n, -30.0, -4.0, np.log10(0.05 * voc_n / isc_n), np.log10(0.2)])
    hi = np.array([1.6 * isc_n, np.log10(isc_n), np.log10(5 * voc_n / isc_n), 6.0, np.log10(40.0)])

    starts = []
    for n in (1.0, 1.5, 2.0, 3.0, 5.0):
        a0 = n * N_CELLS * 0.0257
        i00 = iph0 / np.expm1(min(voc_n / a0, 600))
        for rs0 in (0.1, 0.5, 1.0, 3.0, 10.0):
            rs0 = min(rs0, 0.5 * voc_n / isc_n)
            p0 = np.array([iph0, np.log10(max(i00, 1e-29)), np.log10(rs0),
                           np.log10(rsh0), np.log10(a0)])
            starts.append(np.clip(p0, lo + 1e-9, hi - 1e-9))

    def solve(Vf, If):
        best = None
        for p0 in starts:
            try:
                sol = least_squares(_residuals, p0, bounds=(lo, hi), loss="soft_l1",
                                    f_scale=0.01, args=(Vf, If, isc_n, voc_n, anchor),
                                    max_nfev=400)
            except (ValueError, FloatingPointError):
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        return best

    keep = np.ones(len(V), bool)
    sol = solve(V, I)
    d = _point_misfit(sol.x, V, I, isc_n, voc_n)
    scale = max(1.4826 * np.median(d), MIN_SCATTER)
    cand = np.where(d > OUTLIER_Z * scale)[0]
    if len(cand):
        worst = cand[np.argsort(d[cand])[::-1][:int(MAX_LEFT_OUT * len(V))]]
        keep[worst] = False
        sol = solve(V[keep], I[keep])
    d = _point_misfit(sol.x, V[keep], I[keep], isc_n, voc_n)
    at_bound = np.any(np.isclose(sol.x[1:], lo[1:], atol=1e-3) |
                      np.isclose(sol.x[1:], hi[1:], atol=1e-3))
    return sol.x, keep, float(np.sqrt(np.mean(d ** 2))), bool(at_bound)


def self_check():
    """The explicit I(V) and V(I) must satisfy the implicit equation."""
    Iph, I0, Rs, Rsh, a = 3.0, 1e-8, 0.4, 300.0, 1.6
    V = np.linspace(0, 22, 200)
    I = sdm_current(V, Iph, I0, Rs, Rsh, a)
    implicit = Iph - I0 * np.expm1((V + I * Rs) / a) - (V + I * Rs) / Rsh - I
    V_back = sdm_voltage(I, Iph, I0, Rs, Rsh, a)
    assert np.max(np.abs(implicit)) < 1e-8, np.max(np.abs(implicit))
    assert np.max(np.abs(V_back - V)) < 1e-6, np.max(np.abs(V_back - V))


def analyse(sample):
    V, I = sample["V"], sample["I"]
    pmax_points = float(np.max(V * I))              # from the filtered input data
    short_sweep = V.min() > ISC_EXTRAP_LIMIT * V.max()
    anchor = (sample["isc_inst"], ANCHOR_WEIGHT_SHORT if short_sweep else ANCHOR_WEIGHT)

    p, keep, rms, at_bound = fit_single_diode(V, I, anchor)
    Iph, I0, Rs, Rsh, a = _unpack(p)

    voc = float(sdm_voltage(0.0, Iph, I0, Rs, Rsh, a))
    Vc = np.linspace(0.0, voc, 6000)
    Ic = np.clip(sdm_current(Vc, Iph, I0, Rs, Rsh, a), 0.0, None)
    Ic[-1] = 0.0
    Pc = Vc * Ic
    k = int(np.argmax(Pc))
    r = dict(Vc=Vc, Ic=Ic, Pc=Pc, voc=voc, isc=float(Ic[0]), vmp=float(Vc[k]),
             imp=float(Ic[k]), pmp=float(Pc[k]), Iph=Iph, I0=I0, Rs=Rs, Rsh=Rsh, a=a,
             rms=rms, keep=keep)
    r["ff"] = r["pmp"] / (r["voc"] * r["isc"])
    r["gap"] = 100 * (r["pmp"] - pmax_points) / pmax_points
    r["V_used"], r["I_used"] = V[keep], I[keep]
    r["removed"] = int((~keep).sum())
    r["pmax_points"] = pmax_points
    r["smooth_ok"] = check_smooth(Vc, Ic, Pc)
    pmax_kept = float(np.max(V[keep] * I[keep]))
    r["gap_kept"] = 100 * (r["pmp"] - pmax_kept) / pmax_kept
    n_ideality = a / (N_CELLS * 0.02569)
    r["params_reliable"] = (not at_bound) and n_ideality >= 1.0
    r["isc_source"] = ("model curve, pinned to the instrument Isc (sweep ended at "
                       f"{V.min():.1f}\u00a0V)" if short_sweep
                       else "model curve at 0\u00a0V (fit anchored to the instrument Isc)")
    r["fit_name"] = "five-parameter single-diode model (methods paper, Eq.\u00a03)"

    notes = []
    if abs(r["gap"]) > PMP_TOLERANCE:
        why = ("steps/sharp knee in the data that a single smooth bend cannot follow"
               if abs(r["gap_kept"]) > PMP_TOLERANCE else "mainly off-sequence readings left out")
        notes.append(f"Pmp {r['gap']:+.1f}% vs highest measured P, "
                     f"{r['gap_kept']:+.1f}% vs highest reading kept ({why})")
    if rms > SHAPE_MISFIT:
        notes.append("the measured curve has steps/shoulders that a smooth I–V curve "
                     f"cannot follow (average misfit {100 * rms:.1f}%)")
    d_isc = 100 * (r["isc"] - sample["isc_inst"]) / sample["isc_inst"]
    if abs(d_isc) > ISC_TOLERANCE:
        notes.append(f"model Isc is {d_isc:+.1f}% vs instrument Isc")
    if V.min() > 0.5 * V.max():
        notes.append("the sweep covers only the top of the curve, so FF is not meaningful")
    if abs(r["voc"] - sample["voc_inst"]) > 0.03 * sample["voc_inst"]:
        notes.append(f"Voc differs from instrument by {r['voc'] - sample['voc_inst']:+.2f} V")
    r["warnings"] = notes
    return r


def check_smooth(Vc, Ic, Pc):
    """True if the current curve bends one way only and power has a single peak."""
    d2 = np.diff(Ic, 2)
    one_bend = np.all(d2 <= 1e-9 * max(Ic.max(), 1e-9))
    dP = np.sign(np.diff(Pc))
    dP = dP[dP != 0]
    one_peak = np.count_nonzero(np.diff(dP)) == 1
    return bool(one_bend and one_peak)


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
        f"Instrument readings: Voc\u00a0=\u00a0{smp['voc_inst']:.2f}\u00a0V, "
        f"Isc\u00a0=\u00a0{smp['isc_inst']:.3f}\u00a0A.   Isc on the graph: {r['isc_source']}.",
        f"Smooth curve: {r['fit_name']}.",
        f"{len(r['I_used'])} of {len(smp['I'])} filtered points used "
        f"({r['removed']} off-sequence points left out).   FF\u00a0=\u00a0Pmp\u00a0/\u00a0(Voc\u00a0×\u00a0Isc).",
    ]
    if r["warnings"]:
        lines.append("Note: " + "; ".join(r["warnings"]) + ".")
    note = "\n".join(textwrap.fill(t, 115, break_long_words=False) for t in lines)
    fig.text(0.5, 0.085, note, ha="center", va="top", fontsize=8, color=C_INK2, linespacing=1.6)
    return fig


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    self_check()                       # model equations verified before any fitting
    OUT_DIR.mkdir(exist_ok=True)
    rows, warnings, not_smooth = [], [], []
    for tag, ds_name, fname in DATASETS:
        data = load_dataset(DATA_DIR / fname)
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
                            facecolor="white", bbox_inches="tight", pad_inches=0.2)
                plt.close(fig)

            if r["warnings"]:
                warnings.append(f"{tag} S{s}: " + "; ".join(r["warnings"]))
            if not r["smooth_ok"]:
                not_smooth.append(f"{tag} S{s}")
            print(f"  S{s:>2}: Voc={r['voc']:6.2f}  Isc={r['isc']:.3f}  Vmp={r['vmp']:6.2f}  "
                  f"Imp={r['imp']:.3f}  Pmp={r['pmp']:6.2f}  FF={r['ff']:.3f}  "
                  f"Rs={r['Rs']:6.2f}  misfit={100 * r['rms']:.2f}%  left out={r['removed']:2d}  "
                  f"Pmp vs data {r['gap']:+.1f}%  smooth={'yes' if r['smooth_ok'] else 'NO'}",
                  flush=True)
            rows.append([tag, s, smp["datetime"], f"{r['isc']:.4f}", f"{r['voc']:.3f}",
                         f"{r['imp']:.4f}", f"{r['vmp']:.3f}", f"{r['pmp']:.3f}", f"{r['ff']:.4f}",
                         smp["isc_inst"], smp["voc_inst"],
                         f"{r['Iph']:.5f}", f"{r['I0']:.4e}", f"{r['Rs']:.4f}", f"{r['Rsh']:.2f}",
                         f"{r['a']:.4f}", "yes" if r["params_reliable"] else "no (at fitting limit or n < 1)",
                         f"{100 * r['rms']:.2f}", f"{r['gap']:+.2f}", f"{r['gap_kept']:+.2f}",
                         len(smp["I"]), len(r["I_used"]), r["removed"],
                         "; ".join(r["warnings"]).replace("\u00a0", " ")])

    with open(OUT_DIR / "IV_PV_parameters.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Sample", "Date & time", "Isc (A)", "Voc (V)", "Imp (A)",
                    "Vmp (V)", "Pmp (W)", "FF", "Instrument Isc (A)", "Instrument Voc (V)",
                    "Iph (A)", "I0 (A)", "Rs (ohm)", "Rsh (ohm)", "a = n*Ns*Vt (V)",
                    "Model parameters physically reliable",
                    "Average misfit (%)", "Pmp vs highest measured P (%)",
                    "Pmp vs highest kept reading (%)",
                    "Filtered points", "Points used", "Points left out", "Notes"])
        w.writerows(rows)

    print(f"\nSaved {len(rows)} graphs and IV_PV_parameters.csv to {OUT_DIR}")
    print("Smoothness check (one bend, one power peak): "
          + ("passed for every sample" if not not_smooth else "FAILED for " + ", ".join(not_smooth)))
    if warnings:
        print("\nWorth a look:\n  " + "\n  ".join(w.replace("\u00a0", " ") for w in warnings))


if __name__ == "__main__":
    main()
