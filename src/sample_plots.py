"""Per-sample figures in the user's requested styles.

1. fig_sample_iv_pv  - "Sample N Smooth Combined I-V and P-V Curves" (reference image 1): smooth I-V
   (left axis, blue) and P-V (right axis, orange), all measured points, red Pmax diamond with a
   callout box, info box with the PROVA-reported Voc/Isc and the point count, legend lower left.
2. fig_rs_slope / fig_rsh_slope - the slope-method construction (reference sketch, image 2):
   Rs  = -dV/dI at V ~ Voc: tangent at Voc meets the I = Imp line at V1;  dV = Voc - V1;  Rs = dV/Imp
   Rsh = -dV/dI at I ~ Isc: tangent at Isc meets the V = Vmp line at I1;  dI = Isc - I1;  Rsh = Vmp/dI
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
import numpy as np
from matplotlib.lines import Line2D

from src.pvcore import slope_construction

BLUE, ORANGE, RED, GREY, INK = "#1f77b4", "#ff7f0e", "#dc143c", "#808080", "#111111"
STYLE = {                                   # matplotlib defaults as in the reference image
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 11, "axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10, "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
}
FIGSIZE = (10, 6.05)
BOX = dict(boxstyle="round,pad=0.35", fc="white", ec=GREY, lw=1.0)


def _save(fig, path, dpi, formats=("pdf", "png")):
    if path:
        for ext in formats:
            fig.savefig(f"{path}.{ext}", dpi=dpi)
    plt.close(fig)


def _frame(ax, ax2, xmax, imax, pmax):
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, imax)
    ax2.set_ylim(0, pmax)
    ax.grid(True, ls="--", color=GREY, alpha=0.35, lw=0.8)
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Current (A)", color=BLUE)
    ax2.set_ylabel("Power (W)", color=ORANGE)
    ax.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=ORANGE)


def _clear_box(fig, ax, ax2, box, series, pad_px=8, tries=4):
    """Keep the reference layout, but if any curve, point or the Pmax marker would sit under the
    info box, raise both y-limits (together, so the two axes stay aligned) just enough to clear it."""
    for _ in range(tries):
        fig.canvas.draw()
        bb = box.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
        a = ax.get_window_extent()
        top = -np.inf
        for axx, x, y in series:
            xy = axx.transData.transform(np.column_stack([x, y]))
            inside = (xy[:, 0] >= bb.x0 - pad_px) & (xy[:, 0] <= bb.x1 + pad_px)
            if inside.any():
                top = max(top, xy[inside, 1].max())
        if top <= bb.y0 - pad_px:
            return
        f = (top - a.y0) / (bb.y0 - pad_px - a.y0)            # > 1: how much the data must shrink
        for axx in (ax, ax2):
            lo, hi = axx.get_ylim()
            axx.set_ylim(lo, hi * f * 1.01)


CALLOUT_OFFSETS = [(-150, -45), (-150, -95), (-260, -45), (-260, -110), (-150, -160), (-330, -160),
                   (40, -160), (-150, 40), (-330, 20)]     # first = the reference image's position


PMP_OFFSETS = [(-60, -125), (-110, -70), (-160, -40), (-130, 45), (70, 55), (-60, 60)]
LEGEND_LOCS = ["lower left", "center left", "lower center", "center", "upper left", "lower right"]


def _extent(artist, r):
    """Display bbox of a text (its box if it has one) or a legend."""
    patch = artist.get_bbox_patch() if hasattr(artist, "get_bbox_patch") else None
    return (patch or artist).get_window_extent(r)


def _score(bb, a, pts, blocks):
    inside = a.x0 <= bb.x0 and bb.x1 <= a.x1 and a.y0 <= bb.y0 and bb.y1 <= a.y1
    hit = int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
    clash = any(bb.overlaps(b) for b in blocks)
    return not inside, clash, hit


def _points(series):
    return np.vstack([axx.transData.transform(np.column_stack([x, y])) for axx, x, y in series])


def _place_callout(fig, ax, ann, series, avoid, offsets=CALLOUT_OFFSETS):
    """Keep an annotation at its first (reference) offset unless it would cover curve/data points
    or other labels or leave the axes; otherwise use the candidate offset that is clear (or the
    least bad)."""
    r = fig.canvas.get_renderer()
    a = ax.get_window_extent()
    pts = _points(series)
    best = None
    for k, off in enumerate(offsets):
        ann.xyann = off
        fig.canvas.draw()
        s = _score(_extent(ann, r), a, pts, [_extent(b, r) for b in avoid])
        if best is None or s + (k,) < best[0]:
            best = (s + (k,), off)
        if s == (False, False, 0):
            break
    ann.xyann = best[1]


def _place_legend(fig, ax, ax2, handles, series, avoid):
    """Legend at lower left (as in the references) unless it would hide curves or labels there."""
    r = fig.canvas.get_renderer()
    a = ax.get_window_extent()
    pts = _points(series)
    best = None
    for k, loc in enumerate(LEGEND_LOCS):
        leg = ax2.legend(handles=handles, loc=loc, frameon=True, framealpha=0.95, edgecolor="#cccccc")
        fig.canvas.draw()
        out, clash, hit = _score(leg.get_window_extent(r), a, pts, [_extent(b, r) for b in avoid])
        s = (out, clash, hit > 0.15 * len(pts), hit)       # hiding a little of a curve is fine (as in
        if best is None or s + (k,) < best[0]:              # the references); hiding a label is not
            best = (s + (k,), loc)
        if not (out or clash) and hit <= 0.15 * len(pts):
            break
    leg = ax2.legend(handles=handles, loc=best[1], frameon=True, framealpha=0.95, edgecolor="#cccccc")
    leg.set_zorder(12)
    return leg


def _limits(V, I, m=None, voc_hdr=None, isc_hdr=None):
    vmax = max(np.nanmax(V), voc_hdr or 0, m["Voc"] if m else 0)
    imax = max(np.nanmax(I), m["Isc"] if m else 0)
    pmax = max(np.nanmax(V * I), m["Pmax"] if m else 0)
    return 1.05 * vmax, 1.077 * imax, 1.15 * pmax


# ---------------------------------------------------------------- 1. combined I-V / P-V (image 1)
def fig_sample_iv_pv(V, I, meta, path, dpi=600, c=None, m=None, show_eps=True, sdm=None, invalid_reason=None, pdf=None):
    """meta: file, panel, pos, sample, voc_hdr, isc_hdr. c/m = smooth curve and metrics (None if invalid)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax2 = ax.twinx()
        P = V * I
        handles = []
        if c is not None:
            handles += ax.plot(c["Vs"], c["Is"], color=BLUE, lw=3, label="Smooth I–V curve", zorder=3)
            handles += ax2.plot(c["Vs"], c["Ps"], color=ORANGE, lw=3, label="Smooth P–V curve", zorder=3)
        handles += ax.plot(V, I, "o", ms=5, mfc="none", mec=BLUE, mew=1.0, ls="none", label="Measured I–V points", zorder=4)
        handles += ax2.plot(V, P, "x", ms=5.5, color=ORANGE, mew=1.0, alpha=0.75, ls="none",
                            label="Measured P–V points", zorder=4)
        if sdm is not None and sdm.get("valid") and m is not None:
            from src.pvcore import i_from_v
            vv = np.linspace(0, m["Voc"], 400)
            ii = i_from_v(vv, sdm["Iph"], sdm["I0"], sdm["Rs"], sdm["Rsh"], sdm["a"])
            k = ii >= 0
            handles += ax.plot(vv[k], ii[k], ls=(0, (4, 3)), lw=1.2, color=INK, label="Single-diode model", zorder=3)
        xmax, imax, pmax = _limits(V, I, m, meta["voc_hdr"])
        _frame(ax, ax2, xmax, imax, pmax)
        if m is not None:
            handles += ax2.plot(m["Vmp"], m["Pmax"], "D", ms=9, color=RED, ls="none", label="Smooth Pmax", zorder=10)
            callout = ax2.annotate(f"Smooth Pmax = {m['Pmax']:.2f} W\nVmp = {m['Vmp']:.2f} V\nImp = {m['Imp']:.3f} A",
                         xy=(m["Vmp"], m["Pmax"]), xytext=(-150, -45), textcoords="offset points", ha="left", va="top",
                         fontsize=9.5, bbox=BOX, zorder=11,
                         arrowprops=dict(arrowstyle="-", color=GREY, lw=1.0, shrinkA=0, shrinkB=4))
        first = (f"Smooth fit based on Sample {meta['sample']} raw data" if c is not None else
                 f"Sample {meta['sample']} raw data only – no smooth fit")
        lines = [first, f"{meta['file']} · Panel {meta['panel']} · Sweep S{meta['pos']}",
                 f"Reported Voc = {meta['voc_hdr']:.2f} V", f"Reported Isc = {meta['isc_hdr']:.3f} A",
                 f"Measured points = {len(V)}"]
        if m is not None and show_eps:
            lines.append("Pmax error = n/a (ref. not bracketed)" if not m["ref_bracketed"]
                         else f"Pmax error = {m['err_Pmax_pct']:+.2f} %")
        if invalid_reason:                       # invalid sweep: the note goes inside the box, in red
            import textwrap
            lines += ["INVALID – re-measure"] + [textwrap.fill(s, 48) for s in invalid_reason.split("; ")]
        box = ax2.text(0.985, 0.975, "\n".join(lines), transform=ax2.transAxes, ha="right", va="top", fontsize=9,
                       bbox=BOX, zorder=11, linespacing=1.3, color=RED if invalid_reason else "black")
        ax.set_title(f"Sample {meta['sample']} Smooth Combined I–V and P–V Curves")
        leg = ax2.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
        leg.set_zorder(12)
        fig.tight_layout()
        series = [(ax, V, I), (ax2, V, P)]
        if c is not None:
            series += [(ax, c["Vs"], c["Is"]), (ax2, c["Vs"], c["Ps"])]
        if m is not None:
            series.append((ax2, np.array([m["Vmp"]]), np.array([m["Pmax"]])))
        _clear_box(fig, ax, ax2, box, series)
        if m is not None:
            _place_callout(fig, ax, callout, series, [box, leg])
        if pdf is not None:
            pdf.savefig(fig)
        _save(fig, path, dpi)


# ---------------------------------------------------------------- 2. slope-method construction (image 2)
def _construction_base(c, m, meta, title):
    """Shared part of the sketch: smooth I-V (left axis), smooth P-V (right axis) scaled so its peak
    sits on the Imp line, Imp line, MPP dot labelled Pmp, dotted Vmp line, Isc / Imp labels."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax2 = ax.twinx()
    itop = 1.30 * m["Isc"]
    ax.plot(c["Vs"], c["Is"], color=BLUE, lw=2.6, label="Smooth I–V curve", zorder=3)
    ax2.plot(c["Vs"], c["Ps"], color=ORANGE, lw=2.6, label="Smooth P–V curve", zorder=3)
    xmax = 1.08 * max(m["Voc"], meta["voc_hdr"])
    _frame(ax, ax2, xmax, itop, m["Pmax"] * itop / m["Imp"])      # P peak lands on the Imp line
    ax.axhline(m["Imp"], color=INK, lw=1.2, zorder=2)
    ax.plot([m["Vmp"]] * 2, [0, m["Imp"]], ls=":", color=INK, lw=1.3, zorder=2)
    ax.plot(m["Vmp"], m["Imp"], "o", ms=9, color=INK, zorder=8)
    pmp = ax.annotate(f"Pmp = {m['Pmax']:.2f} W", xy=(m["Vmp"], m["Imp"]), xytext=PMP_OFFSETS[0],
                      textcoords="offset points", fontsize=11, ha="center", va="top", zorder=9,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                      arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkB=6))
    labels = [ax.annotate(f"Isc = {m['Isc']:.3f} A", (0, m["Isc"]), xytext=(6, 5), textcoords="offset points", fontsize=11),
              ax.annotate(f"Imp = {m['Imp']:.3f} A", (0, m["Imp"]), xytext=(6, -15), textcoords="offset points", fontsize=11)]
    xlab = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    labels.append(ax.text(m["Vmp"], 0.015, "Vmp ", transform=xlab, ha="right", va="bottom", fontsize=11))
    ax.set_title(title)
    hs = [Line2D([], [], color=BLUE, lw=2.6, label="Smooth I–V curve"),
          Line2D([], [], color=ORANGE, lw=2.6, label="Smooth P–V curve (peak scaled to Imp)"),
          Line2D([], [], color=INK, lw=1.4, label="Tangent (slope method)"),
          Line2D([], [], ls="none", marker="o", ms=8, color=INK, label="MPP (Vmp, Imp)")]
    series = [(ax, c["Vs"], c["Is"]), (ax2, c["Vs"], c["Ps"])]
    return fig, ax, ax2, xlab, hs, pmp, labels, series


def _finish_construction(fig, ax, ax2, hs, pmp, labels, series, info):
    """Place the Pmp label and the legend where they hide no curve or label, then lay out."""
    fig.tight_layout()
    _place_callout(fig, ax, pmp, series, [info] + labels, PMP_OFFSETS)
    _place_legend(fig, ax, ax2, hs, series, [info, pmp] + labels)


def fig_rs_slope(c, m, sl, meta, path, dpi=600):
    k = slope_construction(m, sl)
    with plt.rc_context(STYLE):
        fig, ax, ax2, xlab, hs, pmp, labels, series = _construction_base(
            c, m, meta, f"Sample {meta['sample']} Series Resistance – Slope Method at Voc")
        rs, voc, imp, v1 = sl["Rs_slope"], m["Voc"], m["Imp"], k["V1"]
        ii = np.linspace(0, 1.22 * imp, 50)
        ax.plot(voc - rs * ii, ii, color=INK, lw=1.6, zorder=4)                     # tangent at Voc
        ax.plot([v1, v1], [0, imp], color=INK, lw=1.3, zorder=4)                    # V1
        ax.plot(v1, imp, "o", ms=5, mfc="white", mec=INK, zorder=8)
        labels.append(ax.text(v1, 0.015, " V1", transform=xlab, ha="left", va="bottom", fontsize=11))
        ax.plot(voc, 0, "o", ms=6, color=INK, zorder=8, clip_on=False)
        labels.append(ax.text(voc, 0.015, " Voc", transform=xlab, ha="left", va="bottom", fontsize=11))
        # dV bracket under the axis, as in the sketch
        y0, y1 = -0.085, -0.115
        ax.plot([v1, v1, voc, voc], [y0, y1, y1, y0], transform=xlab, color=INK, lw=1.2, clip_on=False)
        ax.text((v1 + voc) / 2, y1 - 0.01, "ΔV", transform=xlab, ha="center", va="top", fontsize=12, clip_on=False)
        ax.xaxis.labelpad = 34
        series.append((ax, voc - rs * ii, ii))
        info = ax.text(0.5, 0.975, "Series resistance from the slope at Voc\n"
                f"Rs = −dV/dI |V≈Voc = ΔV / Imp\n"
                f"ΔV = Voc − V1 = {voc:.2f} − {v1:.2f} = {k['dV']:.3f} V\n"
                f"Rs = {k['dV']:.3f} V / {imp:.3f} A = {rs:.3f} Ω",
                transform=ax.transAxes, ha="center", va="top", fontsize=10.5, bbox=BOX, zorder=11, linespacing=1.4)
        _finish_construction(fig, ax, ax2, hs, pmp, labels, series, info)
        _save(fig, path, dpi)


def fig_rsh_slope(c, m, sl, meta, path, dpi=600):
    k = slope_construction(m, sl)
    with plt.rc_context(STYLE):
        fig, ax, ax2, xlab, hs, pmp, labels, series = _construction_base(
            c, m, meta, f"Sample {meta['sample']} Shunt Resistance – Slope Method at Isc")
        rsh, isc, vmp, i1 = sl["Rsh_slope"], m["Isc"], m["Vmp"], k["I1"]
        flat = not np.isfinite(rsh)
        vv = np.linspace(0, 1.18 * vmp, 50)
        ax.plot(vv, np.full_like(vv, isc) if flat else isc - vv / rsh, color=INK, lw=1.6, zorder=4)   # tangent at Isc
        ax.plot([vmp, vmp], [m["Imp"], i1], color=INK, lw=1.3, zorder=4)             # V = Vmp up to the tangent
        ax.plot([0, vmp], [i1, i1], color=INK, lw=1.3, ls="--", zorder=4)            # I1
        ax.plot(vmp, i1, "o", ms=5, mfc="white", mec=INK, zorder=8)
        ax.plot(0, isc, "o", ms=6, color=INK, zorder=8, clip_on=False)
        labels.append(ax.annotate("I1", (vmp, i1), xytext=(-16, -16) if i1 >= 0 else (-34, 6),
                                  textcoords="offset points", fontsize=11))
        # dI = Isc - I1 at V = Vmp: Isc level carried across, double arrow between it and I1
        ax.plot([0, 1.12 * vmp], [isc, isc], ls=":", color=INK, lw=1.2, zorder=4)
        xa = vmp + 0.06 * m["Voc"]
        if not flat:
            ax.annotate("", (xa, isc), (xa, i1), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.2,
                                                                 shrinkA=0, shrinkB=0, mutation_scale=9))
        labels.append(ax.text(xa + 0.012 * m["Voc"], (isc + i1) / 2, "ΔI", ha="left", va="center", fontsize=12))
        res = ("flat shunt segment: ΔI ≈ 0, Rsh > 1 MΩ" if flat else
               f"Rsh = {vmp:.2f} V / {k['dI']:.4f} A = {rsh:.1f} Ω")
        if i1 < 0:
            # very low Rsh: the tangent reaches I = 0 before Vmp, so I1 is negative. Extend both axes
            # below zero (zero stays aligned, P peak stays on the Imp line) so the whole construction shows.
            lo, hi = ax.get_ylim()
            k2 = ax2.get_ylim()[1] / hi
            ax.set_ylim(2.0 * i1, hi)
            ax2.set_ylim(2.0 * i1 * k2, hi * k2)
            ax.axhline(0, color=INK, lw=0.8, zorder=2)
            res += "\nI1 < 0: tangent reaches I = 0 before Vmp (very low Rsh)"
        series.append((ax, vv, np.full_like(vv, isc) if flat else isc - vv / rsh))
        info = ax.text(0.5, 0.975, "Shunt resistance from the slope at Isc\n"
                f"Rsh = −dV/dI |I≈Isc = Vmp / ΔI\n"
                f"ΔI = Isc − I1 = {isc:.3f} − ({i1:.3f}) = {k['dI']:.4f} A\n" + res if i1 < 0 else
                "Shunt resistance from the slope at Isc\n"
                f"Rsh = −dV/dI |I≈Isc = Vmp / ΔI\n"
                f"ΔI = Isc − I1 = {isc:.3f} − {i1:.3f} = {k['dI']:.4f} A\n" + res,
                transform=ax.transAxes, ha="center", va="top", fontsize=10.5, bbox=BOX, zorder=11, linespacing=1.4)
        _finish_construction(fig, ax, ax2, hs, pmp, labels, series, info)
        _save(fig, path, dpi)
