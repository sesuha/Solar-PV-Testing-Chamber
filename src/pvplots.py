"""Phase 6: publication-quality figures (IEEE/Elsevier single column 3.5 in, 8 pt serif)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

S_STYLE = {1: dict(color="#257de0", ls="-", mk="o"), 2: dict(color="#f47230", ls="--", mk="s")}
INK, MUTED, BAD = "#222222", "#777777", "#c0392b"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8, "axes.labelsize": 8,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "legend.fontsize": 7, "legend.frameon": False,
    "lines.linewidth": 1.4, "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})

FORMATS = ("pdf", "png")


def _save(fig, path, formats=FORMATS):
    for ext in formats:
        fig.savefig(f"{path}.{ext}")
    plt.close(fig)


def _points(ax, V, I, st, sty, y="I", show=True):
    if not show:
        return
    Y = I if y == "I" else V * I
    u, e, s = st == "used", st == "excluded", st == "spike"
    ax.plot(V[u], Y[u], sty["mk"], ms=2.2, mfc="none", mec=sty["color"], mew=0.5, alpha=0.6, ls="none")
    if e.any():
        ax.plot(V[e], Y[e], "o", ms=3, mfc="none", mec=MUTED, mew=0.6, ls="none")
    if s.any():
        ax.plot(V[s], Y[s], "x", ms=3, color=MUTED, mew=0.6, ls="none")


# ---------------------------------------------------------------- Fig. D (panel overlay)
def fig_panel_overlay(pair, path, show_raw=True):
    """pair = [(V, I, curve_or_None, metrics_or_None, status) for S1, S2]."""
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for k, (V, I, c, m, st) in enumerate(pair, start=1):
        sty = S_STYLE[k]
        _points(ax, V, I, st, sty, show=show_raw)
        if c is None:
            ax.plot([], [], color=sty["color"], ls=sty["ls"], label=f"Sweep S{k}: INVALID (raw points only)")
            continue
        ax.plot(c["Vs"], c["Is"], color=sty["color"], ls=sty["ls"], label=f"Sweep S{k}: $P_{{max}}$ = {m['Pmax']:.2f} W")
        ax.plot(m["Vmp"], m["Imp"], sty["mk"], ms=5, color=sty["color"], mec=INK, mew=0.6)
    ms = [p[3] for p in pair]
    if all(x is not None for x in ms):
        p1, p2 = ms[0]["Pmax"], ms[1]["Pmax"]
        title = f"$\\Delta P_{{max}}$(S2–S1) = {100 * (p2 - p1) / ((p1 + p2) / 2):+.2f} %"
    else:
        title = r"$\Delta P_{max}$(S2–S1) = n/a (invalid sweep)"
    ax.legend(loc="lower left", title=title, title_fontsize=7)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Voltage, $V$ (V)")
    ax.set_ylabel("Current, $I$ (A)")
    _save(fig, path)


# ---------------------------------------------------------------- Fig. E (Pmax summary)
def fig_summary_pmax(rows, path, tag):
    """Dot plot of Pmax per panel, S1/S2 side by side, +/- u(Pmax) (k = 1). Invalid sweeps hollow
    at their raw max P."""
    panels = sorted({r["panel"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.16, 2.8))
    for r in rows:
        k = r["pos"]
        sty = S_STYLE[k]
        x = r["panel"] + (-0.15 if k == 1 else 0.15)
        if r["qc"] == "invalid":
            ax.plot(x, r["Pmax_raw"], sty["mk"], ms=4.5, mfc="white", mec=sty["color"], mew=0.9)
        else:
            ax.errorbar(x, r["Pmax"], yerr=r["u_Pmax"], fmt=sty["mk"], ms=4, color=sty["color"],
                        mec=INK, mew=0.4, elinewidth=0.8, capsize=2)
    hs = [Line2D([], [], ls="none", marker=S_STYLE[k]["mk"], ms=4, color=S_STYLE[k]["color"], mec=INK, mew=0.4,
                 label=f"S{k}") for k in (1, 2)]
    hs.append(Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=MUTED, label="Invalid (raw max P)"))
    ax.legend(handles=hs, loc="upper left", ncol=3)
    ax.set_xticks(panels)
    ax.set_xticklabels([f"P{p}" for p in panels])
    ax.set_xlim(min(panels) - 0.6, max(panels) + 0.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("$P_{max}$ (W)")
    ax.set_xlabel(f"Panel ({tag}); error bars: ±u($P_{{max}}$), k = 1")
    _save(fig, path)


# ---------------------------------------------------------------- Fig. F (contact sheet)
def fig_contact_sheet(panels, path, ncols=5):
    """QA only. panels = [(label, [(V, I, c_or_None), (V, I, c_or_None)], shape)]."""
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 1.8))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[n:]:
        ax.axis("off")
    for ax, (label, sweeps, shape) in zip(axs, panels):
        for k, (V, I, c) in enumerate(sweeps, start=1):
            sty = S_STYLE[k]
            ax.plot(V, I, sty["mk"], ms=1.2, mfc="none", mec=sty["color"], mew=0.3, alpha=0.5, ls="none")
            if c is not None:
                ax.plot(c["Vs"], c["Is"], color=sty["color"], ls=sty["ls"], lw=1.0)
            else:
                ax.text(0.04, 0.08 + 0.12 * (k - 1), f"S{k} INVALID", transform=ax.transAxes, color=BAD, fontsize=6)
        ax.set_title(f"{label} ({shape})", fontsize=7)
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    _save(fig, path)


def open_multipage(path):
    return PdfPages(path)
