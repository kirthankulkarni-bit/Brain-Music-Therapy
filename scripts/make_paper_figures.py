"""
make_paper_figures.py - every figure in the paper, drawn from results/public/.

    fig1_rules       how each rule sets its threshold; what the in-sample rule does with no change
    fig2_ranking     midpoint latency against held-out delay; detection and operating curves
    fig3_settings    held-out delay of each window and smoothing, relative to the deployed setting
    fig4_muse_alpha  alpha power around the eyes-open cue on the Muse 2
    gagraphic        graphical abstract (660 x 295 px at final size)

Inputs: heldout_grid.json (heldout_grid.py), placebo_af.json (placebo_check.py), eegbci_af.json's
90-setting grid (estimator_grid.py), heroic_analyses.json (heroic_analyses.py), features_*.npz.

Usage: python scripts/make_paper_figures.py [--out docs/paper-figures]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import heldout_grid as hg  # noqa: E402

RES = os.path.join(_ROOT, "results", "public")
DEP, BEST, MID = "lbr 4/1/3", "lbr 1/0.5/2", "alpha 1/0.25/0.25"
TIE = "lbr 1/0.25/0.25"                    # ties with MID for fastest under the midpoint rule
# One accent (navy); everything else is black or grey, told apart by line style and marker.
NAVY, INK, GREY, LIGHT = "#1F3B66", "#000000", "#7A7A7A", "#D9D9D9"
C = {DEP: INK, BEST: NAVY, MID: GREY}
LS = {BEST: "-", DEP: (0, (5, 2)), MID: (0, (1.2, 1.4))}
MK = {BEST: "s", DEP: "^", MID: "D"}
WC = {1.0: "white", 2.0: "#A6A6A6", 4.0: "black"}              # marker fill by window length
WM = {1.0: "o", 2.0: "s", 4.0: "^"}


def style():
    """Journal style: Times to match the text, full axes box, inward ticks, thin lines, framed legends."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.1, "legend.frameon": True, "legend.fancybox": False,
        "legend.edgecolor": "black", "legend.framealpha": 1.0, "legend.borderpad": 0.35,
        "legend.handlelength": 2.0, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
        "patch.linewidth": 0.6, "hatch.linewidth": 0.5,
        "savefig.dpi": 600, "savefig.bbox": "standard", "pdf.fonttype": 42, "axes.grid": False})


def js(name):
    return json.load(open(os.path.join(RES, name)))


def nice(n):
    i, c = n.split()
    return ("log(β/α) " if i == "lbr" else "Alpha ") + c


def letter(ax, s, y=-0.29):
    """Panel label below the axes, as IEEE journals set it."""
    ax.text(0.5, y, f"({s})", transform=ax.transAxes, fontsize=9, ha="center", va="top")


def thin_frame(leg):
    leg.get_frame().set_linewidth(0.5)
    return leg


# ------------------------------------------------------------------------------------------ 1
def example_run(theta):
    """A no-change recording (eyes open for the full minute) on which the in-sample rule fires,
    deployed setting; the one whose peak is the median among the runs that fire."""
    z, meta, _ = hg.load("eegbci_af")
    rows = []
    for i, m in enumerate(meta):
        if not m["name"].endswith("rise") and m["timeline"][0][1] != "eyes_open":
            continue
        t = z[f"t_{i}_AF_4_1"].astype(float)
        y = -hg.smooth(z[f"r_{i}_AF_4_1"].astype(float), 1.0, 3.0)
        k = t < 59.9
        t, y = t[k], y[k]
        pre = t < 22
        if t.size < 55 or pre.sum() < 15:
            continue
        u = (y - y[pre].mean()) / y[pre].std(ddof=1)
        a = (t > 30) & (t < 52.5)
        if u[a].max() > theta and u[pre].max() < theta:
            rows.append((u[a].max(), m["name"], t, u))
    rows.sort(key=lambda r: r[0])
    return rows[len(rows) // 2], len(rows)


def fig1():
    P = js("placebo_af.json")
    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.1, 1.1], left=0.085, right=0.99, bottom=0.25,
                          top=0.97, wspace=0.32)
    ax = fig.add_subplot(gs[0])
    rows = [(2, "Midpoint", [(-30, 0, "white", "", "mean\nbefore"), (0, 30, "white", "", "mean\nafter")]),
            (1, "In-sample\n5%", [(-30, -8, LIGHT, "", "scale and\nthreshold")]),
            (0, "Held-out\n5%", [(-56, -30, LIGHT, "", "scale"), (-30, 0, "white", "", "false\nalarms"),
                                 (0, 30, "white", "", "detections")])]
    for y, name, spans in rows:
        for a, b, c, _, lab in spans:
            ax.add_patch(plt.Rectangle((a, y - 0.27), b - a, 0.54, fc=c, ec=INK, lw=0.6, zorder=2))
            ax.text((a + b) / 2, y, lab, ha="center", va="center", fontsize=8, linespacing=0.95, zorder=4)
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=3)
    ax.set_xlim(-60, 34)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xticks([-56, -30, 0, 30], ["−56", "−30", "0", "30"])
    ax.set_yticks([2, 1, 0], [r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Time from change (s)")
    letter(ax, "a", y=-0.235)

    ax = fig.add_subplot(gs[1])
    th = P[DEP]["theta"]
    (_, name, t, u), n = example_run(th)
    ax.axvspan(0, 22, color=LIGHT, lw=0)
    ax.axhline(th, color=INK, lw=0.8, ls=(0, (4, 2)))
    for v in (30, 52):
        ax.axvline(v, color=GREY, lw=0.6, ls=(0, (1, 1.5)))
    ax.plot(t, u, color=NAVY, lw=1.1)
    k = np.flatnonzero((t > 30) & (u > th))[0]
    ax.plot(t[k], u[k], "o", ms=5, mfc="white", mec=INK, mew=0.9, zorder=5)
    top = max(u.max(), th) * 1.42
    ax.set_ylim(min(u.min() * 1.15, -2.2), top)
    ax.set_xlim(0, 60)
    ax.text(11, top * 0.96, "scale and\nthreshold", ha="center", va="top", fontsize=8, linespacing=0.95)
    ax.text(41, top * 0.96, "test", ha="center", va="top", fontsize=8)
    ax.set_xlabel("Time, eyes open throughout (s)")
    ax.set_ylabel("Index (z)", labelpad=2)
    letter(ax, "b", y=-0.235)

    ax = fig.add_subplot(gs[2])
    ax.axhline(5, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.text(5.85, 5.6, "nominal 5%", ha="right", va="bottom", fontsize=8)
    for w in hg.WINDOWS:
        x, y = [], []
        for nme, o in P.items():
            q = nme.split()[1].split("/")
            if float(q[0]) == w:
                x.append(hg.budget(*map(float, q)))
                y.append(100 * o["fa_placebo"])
        ax.plot(x, y, WM[w], ms=3.6, mfc=WC[w], mec=INK, mew=0.5, ls="none", label=f"{w:g} s window")
    d = P[DEP]
    ax.annotate("deployed", (5.5, 100 * d["fa_placebo"]), xytext=(5.85, 22), ha="right", fontsize=8,
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=INK, lw=0.6,
                                shrinkA=0, shrinkB=3))
    ax.set_ylim(0, 70)
    ax.set_xlim(0.5, 6)
    ax.set_xlabel("Latency budget (s)")
    ax.set_ylabel("Actual false alarms (%)", labelpad=2)
    thin_frame(ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.4))
    letter(ax, "c", y=-0.235)
    return fig


# ------------------------------------------------------------------------------------------ 2
def boot_curve(tr, n=1000, horizon=30.0, seed=3):
    """95% band of the detection curve: subjects resampled, threshold set again each time."""
    subj = np.array([r["subject"] for r in tr])
    us, inv, cnt = np.unique(subj, return_inverse=True, return_counts=True)
    sc = np.array([1 / r["sd"] for r in tr])
    nmax = np.array([r["null"].max() for r in tr]) * sc
    rng = np.random.default_rng(seed)
    g = np.arange(0, horizon + .25, .25)
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, us.size, us.size), minlength=us.size)[inv] / cnt[inv]
        keep = w > 0
        th = hg.wquantile(nmax[keep], w[keep], 0.95)
        lat = np.array([hg.first_cross(r["td"], r["det"] * k, th, horizon) for r, k in zip(tr, sc)])
        out.append([(w[lat <= x + 1e-9]).sum() / w.sum() for x in g])
    return g, np.percentile(out, [2.5, 97.5], axis=0)


def grid_mid():
    p = os.path.join(RES, "grid_eegbci_af.json")
    return {n: v["detect"]["median"] for n, v in json.load(open(p))["subject_summary"].items()}


def fig2():
    H = js("heldout_grid.json")["eegbci_af"]
    S, mid = H["settings"], grid_mid()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.75))
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.25, top=0.97, wspace=0.27)
    ax = axs[0]
    for i, mk, fc, lab in (("alpha", "o", "white", "Alpha power"), ("lbr", "o", "#A6A6A6", "log(β/α)")):
        q = [n for n in S if n.startswith(i) and n not in C and n != TIE]
        ax.plot([mid[n] for n in q], [S[n]["delay"] for n in q], mk, ms=3.6, mfc=fc, mec="#555555",
                mew=0.5, ls="none", label=lab)
    for n, lab in ((MID, "Midpoint first (tie)"), (BEST, "Held-out first"), (DEP, "Deployed")):
        q = [n, TIE] if n == MID else [n]                    # two settings tie for first
        ax.plot([mid[m] for m in q], [S[m]["delay"] for m in q], MK[n], ms=5.6, mfc=C[n], mec=INK,
                mew=0.6, ls="none", zorder=5, label=lab)
    ax.set_xlim(0.4, 5.4)
    ax.set_ylim(13, 31.5)
    ax.set_yticks([15, 20, 25, 30])
    ax.set_xlabel("Midpoint-rule latency (s)")
    ax.set_ylabel("Held-out mean delay (s)", labelpad=2)
    thin_frame(ax.legend(loc="upper center", ncols=2, handlelength=0.8, columnspacing=0.7, fontsize=7,
                         borderaxespad=0.35))
    letter(ax, "a", y=-0.235)

    ax = axs[1]
    tr = hg.dataset_traces("eegbci_af")
    for n in (BEST, DEP, MID):
        ev = hg.evaluate(tr[n])
        w = ev["w"] / ev["w"].sum()
        g = np.arange(0, 30.25, .25)
        y = np.array([100 * w[ev["lat"] <= x + 1e-9].sum() for x in g])
        if n != MID:
            _, b = boot_curve(tr[n])
            ax.fill_between(g, 100 * b[0], 100 * b[1], color="#9FB0CB" if n == BEST else "#BDBDBD",
                            alpha=0.55, lw=0)
        ax.plot(g, y, color=C[n], lw=1.2, ls=LS[n], label=nice(n))
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Time after change (s)")
    ax.set_ylabel("Changes detected (%)", labelpad=2)
    thin_frame(ax.legend(loc="upper left", borderaxespad=0.4))
    letter(ax, "b", y=-0.235)

    ax = axs[2]
    x = np.linspace(0, 52, 50)
    ax.plot(x, x, color=INK, lw=0.6)
    ax.text(33, 28, "chance", fontsize=8, ha="left", va="center")
    for n in (BEST, DEP, MID):
        fas, rows = H["rate_curves"][n]
        k = [i for i, f in enumerate(fas) if f >= 0.02]
        ax.plot([100 * fas[i] for i in k], [100 * rows[i]["hit"] for i in k], color=C[n], ls=LS[n], lw=1.1,
                marker=MK[n], ms=3.8, mfc=C[n], mec=INK, mew=0.5)
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False alarms in 30 s (%)")
    ax.set_ylabel("Changes detected in 30 s (%)", labelpad=2)
    letter(ax, "c", y=-0.235)
    return fig


# ------------------------------------------------------------------------------------------ 3
def fig3():
    H = js("heldout_grid.json")
    cols = (("eegbci_af", "PhysioNet AF7/AF8"), ("eegbci_tp", "PhysioNet T9/T10"),
            ("heroic_af", "Muse 2 AF7/AF8"), ("heroic_tp", "Muse 2 TP9/TP10"))
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.2, top=0.93, wspace=0.07, hspace=0.09)
    for j, (ds, title) in enumerate(cols):
        S = H[ds]["settings"]
        for i, idx in enumerate(("lbr", "alpha")):
            ax = axs[i, j]
            ax.axhline(0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=0)
            for q, w in enumerate(hg.WINDOWS):
                x = np.arange(5) + (q - 1) * 0.25
                o = [S[hg.name_of(idx, w, 0.5, tau)] for tau in hg.TAUS]
                y = np.array([v["delay"] for v in o]) - S[DEP]["delay"]
                ci = np.array([v["delay_minus_deployed_ci"] for v in o])
                ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt=WM[w], ms=3.6, mfc=WC[w], mec=INK,
                            mew=0.6, ecolor=INK, elinewidth=0.6, capsize=1.3, capthick=0.6, ls="none",
                            label=f"{w:g} s window")
            if i == 0:
                ax.set_title(title, fontsize=9, pad=4)
            if j == 0:
                ax.set_ylabel("log(β/α)" if idx == "lbr" else "Alpha power", labelpad=2)
            ax.set_xticks(range(5), [f"{v:g}" for v in hg.TAUS])
            ax.set_ylim(-11, 11.5)
            ax.set_xlim(-0.6, 4.6)
    fig.supxlabel("Smoothing time constant τ (s)", fontsize=9, x=0.547, y=0.092)
    fig.supylabel("Mean delay minus deployed setting (s)", fontsize=9, x=0.008)
    h, lab = axs[0, 0].get_legend_handles_labels()
    thin_frame(fig.legend(h, lab, loc="lower center", ncols=3, handlelength=1.4, columnspacing=1.6,
                          bbox_to_anchor=(0.547, 0.005)))
    return fig


# ------------------------------------------------------------------------------------------ 4
def fig4():
    A = js("heroic_analyses.json")["alpha"]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    fig.subplots_adjust(left=0.125, right=0.975, bottom=0.175, top=0.97)
    sty = {"AF7/AF8": (INK, (0, (5, 2)), "#C8C8C8", "AF7/AF8 (forehead)"),
           "TP9/TP10": (NAVY, "-", "#9FB0CB", "TP9/TP10 (behind the ears)")}
    for k, (c, ls, f, lab) in sty.items():
        o = A[k]
        t = np.array(o["trace_rel_s"])
        ax.fill_between(t, *np.array(o["trace_q"]), color=f, alpha=0.55, lw=0)
        ax.plot(t, o["trace_median"], color=c, lw=1.2, ls=ls, label=lab)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlim(-30, 40)
    ax.set_ylim(0, 3.4)
    ax.text(-1.2, 2.3, "eyes closed", ha="right", va="center", fontsize=8)
    ax.text(1.2, 2.3, "eyes open", ha="left", va="center", fontsize=8)
    thin_frame(ax.legend(loc="upper right", borderaxespad=0.4))
    ax.set_xlabel("Time from cue to open eyes (s)")
    ax.set_ylabel("Alpha power (eyes closed = 1)")
    return fig


# ---------------------------------------------------------------------------- graphical abstract
def graphical():
    """2.2 x 0.983 in at 300 dpi = 660 x 295 px, text at least 16 px (3.84 pt at 300 dpi)."""
    plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans"]    # IEEE asks for sans serif here
    H = js("heldout_grid.json")["eegbci_af"]["settings"]
    mid = grid_mid()
    rk = lambda q: {n: i + 1 for i, n in enumerate(sorted(q, key=q.get))}                # noqa: E731
    a, b = rk(mid), rk({n: v["delay"] for n, v in H.items()})
    assert mid[MID] == mid[TIE] == min(mid.values())
    fig = plt.figure(figsize=(2.2, 295 / 300), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 660)
    ax.set_ylim(295, 0)
    ax.axis("off")
    f = 4.4
    ax.text(330, 9, "Which EEG detector setting is fastest?", ha="center", va="top", fontsize=5.6)
    X, Y = (200, 420), lambda r: 98 + (r - 1) * 182 / 89
    for n in H:
        ax.plot(X, [Y(a[n]), Y(b[n])], color="#CCCCCC", lw=0.2, zorder=1)
    for n in (MID, TIE, BEST, DEP):
        c = C.get(n, C[MID])
        ax.plot(X, [Y(1 if n == TIE else a[n]), Y(b[n])], color=c, lw=0.9, zorder=3, marker="o", ms=1.8,
                ls={BEST: "-", DEP: (0, (4, 1.5))}.get(n, (0, (1.2, 1.0))))
    ax.text(X[0], 82, "false alarms ignored", ha="center", va="bottom", fontsize=f)
    ax.text(X[1], 82, "false alarms held at 5%", ha="center", va="bottom", fontsize=f)
    ax.text(X[0] - 14, Y(1), "tied fastest", ha="right", va="center", fontsize=f, color=INK)
    ax.text(X[1] + 14, Y(b[MID]), f"{b[MID]}th of 90", ha="left", va="center", fontsize=f, color=INK)
    ax.text(X[1] + 14, Y(b[TIE]) + 6, f"{b[TIE]}th", ha="left", va="center", fontsize=f, color=INK)
    ax.text(X[1] + 14, Y(1) + 3, "1 s window, 2 s smoothing", ha="left", va="center", fontsize=f * .93,
            color=C[BEST])
    ax.text(X[1] + 14, Y(b[DEP]), "4 s window, 3 s smoothing", ha="left", va="center", fontsize=f * .93,
            color=C[DEP])
    return fig


FIGS = {"fig1_rules": fig1, "fig2_ranking": fig2, "fig3_settings": fig3, "fig4_muse_alpha": fig4,
        "gagraphic": graphical}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(_ROOT, "docs", "paper-figures"))
    p.add_argument("--only", nargs="*", default=list(FIGS))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in a.only:
        style()
        fig = FIGS[n]()
        path = os.path.join(a.out, n + ".png")
        fig.savefig(path, dpi=300 if n == "gagraphic" else 600)
        if n == "gagraphic":                                  # IEEE asks for under 45 KB
            from PIL import Image
            Image.open(path).convert("RGB").quantize(48).save(path, optimize=True, dpi=(300, 300))
        plt.close(fig)


if __name__ == "__main__":
    main()
