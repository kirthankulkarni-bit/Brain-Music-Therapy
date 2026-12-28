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
C = {DEP: "#C24A00", BEST: "#0067A8", MID: "#5F5F5F"}
WC = {1.0: "#7FC6B6", 2.0: "#2A9382", 4.0: "#0B4A42"}          # window length, light to dark
WM = {1.0: "o", 2.0: "s", 4.0: "^"}
INK, GREY = "#222222", "#6B6B6B"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 600, "savefig.bbox": "standard", "pdf.fonttype": 42, "axes.grid": False})


def js(name):
    return json.load(open(os.path.join(RES, name)))


def nice(n):
    i, c = n.split()
    return ("log β/α " if i == "lbr" else "alpha ") + c


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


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
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.1, 1.1], left=0.015, right=0.985, bottom=0.17,
                          top=0.88, wspace=0.34)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-60, 35)
    ax.set_ylim(-0.75, 3.0)
    ax.axis("off")
    ax.plot([0, 0], [-0.12, 2.72], color=INK, lw=1, ls=(0, (3, 2)), zorder=0)
    ax.text(0, 2.75, "change", ha="center", va="bottom", fontsize=8)
    rows = [(2.1, "Midpoint", [(-30, 30, "#B9C8D6", "mean of each state")]),
            (1.1, "In-sample 5%", [(-30, -8, "#E9A77C", "scale and\nthreshold")]),
            (0.1, "Held-out 5%", [(-56, -30, "#A9D3CA", "scale"), (-30, 0, "#E4E4E4", "false\nalarms"),
                                  (0, 30, "#BBD3E8", "detections")])]
    for y, name, spans in rows:
        ax.text(-57, y + 0.68, name, fontsize=8, va="center")
        for a, b, c, lab in spans:
            ax.add_patch(plt.Rectangle((a, y), b - a, 0.52, fc=c, ec=INK, lw=0.6))
            ax.text((a + b) / 2, y + 0.26, lab, ha="center", va="center", fontsize=7, linespacing=0.95)
    ax.text(-15, -0.1, "threshold from other subjects", fontsize=7, ha="center", va="top", color=GREY)
    for v in (-56, -30, 30):
        ax.text(v, -0.52, f"{v:+d} s".replace("-", "−"), fontsize=7, ha="center", va="center")
    ax.text(0, -0.52, "0", fontsize=7, ha="center", va="center")
    letter(ax, "a", dx=0.0)

    ax = fig.add_subplot(gs[1])
    th = P[DEP]["theta"]
    (_, name, t, u), n = example_run(th)
    ax.axvspan(0, 22, color="#F3CDB4", lw=0)
    ax.axvspan(30, 52, color="#EDEDED", lw=0)
    ax.axhline(th, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.plot(t, u, color=C[DEP], lw=1.4)
    k = np.flatnonzero((t > 30) & (u > th))[0]
    ax.plot(t[k], u[k], "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=5)
    top = max(u.max(), th) * 1.42
    ax.set_ylim(min(u.min() * 1.15, -2.2), top)
    ax.set_xlim(0, 60)
    ax.text(11, top * 0.97, "scale and\nthreshold", ha="center", va="top", fontsize=7)
    ax.text(41, top * 0.97, "nothing\nchanges", ha="center", va="top", fontsize=7)
    ax.set_xlabel("Time, eyes open throughout (s)")
    ax.set_ylabel("Index (z)")
    letter(ax, "b")

    ax = fig.add_subplot(gs[2])
    ax.axhline(5, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.text(0.7, 3.6, "promised: 5%", ha="left", va="top", fontsize=7)
    for w in hg.WINDOWS:
        x, y = [], []
        for nme, o in P.items():
            q = nme.split()[1].split("/")
            if float(q[0]) == w:
                x.append(hg.budget(*map(float, q)))
                y.append(100 * o["fa_placebo"])
        ax.plot(x, y, WM[w], ms=4, mfc=WC[w], mec=INK, mew=0.4, ls="none", label=f"{w:g} s window")
    d = P[DEP]
    ax.plot(5.5, 100 * d["fa_placebo"], "o", ms=9, mfc="none", mec=C[DEP], mew=1.4)
    ax.annotate("deployed", (5.5, 100 * d["fa_placebo"]), xytext=(5.9, 21), ha="right", fontsize=7,
                color=C[DEP], arrowprops=dict(arrowstyle="-", color=C[DEP], lw=0.7, shrinkB=5))
    ax.set_ylim(0, 60)
    ax.set_xlim(0.5, 6)
    ax.set_xlabel("Latency budget (s)")
    ax.set_ylabel("Real false alarms (%)")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0, labelspacing=0.2, fontsize=7,
              bbox_to_anchor=(0.0, 1.03))
    letter(ax, "c")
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
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.6))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.9, wspace=0.33)
    ax = axs[0]
    for i, mk, fc, lab in (("alpha", "o", "white", "alpha power"), ("lbr", "o", "#9A9A9A", "log β/α")):
        q = [n for n in S if n.startswith(i) and n not in C]
        ax.plot([mid[n] for n in q], [S[n]["delay"] for n in q], mk, ms=4, mfc=fc, mec="#555555",
                mew=0.7, ls="none", label=lab)
    for n, mk, xy, ha in ((MID, "D", (0.6, 25.3), "left"), (BEST, "s", (2.35, 16.3), "left"),
                          (DEP, "^", (4.72, 22.2), "left")):
        ax.plot(mid[n], S[n]["delay"], mk, ms=6.5, mfc=C[n], mec=INK, mew=0.6, zorder=5)
        if n == MID:                                         # the two settings tied for first
            ax.plot(mid[TIE], S[TIE]["delay"], mk, ms=6.5, mfc=C[n], mec=INK, mew=0.6, zorder=5)
        ax.text(*xy, {MID: "diamonds: tied fastest by midpoint", BEST: "fastest held-out", DEP: "deployed"}[n],
                color=C[n], fontsize=7, ha=ha, va="center")
    ax.set_xlim(0.4, 6.0)
    ax.set_ylim(15.5, 26.6)
    ax.set_xlabel("Midpoint-rule latency (s)")
    ax.set_ylabel("Held-out mean delay (s)")
    ax.legend(loc="lower right", handletextpad=0.1, borderaxespad=0, labelspacing=0.2, fontsize=7,
              bbox_to_anchor=(1.02, 0.1))
    letter(ax, "a")

    ax = axs[1]
    tr = hg.dataset_traces("eegbci_af")
    for n, ls in ((BEST, "-"), (DEP, (0, (5, 1.5))), (MID, (0, (1.5, 1.2)))):
        ev = hg.evaluate(tr[n])
        w = ev["w"] / ev["w"].sum()
        g = np.arange(0, 30.25, .25)
        y = np.array([100 * w[ev["lat"] <= x + 1e-9].sum() for x in g])
        if n != MID:
            _, b = boot_curve(tr[n])
            ax.fill_between(g, 100 * b[0], 100 * b[1], color=C[n], alpha=0.16, lw=0)
        ax.plot(g, y, color=C[n], lw=1.6, ls=ls)
    ax.text(29.5, 66, nice(BEST), color=C[BEST], fontsize=7, ha="right")
    ax.text(29.5, 42, nice(DEP), color=C[DEP], fontsize=7, ha="right")
    ax.text(29.5, 20.5, nice(MID), color=C[MID], fontsize=7, ha="right")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Time after change (s)")
    ax.set_ylabel("Changes detected (%)")
    letter(ax, "b")

    ax = axs[2]
    x = np.linspace(0, 50, 50)
    ax.plot(x, x, color=GREY, lw=0.9, ls=(0, (4, 2)))
    ax.text(30, 25.5, "chance", fontsize=7, color=GREY, ha="left", va="center")
    for n, mk, ls in ((BEST, "s", "-"), (DEP, "^", (0, (5, 1.5))), (MID, "D", (0, (1.5, 1.2)))):
        fas, rows = H["rate_curves"][n]
        k = [i for i, f in enumerate(fas) if f >= 0.02]
        ax.plot([100 * fas[i] for i in k], [100 * rows[i]["hit"] for i in k], color=C[n], ls=ls, lw=1.3,
                marker=mk, ms=4, mec=INK, mew=0.4)
    ax.axvline(5, color="#C9C9C9", lw=0.8, zorder=0)
    ax.text(6, 97, "5%", fontsize=7, color=GREY, va="center")
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False alarms in 30 s (%)")
    ax.set_ylabel("Changes detected in 30 s (%)")
    letter(ax, "c")
    return fig


# ------------------------------------------------------------------------------------------ 3
def fig3():
    H = js("heldout_grid.json")
    cols = (("eegbci_af", "PhysioNet AF7/AF8"), ("eegbci_tp", "PhysioNet T9/T10"),
            ("heroic_af", "Muse 2 AF7/AF8"), ("heroic_tp", "Muse 2 TP9/TP10"))
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.2, top=0.93, wspace=0.08, hspace=0.12)
    for j, (ds, title) in enumerate(cols):
        S = H[ds]["settings"]
        for i, idx in enumerate(("lbr", "alpha")):
            ax = axs[i, j]
            ax.axhline(0, color=C[DEP], lw=1, ls=(0, (4, 2)), zorder=0)
            for q, w in enumerate(hg.WINDOWS):
                x = np.arange(5) + (q - 1) * 0.24
                o = [S[hg.name_of(idx, w, 0.5, tau)] for tau in hg.TAUS]
                y = np.array([v["delay"] for v in o]) - S[DEP]["delay"]
                ci = np.array([v["delay_minus_deployed_ci"] for v in o])
                ax.vlines(x, ci[:, 0], ci[:, 1], color=WC[w], lw=1.3)
                ax.plot(x, y, WM[w], ms=3.8, mfc=WC[w], mec=INK, mew=0.4, ls="none",
                        label=f"{w:g} s window")
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.text(0.04, 0.96, "log β/α" if idx == "lbr" else "alpha power", transform=ax.transAxes,
                        va="top", fontsize=8)
            ax.set_xticks(range(5), [f"{v:g}" for v in hg.TAUS])
            ax.set_ylim(-11, 11.5)
            ax.set_xlim(-0.55, 4.55)
    fig.supxlabel("Smoothing time constant τ (s)", fontsize=9, x=0.54, y=0.085)
    fig.supylabel("Mean delay relative to deployed setting (s)", fontsize=9, x=0.005)
    axs[1, 0].text(0.04, 0.03, "↓ faster", transform=axs[1, 0].transAxes, fontsize=8, color=GREY, va="bottom")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncols=3, handletextpad=0.2, columnspacing=1.6,
               bbox_to_anchor=(0.54, -0.005))
    return fig


# ------------------------------------------------------------------------------------------ 4
def fig4():
    A = js("heroic_analyses.json")["alpha"]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    fig.subplots_adjust(left=0.15, right=0.965, bottom=0.19, top=0.95)
    sty = {"TP9/TP10": ("#0067A8", "-"), "AF7/AF8": ("#C24A00", (0, (5, 1.5)))}
    for k, (c, ls) in sty.items():
        o = A[k]
        t = np.array(o["trace_rel_s"])
        ax.fill_between(t, *np.array(o["trace_q"]), color=c, alpha=0.15, lw=0)
        ax.plot(t, o["trace_median"], color=c, lw=1.6, ls=ls)
    ax.axvline(0, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlim(-30, 40)
    ax.set_ylim(0, 2.7)
    ax.text(-1, 2.62, "eyes closed", ha="right", va="top", fontsize=8)
    ax.text(1, 2.62, "cue: open eyes", ha="left", va="top", fontsize=8)
    ax.text(39.5, 1.45, "AF7/AF8 (forehead)", color=sty["AF7/AF8"][0], ha="right", fontsize=8)
    ax.text(39.5, 0.08, "TP9/TP10 (behind the ears)", color=sty["TP9/TP10"][0], ha="right", fontsize=8)
    ax.set_xlabel("Time from cue (s)")
    ax.set_ylabel("Alpha power (eyes closed = 1)")
    return fig


# ---------------------------------------------------------------------------- graphical abstract
def graphical():
    """2.2 x 0.983 in at 300 dpi = 660 x 295 px, text at least 16 px (3.84 pt at 300 dpi)."""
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
    ax.text(330, 9, "Which EEG detector setting is fastest?", ha="center", va="top", fontsize=5.4,
            fontweight="bold")
    X, Y = (200, 420), lambda r: 98 + (r - 1) * 182 / 89
    for n in H:
        ax.plot(X, [Y(a[n]), Y(b[n])], color="#CFCFCF", lw=0.22, zorder=1)
    for n in (MID, TIE, BEST, DEP):
        c = C.get(n, C[MID])
        ax.plot(X, [Y(1 if n == TIE else a[n]), Y(b[n])], color=c, lw=1.1, zorder=3, marker="o", ms=2.2)
    ax.text(X[0], 82, "false alarms ignored", ha="center", va="bottom", fontsize=f)
    ax.text(X[1], 82, "false alarms held at 5%", ha="center", va="bottom", fontsize=f)
    ax.text(X[0] - 14, Y(1), "tied fastest", ha="right", va="center", fontsize=f, color=C[MID])
    ax.text(X[1] + 14, Y(b[MID]), f"{b[MID]}th of 90", ha="left", va="center", fontsize=f, color=C[MID])
    ax.text(X[1] + 14, Y(b[TIE]) + 6, f"{b[TIE]}th", ha="left", va="center", fontsize=f, color=C[MID])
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
    style()
    for n in a.only:
        fig = FIGS[n]()
        path = os.path.join(a.out, n + ".png")
        fig.savefig(path, dpi=300 if n == "gagraphic" else 600)
        if n == "gagraphic":                                  # IEEE asks for under 45 KB
            from PIL import Image
            Image.open(path).convert("RGB").quantize(48).save(path, optimize=True, dpi=(300, 300))
        plt.close(fig)


if __name__ == "__main__":
    main()
