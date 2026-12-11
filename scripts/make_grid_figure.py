"""
make_grid_figure.py - latency against information rate for every estimator_grid.py setting.

Three panels share the y axis (information rate R, subject medians):
  left    detection latency by the paper's midpoint rule (0.5 s hold)
  middle  detection latency at a fixed 5% false-alarm rate, detected transitions only
  right   same, with each missed transition counted as 55 s (see miss_analysis.py)
Alpha-power settings are blue circles, log(beta/alpha) settings orange triangles; the two
deployed settings (4/1/3) are ringed and labelled, and the Pareto frontier on medians is
drawn as a step line. Writes a 600 dpi PNG.

Usage: python make_grid_figure.py grid.json out.png ["panel title"]
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
STYLE = {"alpha": (BLUE, "o", "alpha power"), "lbr": (ORANGE, "^", "log(beta/alpha)")}


def frontier(xs, ys):
    pts = sorted(zip(xs, ys))
    out, best = [], -np.inf
    for x, y in pts:
        if y > best:
            out.append((x, y))
            best = y
    return np.array(out)


def add_penalised(res):
    """Subject-median latency with misses counted as 55 s, stored as key 'detect_pen'."""
    so = res["subject_of"]
    for n, rows in res["per_session"].items():
        by = {}
        for r in rows:
            m, d = r.get("miss_fa"), r.get("detect_fa")
            if m is None or not np.isfinite(m):
                continue
            v = 55.0 if m >= 1 else (1 - m) * d + m * 55.0
            by.setdefault(so[r["session"]], []).append(v)
        meds = [np.median(v) for v in by.values()]
        res["subject_summary"][n]["detect_pen"] = {"median": float(np.median(meds)) if meds else None}


def panel(ax, res, key, xlabel):
    ss = res["subject_summary"]
    names = [n for n in ss if ss[n][key]["median"] is not None and ss[n]["R"]["median"] is not None]
    xs = np.array([ss[n][key]["median"] for n in names])
    ys = np.array([ss[n]["R"]["median"] for n in names])
    for idx, (col, mk, lab) in STYLE.items():
        sel = np.array([n.startswith(idx + " ") for n in names])
        ax.scatter(xs[sel], ys[sel], s=22, marker=mk, color=col, edgecolor="white",
                   linewidth=0.6, label=lab, zorder=3)
    f = frontier(xs, ys)
    if len(f):
        ax.step(f[:, 0], f[:, 1], where="post", color=MUTED, lw=1, ls="--", zorder=2,
                label="frontier")
    for ref in res["references"].values():
        if ref in names:
            i = names.index(ref)
            ls = "-" if ref.startswith("alpha") else (0, (2, 1.5))
            ax.scatter([xs[i]], [ys[i]], s=110, facecolor="none", edgecolor=INK, lw=1.2,
                       linestyle=ls, zorder=4, label=f"deployed {ref}")
    ax.set_xlabel(xlabel, fontsize=8, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)


def main():
    res = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    title = sys.argv[3] if len(sys.argv) > 3 else (
        f"{res['source']} {'/'.join(res['pair'])}, {res['n_subjects']} subjects, "
        f"{len(res['subject_summary'])} settings")
    has_fa = "theta_fa" in res
    if has_fa:
        add_penalised(res)
    fig, axes = plt.subplots(1, 3 if has_fa else 1, figsize=(7.2 if has_fa else 3.6, 3.0),
                             sharey=True, squeeze=False)
    panel(axes[0, 0], res, "detect", "detection latency, midpoint rule (s)")
    axes[0, 0].set_ylabel("information rate R (median)", fontsize=8, color=INK)
    if has_fa:
        panel(axes[0, 1], res, "detect_fa", f"latency at {res['fa_rate']:.0%} false alarms,\ndetected only (s)")
        panel(axes[0, 2], res, "detect_pen", f"latency at {res['fa_rate']:.0%} false alarms,\nmisses = 55 s (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, loc="upper right", ncol=5, handletextpad=0.3, columnspacing=1.0)
    fig.text(0.01, 0.955, title, fontsize=8.5, color=INK, ha="left")
    fig.subplots_adjust(top=0.82)
    fig.text(0.01, 0.005, "Subject medians. Each point is one window/hop/smoothing setting (W/H/tau, s)."
             + (" Middle ignores missed transitions; right counts each miss as 55 s." if has_fa else ""),
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88))
    fig.savefig(out, dpi=600)
    print("wrote", out)


if __name__ == "__main__":
    main()
