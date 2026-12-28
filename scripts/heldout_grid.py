"""
heldout_grid.py - detection latency of 90 band-power estimators at a held-out false-alarm rate.

WHY THIS REPLACES THE 5% RULE IN estimator_grid.py

estimator_grid.py z-scores the 30 s before a change against that same stretch, then sets the
threshold from the largest value in it. The mean and SD are therefore fitted to the very
samples whose maximum defines a false alarm. A heavily smoothed series has only a few
independent samples in 20-30 s, so the fit absorbs its slow drift, its in-sample maximum comes
out small, and its threshold comes out too low. The rule promises 5% false alarms for every
setting and does not deliver it: placebo_check.py measures the real rate on recordings with no
change at all.

THE RULE HERE

For every labelled change at time tt (direction known: alpha rises when the eyes close):

    baseline   tt-56 .. tt-30 s   mean (and SD) of the estimate
    null       tt-30 .. tt        nothing changes; any crossing is a false alarm
    detection  tt    .. tt+30     first crossing; none = miss

The null and detection windows have equal length, so the false-alarm rate is the chance that
the detector fires in 30 s when nothing happens, directly comparable with the fraction of real
changes it detects in 30 s. The threshold for each subject is set on the OTHER subjects
(leave one subject out; each subject weighs the same).

Two scores per setting:
    hit     fraction of changes detected within 30 s
    delay   mean over changes of min(latency, 30 s), i.e. the area above the detection curve.
            A miss counts as the full 30 s. (restricted mean detection time)
    t50     time by which half of all changes have been detected (None if never)
Subjects weigh the same throughout. Intervals: percentile bootstrap over subjects, with the
threshold set again in every resample.

Input: results/public/features_*.npz from extract_features.py.
Usage: python scripts/heldout_grid.py [--boot 2000] [--out results/public/heldout_grid.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(_ROOT, "results", "public")
WINDOWS, HOPS, TAUS = (1.0, 2.0, 4.0), (0.25, 0.5, 1.0), (0.25, 0.5, 1.0, 2.0, 3.0)
INDICES = ("alpha", "lbr")
DATASETS = {"eegbci_af": ("features_eegbci.npz", "AF"), "eegbci_tp": ("features_eegbci.npz", "TP"),
            "heroic_tp": ("features_heroic.npz", "TP"), "heroic_af": ("features_heroic.npz", "AF"),
            "synth": ("features_synth.npz", "AF")}
BASE, NULL, SETTLE = (56.0, 30.0), 30.0, 13.0
HORIZON, FA = 30.0, 0.05
EC, EO = "eyes_closed", "eyes_open"


def configs():
    return [(i, w, h, tau) for i, w, h, tau in itertools.product(INDICES, WINDOWS, HOPS, TAUS)]


def name_of(i, w, h, tau):
    return f"{i} {w:g}/{h:g}/{tau:g}"


def budget(w, h, tau):
    return w / 2 + h / 2 + tau


def smooth(v, h, tau):
    from scipy.signal import lfilter
    a = 1.0 - np.exp(-h / tau)
    return lfilter([a], [1.0, -(1.0 - a)], v, zi=[(1.0 - a) * v[0]])[0]


def load(dataset):
    fn, pair = DATASETS[dataset]
    z = np.load(os.path.join(RES, fn))
    return z, json.loads(str(z["meta"])), pair


def changes(timeline):
    """(change time, start of the state before it, first state?, +1 if alpha should rise)."""
    out = []
    for k in range(1, len(timeline)):
        t0, a = timeline[k - 1]
        tt, b = timeline[k]
        if a in (EO, EC) and b in (EO, EC) and a != b:
            first = k == 1 or timeline[k - 2][1] not in (EO, EC)
            out.append((tt, t0, first, 1.0 if b == EC else -1.0, timeline[k + 1][0]))
    return out


def traces(z, meta, pair, cfg):
    """Per change: subject, baseline u, null (t, u), detection (t, u); u = signed log10 units."""
    index, w, h, tau = cfg
    out = []
    for i, m in enumerate(meta):
        key = f"{i}_{pair}_{w:g}_{h:g}"
        t = z["t_" + key].astype(float)
        if t.size < 10:
            continue
        if index == "alpha":
            y = np.log10(smooth(z["a_" + key].astype(float), h, tau))
        else:
            y = -smooth(z["r_" + key].astype(float), h, tau)
        for k, (tt, t0, first, sign, t_end) in enumerate(changes(m["timeline"])):
            lo = max(tt - BASE[0], t0 + (0.0 if first else SETTLE))
            b = (t > lo) & (t <= tt - BASE[1])
            n = (t > tt - NULL) & (t <= tt + 1e-6)
            d = (t > tt + 1e-6) & (t <= min(tt + 55.0, t_end))
            if b.sum() < 5 or n.sum() < 5 or d.sum() < 5:
                continue
            mu, sd = y[b].mean(), y[b].std(ddof=1)
            u = sign * (y - mu)
            out.append({"subject": m["subject"], "session": m["name"], "k": k, "dt": h, "sign": sign, "sd": sd,
                        "base": u[b], "null": u[n], "td": t[d] - tt, "det": u[d]})
    return out


def wquantile(x, w, q):
    """Smallest x whose weighted fraction of values >= x ... strictly above x is <= 1-q."""
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return x[o][min(np.searchsorted(c, q - 1e-12), x.size - 1)]


def weights(subj):
    _, inv, cnt = np.unique(subj, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def first_cross(td, u, theta, horizon):
    k = np.flatnonzero((u > theta) & (td <= horizon))
    return td[k[0]] if k.size else np.inf


def evaluate(tr, norm="z", fa=FA, horizon=HORIZON):
    """Leave-one-subject-out thresholds; returns per-change arrays."""
    sc = np.array([1.0 / r["sd"] if norm == "z" else 1.0 for r in tr])
    subj = np.array([r["subject"] for r in tr])
    w = weights(subj)
    nmax = np.array([r["null"].max() for r in tr]) * sc
    theta = np.empty(len(tr))
    for s in np.unique(subj):
        keep = subj != s
        theta[subj == s] = wquantile(nmax[keep], w[keep], 1 - fa)
    lat = np.array([first_cross(r["td"], r["det"] * k, th, horizon) for r, k, th in zip(tr, sc, theta)])
    return {"subj": subj, "w": w, "nmax": nmax, "theta": theta, "lat": lat, "sc": sc,
            "sign": np.array([r["sign"] for r in tr])}


def summary(ev, horizon=HORIZON):
    w, lat = ev["w"] / ev["w"].sum(), ev["lat"]
    hit = np.isfinite(lat)
    o = np.argsort(lat)
    c = np.cumsum(w[o])
    k = np.searchsorted(c, 0.5)
    t50 = float(lat[o][k]) if k < lat.size and np.isfinite(lat[o][k]) else None
    return {"hit": float(w[hit].sum()), "delay": float((w * np.minimum(lat, horizon)).sum()),
            "t50": t50, "fa": float(w[ev["nmax"] > ev["theta"]].sum()),
            "theta": float(np.median(ev["theta"])), "n_changes": int(lat.size),
            "n_subjects": int(np.unique(ev["subj"]).size)}


def hold_min(td, u, hold):
    """Lowest value over [t, t + hold]; the plain series when hold is 0."""
    if hold <= 0:
        return u
    return np.array([u[k:np.searchsorted(td, td[k] + hold - 1e-9)].min() for k in range(u.size)])


def common(all_tr):
    """Keep only the changes that every setting can score, so all settings face the same ones."""
    ids = [{(r["session"], r["k"]) for r in tr} for tr in all_tr.values()]
    keep = set.intersection(*ids)
    return {n: [r for r in tr if (r["session"], r["k"]) in keep] for n, tr in all_tr.items()}


def dataset_traces(ds, hold=0.0):
    z, meta, pair = load(ds)
    tr = common({name_of(*c): traces(z, meta, pair, c) for c in configs()})
    if hold:
        for rows in tr.values():
            for r in rows:
                r["null"] = hold_min(np.arange(r["null"].size) * r["dt"], r["null"], hold)
                r["det"] = hold_min(r["td"], r["det"], hold)
    return tr


def bootstrap(all_tr, norm="z", fa=FA, horizon=HORIZON, n=2000, seed=20261228):
    """delay and hit per setting and resample; subjects resampled, threshold set again."""
    names = list(all_tr)
    subj = np.array([r["subject"] for r in all_tr[names[0]]])
    us, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed)
    mult = np.array([np.bincount(rng.integers(0, us.size, us.size), minlength=us.size)
                     for _ in range(n)])                                  # n x subjects
    W = mult[:, inv] / np.bincount(inv)[inv]                              # n x changes
    W = W / W.sum(1, keepdims=True)
    D, H = np.empty((len(names), n)), np.empty((len(names), n))
    for j, nm in enumerate(names):
        tr = all_tr[nm]
        sc = np.array([1.0 / r["sd"] if norm == "z" else 1.0 for r in tr])
        nmax = np.array([r["null"].max() for r in tr]) * sc
        o = np.argsort(nmax)
        c = np.cumsum(W[:, o], axis=1)
        th = nmax[o][np.minimum((c < 1 - fa - 1e-12).sum(1), nmax.size - 1)]
        lat = np.empty((n, len(tr)))
        for i, r in enumerate(tr):
            m = r["td"] <= horizon
            cm = np.maximum.accumulate(r["det"][m] * sc[i])
            k = np.searchsorted(cm, th, side="right")
            lat[:, i] = np.append(r["td"][m], np.inf)[k]
        D[j] = (W * np.minimum(lat, horizon)).sum(1)
        H[j] = (W * np.isfinite(lat)).sum(1)
    return names, D, H


def nested(all_tr, norm="z", fa=FA, horizon=HORIZON, folds=10, seed=0):
    """Pick the setting with the smallest delay on training subjects, score it on the rest."""
    names = list(all_tr)
    subj = np.array([r["subject"] for r in all_tr[names[0]]])
    us = np.random.default_rng(seed).permutation(np.unique(subj))
    folds = min(folds, us.size)
    pick, lat_pick, lat_dep = [], np.empty(subj.size), np.empty(subj.size)
    for f in range(folds):
        te = np.isin(subj, us[f::folds])
        w = weights(subj[~te])
        res = {}
        for nm in names:
            tr = all_tr[nm]
            sc = np.array([1.0 / r["sd"] if norm == "z" else 1.0 for r in tr])
            nmax = np.array([r["null"].max() for r in tr]) * sc
            th = wquantile(nmax[~te], w, 1 - fa)
            lat = np.array([first_cross(r["td"], r["det"] * k, th, horizon) for r, k in zip(tr, sc)])
            res[nm] = ((w * np.minimum(lat[~te], horizon)).sum() / w.sum(), lat)
        best = min(names, key=lambda q: res[q][0])
        pick.append(best)
        lat_pick[te], lat_dep[te] = res[best][1][te], res["lbr 4/1/3"][1][te]
    w = weights(subj)
    w = w / w.sum()
    f = lambda v: float((w * np.minimum(v, horizon)).sum())                      # noqa: E731
    g = lambda v: float((w * np.isfinite(v)).sum())                              # noqa: E731
    # interval for picked minus deployed: resample subjects over the held-out latencies
    ids, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed + 1)
    M = np.array([np.bincount(rng.integers(0, ids.size, ids.size), minlength=ids.size)
                  for _ in range(2000)])
    W = M[:, inv] * w
    W = W / W.sum(1, keepdims=True)
    dd = np.minimum(lat_pick, horizon) - np.minimum(lat_dep, horizon)
    dh = np.isfinite(lat_pick).astype(float) - np.isfinite(lat_dep)
    return {"picked": pick, "delay_picked": f(lat_pick), "delay_deployed": f(lat_dep),
            "hit_picked": g(lat_pick), "hit_deployed": g(lat_dep),
            "delay_diff_ci": np.percentile(W @ dd, [2.5, 97.5]).tolist(),
            "hit_diff_ci": np.percentile(W @ dh, [2.5, 97.5]).tolist()}


def curve(tr, horizon=55.0, norm="z", fa=FA):
    ev = evaluate(tr, norm, fa, horizon)
    g = np.arange(0.0, horizon + 0.25, 0.25)
    w = ev["w"] / ev["w"].sum()
    return g.tolist(), [float(w[ev["lat"] <= x + 1e-9].sum()) for x in g]


def rate_curve(tr, norm="z", horizon=HORIZON):
    fas = np.array([0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    return fas.tolist(), [summary(evaluate(tr, norm, f, horizon), horizon) for f in fas]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=list(DATASETS))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(RES, "heldout_grid.json"))
    args = p.parse_args()
    ref, out = "lbr 4/1/3", {}
    for ds in args.datasets:
        tr = dataset_traces(ds)
        names, D, H = bootstrap(tr, n=args.boot)
        j0 = names.index(ref)
        ci = lambda x: np.percentile(x, [2.5, 97.5]).tolist()                    # noqa: E731
        o = {"settings": {}, "robustness": {}, "nested": nested(tr)}
        for j, nm in enumerate(names):
            c = nm.split()[1].split("/")
            o["settings"][nm] = {
                "budget": budget(*map(float, c)), **summary(evaluate(tr[nm])),
                "delay_ci": ci(D[j]), "hit_ci": ci(H[j]),
                "delay_minus_deployed_ci": ci(D[j] - D[j0]), "hit_minus_deployed_ci": ci(H[j] - H[j0]),
                "curve": curve(tr[nm])}
        rank = lambda q: {n: i + 1 for i, n in enumerate(sorted(q, key=q.get))}  # noqa: E731
        R = np.argsort(np.argsort(D, axis=0), axis=0) + 1
        o["deployed_rank"] = rank({n: v["delay"] for n, v in o["settings"].items()})[ref]
        o["deployed_rank_ci"] = ci(R[j0])
        trh = dataset_traces(ds, hold=0.5)
        for lab, t, norm, fa, hz in (("main", tr, "z", .05, 30.), ("fa10", tr, "z", .1, 30.),
                                     ("fa20", tr, "z", .2, 30.), ("horizon55", tr, "z", .05, 55.),
                                     ("shift", tr, "shift", .05, 30.), ("hold0.5", trh, "z", .05, 30.)):
            s = {n: summary(evaluate(v, norm, fa, hz), hz) for n, v in t.items()}
            q = rank({n: v["delay"] for n, v in s.items()})
            b = min(q, key=q.get)
            o["robustness"][lab] = {"best": b, "best_score": s[b], "deployed_score": s[ref],
                                    "deployed_rank": q[ref], "top10": sorted(q, key=q.get)[:10],
                                    "delays": {n: v["delay"] for n, v in s.items()}}
        for nm in {ref, "alpha 4/1/3", "lbr 1/0.25/1", "lbr 1/0.25/0.25", "alpha 1/0.25/0.25",
                   o["robustness"]["main"]["best"]}:
            o.setdefault("rate_curves", {})[nm] = rate_curve(tr[nm])
        out[ds] = o
        m = o["robustness"]["main"]
        print(f"{ds}: {o['settings'][ref]['n_changes']} changes, {o['settings'][ref]['n_subjects']} "
              f"subjects; best {m['best']} delay {m['best_score']['delay']:.1f} hit "
              f"{m['best_score']['hit']:.2f}; deployed delay {m['deployed_score']['delay']:.1f} hit "
              f"{m['deployed_score']['hit']:.2f} rank {o['deployed_rank']} CI {o['deployed_rank_ci']}",
              flush=True)
    json.dump(out, open(args.out, "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
