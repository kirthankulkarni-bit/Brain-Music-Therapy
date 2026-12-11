"""
estimator_grid.py - full grid over window, hop, smoothing and index, on public data.

Extends scripts/estimator_sweep_public.py (which compares 10 hand-picked configurations
on alpha power) to the full grid the journal reframe asks for:

  W    window length    1, 2, 4 s
  H    hop              0.25, 0.5, 1 s           (H <= W)
  tau  smoother         0.25, 0.5, 1, 2, 3 s
  index                 alpha   log10 alpha power, smoothed in linear power
                                (what estimator_sweep_public.py scores)
                        lbr     log10(beta/alpha), smoothed in the log domain
                                (what the deployed system actually feeds the controller).
                                Scored sign-flipped, as log10(alpha/beta), so that d and R
                                are positive for both indices and directly comparable.

A fast detection latency means little if the estimator also "detects" before anything has
happened. So every configuration also gets a false-alarm rate: the same midpoint, direction
and hold rule as the detection score, applied to the 30 s BEFORE each transition (outside
the edge guard). It is the fraction of transitions whose pre-transition stretch already
contains a crossing that holds. The noisiest settings detect fast partly by chance, and
this number shows it.

Because the midpoint rule lets low-d settings "detect" by chance, the script also reports
detection latency at a FIXED false-alarm rate (default 5%), the standard way to compare
change detectors. For each transition the estimator output is z-scored against the
pre-transition stretch (its mean and SD, sign set so the expected change is upward), and
held for the hold time (the lowest value over the next `hold` seconds). One threshold per
configuration is set at the 95th percentile, across all transitions, of the largest held
z in the 30 s before the transition (outside the edge guard). Detection latency is then
the first time after the transition that the held z reaches that threshold, and a
transition that never reaches it within 55 s counts as a miss. Fields: detect_fa,
miss_fa, theta_fa. (v3: v2 rescaled by the step size instead of the pre-transition SD,
which blew up the threshold for transitions with small steps and missed nearly all.)

Every window goes through the deployed FeatureExtractor, and every configuration is
scored with estimator_sweep_public.score(), so detection latency (0.5 s hold rule), d,
ind/min and R mean exactly what they mean in the paper. Nothing in either existing
script is changed.

Features are extracted once per (W, H) and every tau is applied afterwards, so the run
costs 9 extraction passes per session, not 90.

Output: per-session scores, session and subject medians, the latency/R Pareto frontier
(on medians), and for each configuration whether it beats each deployed reference
(alpha 4/1/3 and lbr 4/1/3) on both median detection latency and median R.

Usage:
    python scripts/estimator_grid.py --source eegbci --pair AF7 AF8 --out results/public/grid_eegbci_af.json
    python scripts/estimator_grid.py --source eegbci --pair TP9 TP10 --out results/public/grid_eegbci_tp.json
    python scripts/estimator_grid.py --source heroic --pair TP9 TP10 --out results/public/grid_heroic_tp.json
    python scripts/estimator_grid.py --source heroic --pair AF7 AF8 --out results/public/grid_heroic_af.json
    python scripts/estimator_grid.py --source synthetic --seeds 50 --out results/public/grid_synth.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from eeg_features import FeatureConfig, FeatureExtractor  # noqa: E402
from estimator_sweep_public import (EDGE_GUARD_S, HOLD_S, detect, phase_at, score,  # noqa: E402
                                    summarise, transitions)
from public_data import sessions, site  # noqa: E402

WINDOWS = (1.0, 2.0, 4.0)
HOPS = (0.25, 0.5, 1.0)
TAUS = (0.25, 0.5, 1.0, 2.0, 3.0)
INDICES = ("alpha", "lbr")
DEPLOYED = (4.0, 1.0, 3.0)
KEYS = ("detect", "detect_h0", "d", "rho", "ind_min", "R", "false_alarm", "detect_fa", "miss_fa")
FA_RATE = 0.05


def name_of(index, w, h, tau):
    return f"{index} {w:g}/{h:g}/{tau:g}"


def configs():
    for index, w, h, tau in itertools.product(INDICES, WINDOWS, HOPS, TAUS):
        if h <= w:
            yield index, w, h, tau


def extract(sess, pair, w, h):
    """Times and raw (unsmoothed) alpha power and log10(beta/alpha) per valid window."""
    fs = sess["fs"]
    cfg = FeatureConfig(sampling_rate=fs, window_seconds=w, hop_seconds=h,
                        channels=sess["channels"], frontal_channels=pair)
    ex = FeatureExtractor(cfg)
    nw, nh = cfg.window_samples, cfg.hop_samples
    chans = sess["chans"]
    t, a, r = [], [], []
    for s0 in range(0, chans.shape[1] - nw + 1, nh):
        f = ex.extract(chans[:, s0:s0 + nw])
        if f.valid and np.isfinite(f.alpha) and f.alpha > 0 and np.isfinite(f.log_beta_alpha):
            t.append((s0 + nw) / fs)
            a.append(f.alpha)
            r.append(f.log_beta_alpha)
    return np.asarray(t), np.asarray(a), np.asarray(r)


def smooth(v, h, tau):
    """One-pole smoother primed on the first value, as in estimator_sweep_public.windowed."""
    a = 1.0 - np.exp(-h / tau)
    out = np.empty_like(v)
    acc = v[0]
    for i, x in enumerate(v):
        acc += a * (x - acc)
        out[i] = acc
    return out


def false_alarm(t, y, timeline, hold):
    """Fraction of transitions whose 30 s run-up already holds a midpoint crossing.

    Mirrors score(): same log10, same pre/post means, same midpoint and direction, same
    hold rule, but searched over [tt - 30, tt - EDGE_GUARD_S] where nothing has changed.
    """
    if t.size < 10:
        return float("nan")
    y = np.log10(np.maximum(y, 1e-12))
    labels = np.array([phase_at(timeline, tt) or "" for tt in t])
    hits = []
    for tt, frm, to in transitions(timeline):
        pre = y[(t > tt - 40) & (t < tt - EDGE_GUARD_S) & (labels == frm)]
        post = y[(t > tt + EDGE_GUARD_S) & (t < tt + 55) & (labels == to)]
        if pre.size < 3 or post.size < 3:
            continue
        mid = (pre.mean() + post.mean()) / 2.0
        seg = (t > tt - 30) & (t < tt - EDGE_GUARD_S) & (labels == frm)
        st, sy = t[seg], y[seg]
        if not st.size:
            continue
        crossed = sy > mid if post.mean() > pre.mean() else sy < mid
        hits.append(detect(st, crossed, hold) is not None)
    return float(np.mean(hits)) if hits else float("nan")


def held_min(t, u, hold):
    """Lowest value over [t_k, t_k + hold) for each k, NaN where the series ends too soon."""
    out = np.full(u.size, np.nan)
    j = 0
    for k in range(u.size):
        j = max(j, k)
        while j < u.size and t[j] < t[k] + hold:
            j += 1
        if j < u.size:                       # a later sample exists, so the hold is covered
            out[k] = u[k:j].min() if j > k else u[k]
    return out


def transition_traces(t, y, timeline, hold):
    """Per transition: (largest held value in the 30 s run-up, times after tt, held values).

    y is z-scored against the pre-transition stretch, signed so the expected change is up.
    """
    if t.size < 10:
        return []
    y = np.log10(np.maximum(y, 1e-12))
    labels = np.array([phase_at(timeline, tt) or "" for tt in t])
    out = []
    for tt, frm, to in transitions(timeline):
        pre = y[(t > tt - 40) & (t < tt - EDGE_GUARD_S) & (labels == frm)]
        post = y[(t > tt + EDGE_GUARD_S) & (t < tt + 55) & (labels == to)]
        sd = pre.std(ddof=1) if pre.size > 2 else 0.0
        if pre.size < 3 or post.size < 3 or post.mean() == pre.mean() or not sd > 0:
            continue
        u = np.sign(post.mean() - pre.mean()) * (y - pre.mean()) / sd
        before = (t > tt - 30) & (t < tt - EDGE_GUARD_S) & (labels == frm)
        after = (t > tt) & (t < tt + 55) & (labels == to)
        hb = held_min(t[before], u[before], hold)
        ha = held_min(t[after], u[after], hold)
        null = float(np.nanmax(hb)) if np.isfinite(hb).any() else float("nan")
        out.append((null, t[after] - tt, ha))
    return out


def fixed_fa(traces_by_session, rate=FA_RATE):
    """Threshold at the (1 - rate) quantile of run-up maxima; latency and miss per session."""
    nulls = [n for tr in traces_by_session for n, _, _ in tr if np.isfinite(n)]
    if len(nulls) < 5:
        return float("nan"), [(float("nan"), float("nan"))] * len(traces_by_session)
    theta = float(np.quantile(nulls, 1.0 - rate))
    per = []
    for tr in traces_by_session:
        lats, misses = [], []
        for _, rel, held in tr:
            hit = np.flatnonzero(np.nan_to_num(held, nan=-np.inf) >= theta)
            if hit.size:
                lats.append(float(rel[hit[0]]))
                misses.append(0.0)
            else:
                misses.append(1.0)
        per.append((float(np.median(lats)) if lats else float("nan"),
                    float(np.mean(misses)) if misses else float("nan")))
    return theta, per


def score_config(t, alpha, lbr, index, h, tau, timeline, hold):
    if t.size < 10:
        out = score(np.array([]), np.array([]), timeline, (hold, 0.0))
        out["false_alarm"] = float("nan")
        return out, []
    if index == "alpha":
        y = smooth(alpha, h, tau)                 # score() takes log10 itself
    else:
        y = 10.0 ** -smooth(lbr, h, tau)          # score() log10s it to log10(alpha/beta)
    out = score(t, y, timeline, (hold, 0.0))
    out["false_alarm"] = false_alarm(t, y, timeline, hold)
    return out, transition_traces(t, y, timeline, hold)


def pareto(points):
    """Names on the frontier: no other point is both faster (lower detect) and higher R."""
    out = []
    for n, (dt, r) in points.items():
        if not (np.isfinite(dt) and np.isfinite(r)):
            continue
        dominated = any(np.isfinite(d2) and np.isfinite(r2) and d2 <= dt and r2 >= r
                        and (d2 < dt or r2 > r) for m, (d2, r2) in points.items() if m != n)
        if not dominated:
            out.append(n)
    return sorted(out, key=lambda n: points[n][0])


def run(source, pair_names, seeds, ratio, hold, subjects=None):
    per = {name_of(*c): [] for c in configs()}
    traces = {name_of(*c): [] for c in configs()}
    subject_of = {}
    t0 = time.time()
    for k, sess in enumerate(sessions(source, seeds=seeds, ratio=ratio, subjects=subjects)):
        pair = tuple(site(p, source) for p in pair_names)
        subject_of[sess["name"]] = sess.get("subject", sess["name"])
        for w, h in itertools.product(WINDOWS, HOPS):
            if h > w:
                continue
            t, a, r = extract(sess, pair, w, h)
            for index in INDICES:
                for tau in TAUS:
                    s, tr = score_config(t, a, r, index, h, tau, sess["timeline"], hold)
                    s["detect"] = s.pop(f"detect_h{hold:g}")
                    per[name_of(index, w, h, tau)].append({"session": sess["name"], **s})
                    traces[name_of(index, w, h, tau)].append(tr)
        print(f"  {k + 1:4d} {sess['name']:<40} {time.time() - t0:7.0f} s", end="\r", flush=True)
    print()

    thetas = {}
    for n in per:
        theta, fa = fixed_fa(traces[n])
        thetas[n] = theta
        for row, (lat, miss) in zip(per[n], fa):
            row["detect_fa"], row["miss_fa"] = lat, miss

    session_summary = {n: {k: summarise(rows, k) for k in KEYS} for n, rows in per.items()}

    subject_summary = {}
    for n, rows in per.items():
        by = {}
        for row in rows:
            by.setdefault(subject_of[row["session"]], []).append(row)
        subject_summary[n] = {}
        for k in KEYS:
            meds = []
            for rs in by.values():
                v = np.asarray([x[k] for x in rs], dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    meds.append({"x": float(np.median(v))})
            subject_summary[n][k] = summarise(meds, "x")

    # Quote subject medians (equal to session medians when each subject has one session).
    med = {n: (s["detect"]["median"] if s["detect"]["median"] is not None else np.nan,
               s["R"]["median"] if s["R"]["median"] is not None else np.nan)
           for n, s in subject_summary.items()}
    med_fa = {n: (s["detect_fa"]["median"] if s["detect_fa"]["median"] is not None else np.nan,
                  s["R"]["median"] if s["R"]["median"] is not None else np.nan)
              for n, s in subject_summary.items()}
    refs = {idx: name_of(idx, *DEPLOYED) for idx in INDICES}
    beats_fa = {n: {ref: bool(np.all(np.isfinite([dt, r, *med_fa[ref]]))
                               and dt < med_fa[ref][0] and r > med_fa[ref][1])
                    for ref in refs.values()} for n, (dt, r) in med_fa.items()}
    beats = {}
    for n, (dt, r) in med.items():
        beats[n] = {}
        for idx, ref in refs.items():
            rd, rr = med[ref]
            beats[n][ref] = bool(np.isfinite(dt) and np.isfinite(r) and dt < rd and r > rr)
    per_session_beats = {}
    for n in per:
        per_session_beats[n] = {}
        for ref in refs.values():
            wins = [a["detect"] < b["detect"] and a["R"] > b["R"]
                    for a, b in zip(per[n], per[ref])
                    if np.all(np.isfinite([a["detect"], b["detect"], a["R"], b["R"]]))]
            per_session_beats[n][ref] = {"fraction": float(np.mean(wins)) if wins else None,
                                         "n": len(wins)}

    return {
        "source": source, "pair": list(pair_names), "hold_s": hold,
        "ratio": ratio if source == "synthetic" else None,
        "grid": {"W": WINDOWS, "H": HOPS, "tau": TAUS, "index": INDICES},
        "n_sessions": len(subject_of), "n_subjects": len(set(subject_of.values())),
        "subject_of": subject_of,
        "references": refs,
        "fa_rate": FA_RATE,
        "theta_fa": thetas,
        "pareto_all": pareto(med),
        "pareto_by_index": {idx: pareto({n: v for n, v in med.items() if n.startswith(idx + " ")})
                            for idx in INDICES},
        "beats_reference_on_medians": beats,
        "pareto_fa": pareto(med_fa),
        "beats_reference_fa": beats_fa,
        "per_session_beats": per_session_beats,
        "subject_summary": subject_summary,
        "session_summary": session_summary,
        "per_session": per,
    }


def print_table(res):
    ss = res["subject_summary"]
    print(f"\n  {res['source']} {'/'.join(res['pair'])}: {res['n_sessions']} sessions, "
          f"{res['n_subjects']} subjects, hold {res['hold_s']:g} s (subject medians)")
    print(f"  {'config':<22}{'detect':>8}{'d':>7}{'ind/min':>9}{'R':>7}{'false':>7}"
          f"{'det@5%':>8}{'miss':>6}  frontier")
    front = set(res["pareto_all"])
    rows = sorted(ss, key=lambda n: (ss[n]["detect"]["median"] or 1e9))
    for n in rows:
        m = {k: (v["median"] if v["median"] is not None else float("nan")) for k, v in ss[n].items()}
        tag = "*" if n in front else ""
        if n in res["references"].values():
            tag += " <- deployed setting"
        print(f"  {n:<22}{m['detect']:>7.2f}s{m['d']:>7.2f}{m['ind_min']:>9.1f}{m['R']:>7.2f}"
              f"{m['false_alarm']:>7.2f}{m['detect_fa']:>7.2f}s{m['miss_fa']:>6.2f}  {tag}")
    for ref in res["references"].values():
        k = sum(v[ref] for n, v in res["beats_reference_on_medians"].items())
        print(f"  configurations beating {ref} on both medians: {k} of {len(ss) - 1}")
    print(f"  Pareto frontier ({len(front)}): {', '.join(res['pareto_all'])}")
    for ref in res["references"].values():
        k = sum(v[ref] for n, v in res["beats_reference_fa"].items())
        print(f"  at {res['fa_rate']:.0%} false alarms, configurations beating {ref}: {k} of {len(ss) - 1}")
    print(f"  Pareto frontier at {res['fa_rate']:.0%} false alarms ({len(res['pareto_fa'])}): "
          f"{', '.join(res['pareto_fa'])}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--source", choices=["eegbci", "synthetic", "heroic"], required=True)
    p.add_argument("--pair", nargs=2, default=["AF7", "AF8"])
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--ratio", type=float, default=1.34)
    p.add_argument("--hold", type=float, default=HOLD_S)
    p.add_argument("--subjects", type=int, nargs="*", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    res = run(args.source, args.pair, args.seeds, args.ratio, args.hold, args.subjects)
    print_table(res)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
