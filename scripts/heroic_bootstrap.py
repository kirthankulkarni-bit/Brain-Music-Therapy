"""
heroic_bootstrap.py - how firm are the Muse results with 13 subjects?

Resamples subjects (not sessions) with replacement and recomputes each headline Muse
result exactly as the paper states it: subject medians first, then the median across
subjects. Reads only the JSON written by estimator_sweep_public.py --source heroic,
heroic_analyses.py and tp_index.py, so it needs no EEG.

  dominance   in what fraction of resamples does every alternative still beat the
              deployed estimator on both detection latency and information rate?
  alpha       95% intervals for the eyes-closed alpha ratio at AF7/AF8 and TP9/TP10,
              and for the within-subject difference between them
  emg         95% intervals for the index-gamma coupling at each pair, and the difference

Percentile intervals, 10 000 resamples, fixed seed.

Usage:
    python scripts/heroic_bootstrap.py --out results/public/heroic_bootstrap.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats as spstats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(_ROOT, "results", "public")
B = 10_000
SEED = 20261128


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def subject_table(sweep, key):
    """{config: {subject: median over that subject's sessions}} for one metric."""
    out = {}
    for name, rows in sweep["per_session"].items():
        by = {}
        for r in rows:
            v = r.get(key)
            if v is not None and np.isfinite(v):
                by.setdefault(sweep["subject_of"][r["session"]], []).append(v)
        out[name] = {s: float(np.median(v)) for s, v in by.items()}
    return out


def dominance(rng):
    sw = load("heroic_tp.json")
    dk = f"detect_h{sw['hold_s']:g}"
    det, rate = subject_table(sw, dk), subject_table(sw, "R")
    subjects = sorted(det["deployed"])
    alts = sw["alternatives"]

    def count(sample):
        def med(tab, name):
            v = [tab[name][s] for s in sample if s in tab[name]]
            return np.median(v) if v else np.nan
        bx, by = med(det, "deployed"), med(rate, "deployed")
        return sum(med(det, a) < bx and med(rate, a) > by for a in alts)

    observed = count(subjects)
    counts = np.array([count(rng.choice(subjects, len(subjects))) for _ in range(B)])
    retuned = "windowed 2/0.5/0.5"
    ratio = []
    for _ in range(B):
        smp = rng.choice(subjects, len(subjects))
        ratio.append(np.median([rate[retuned][s] for s in smp]) /
                     np.median([rate["deployed"][s] for s in smp]))
    return {"n_subjects": len(subjects), "n_alternatives": len(alts), "observed": int(observed),
            "fraction_all_dominate": float((counts == len(alts)).mean()),
            "fraction_at_least_8": float((counts >= len(alts) - 1).mean()),
            "count_ci": ci(counts),
            "retuned_over_deployed_R_ci": ci(ratio)}


def paired(rng, a, b):
    """Intervals for median(a), median(b) and the median within-subject difference b - a."""
    subjects = sorted(set(a) & set(b))
    A = np.array([a[s] for s in subjects])
    Bv = np.array([b[s] for s in subjects])
    idx = rng.integers(0, len(subjects), size=(B, len(subjects)))
    return subjects, A, Bv, idx


def alpha(rng):
    h = load("heroic_analyses.json")["alpha"]
    af = {s: np.log10(r) for s, r in h["AF7/AF8"]["per_subject_ratio"].items()}
    tp = {s: np.log10(r) for s, r in h["TP9/TP10"]["per_subject_ratio"].items()}
    subjects, A, T, idx = paired(rng, af, tp)
    return {"n_subjects": len(subjects),
            "af_ratio": float(10 ** np.median(A)),
            "af_ratio_ci": ci(10 ** np.median(A[idx], axis=1)),
            "tp_ratio": float(10 ** np.median(T)),
            "tp_ratio_ci": ci(10 ** np.median(T[idx], axis=1)),
            "tp_over_af": float(10 ** np.median(T - A)),
            "tp_over_af_ci": ci(10 ** np.median((T - A)[idx], axis=1)),
            "subjects_tp_above_af": int((T > A).sum()),
            "paired_wilcoxon_p": float(spstats.wilcoxon(T - A).pvalue)}


def emg(rng):
    t = load("tp_index.json")["heroic"]
    af, tp = t["AF7/AF8"]["emg_r_per_subject"], t["TP9/TP10"]["emg_r_per_subject"]
    subjects, A, T, idx = paired(rng, af, tp)
    return {"n_subjects": len(subjects),
            "af_r": float(np.median(A)), "af_r_ci": ci(np.median(A[idx], axis=1)),
            "tp_r": float(np.median(T)), "tp_r_ci": ci(np.median(T[idx], axis=1)),
            "af_minus_tp": float(np.median(A - T)),
            "af_minus_tp_ci": ci(np.median((A - T)[idx], axis=1)),
            "subjects_af_above_tp": int((A > T).sum()),
            "paired_wilcoxon_p": float(spstats.wilcoxon(A - T).pvalue)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(RES, "heroic_bootstrap.json"))
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    res = {"resamples": B, "seed": SEED,
           "dominance": dominance(rng), "alpha": alpha(rng), "emg": emg(rng)}
    d, a, e = res["dominance"], res["alpha"], res["emg"]
    print(f"  dominance: observed {d['observed']}/{d['n_alternatives']}; all dominate in "
          f"{d['fraction_all_dominate']:.1%} of resamples, >= {d['n_alternatives'] - 1} in "
          f"{d['fraction_at_least_8']:.1%}; count 95% CI {d['count_ci']}; retuned/deployed R "
          f"CI {np.round(d['retuned_over_deployed_R_ci'], 2).tolist()}")
    print(f"  alpha AF {a['af_ratio']:.2f}x {np.round(a['af_ratio_ci'], 2).tolist()}  TP "
          f"{a['tp_ratio']:.2f}x {np.round(a['tp_ratio_ci'], 2).tolist()}  TP/AF "
          f"{a['tp_over_af']:.2f}x {np.round(a['tp_over_af_ci'], 2).tolist()}  "
          f"({a['subjects_tp_above_af']}/{a['n_subjects']} subjects, paired p "
          f"{a['paired_wilcoxon_p']:.3f})")
    print(f"  emg AF {e['af_r']:.2f} {np.round(e['af_r_ci'], 2).tolist()}  TP {e['tp_r']:.2f} "
          f"{np.round(e['tp_r_ci'], 2).tolist()}  AF-TP {e['af_minus_tp']:.2f} "
          f"{np.round(e['af_minus_tp_ci'], 2).tolist()} ({e['subjects_af_above_tp']}/"
          f"{e['n_subjects']} subjects, paired p {e['paired_wilcoxon_p']:.3f})")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
