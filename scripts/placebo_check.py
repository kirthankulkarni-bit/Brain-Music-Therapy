"""
placebo_check.py - does the "5% false alarms" threshold of estimator_grid.py give 5%?

A no-change control for the matched rule. Each unspliced PhysioNet baseline run is one minute
in ONE state. We place a pseudo-change at 30 s, where nothing happens, and apply the matched
rule exactly as estimator_grid.py does (same functions: z-score on t < 22 s, 0.5 s hold, one
threshold per setting at the 95th percentile of the run-up maxima). Any "detection" after 30 s
is a false alarm. The search covers 22 s, the same length as the run-up that set the threshold,
so a rule that held 5% would fire in 5% of runs.

The only departure: the direction of the pseudo-change is the known one for that state (alpha
up out of eyes open, down out of eyes closed), since there is no real change to read it from.

Usage: python scripts/placebo_check.py --pair AF7 AF8 --out results/public/placebo_af.json
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from estimator_grid import (HOPS, INDICES, TAUS, WINDOWS, extract, held_min, name_of,  # noqa: E402
                            smooth)
from estimator_sweep_public import EDGE_GUARD_S, HOLD_S  # noqa: E402
from public_data import EEGBCI_CHANNELS, EEGBCI_FS, EEGBCI_SUBJECTS, eegbci_runs, site  # noqa: E402

TT, SPAN = 30.0, 22.0


def one(args):
    s, pair_names = args
    pair = tuple(site(p, "eegbci") for p in pair_names)
    rows = []
    for state, run in zip(("open", "closed"), eegbci_runs(s)):
        sign = 1.0 if state == "open" else -1.0
        sess = {"fs": EEGBCI_FS, "channels": EEGBCI_CHANNELS, "chans": run[:, :int(60 * EEGBCI_FS)]}
        for w, h in itertools.product(WINDOWS, HOPS):
            t, a, r = extract(sess, pair, w, h)
            if t.size < 10:
                continue
            for index, tau in itertools.product(INDICES, TAUS):
                y = np.log10(smooth(a, h, tau)) if index == "alpha" else -smooth(r, h, tau)
                pre = y[t < TT - EDGE_GUARD_S]
                if pre.size < 3 or not pre.std(ddof=1) > 0:
                    continue
                u = sign * (y - pre.mean()) / pre.std(ddof=1)
                before = t < TT - EDGE_GUARD_S
                after = (t > TT) & (t < TT + SPAN + HOLD_S)
                hb, ha = held_min(t[before], u[before], HOLD_S), held_min(t[after], u[after], HOLD_S)
                if np.isfinite(hb).any() and np.isfinite(ha).any():
                    rows.append((name_of(index, w, h, tau), s, state,
                                 float(np.nanmax(hb)), float(np.nanmax(ha))))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, default=["AF7", "AF8"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with Pool(4) as pool:
        rows = [r for rs in pool.imap(one, [(s, a.pair) for s in EEGBCI_SUBJECTS]) for r in rs]
    out = {}
    for n in sorted({r[0] for r in rows}):
        pre = np.array([r[3] for r in rows if r[0] == n])
        post = np.array([r[4] for r in rows if r[0] == n])
        th = float(np.quantile(pre, 0.95))
        out[n] = {"n_runs": int(pre.size), "theta": th, "fa_runup": float((pre >= th).mean()),
                  "fa_placebo": float((post >= th).mean())}
    json.dump(out, open(a.out, "w"), indent=1)
    v = np.array([o["fa_placebo"] for o in out.values()])
    print(a.pair, "placebo false alarms: min %.3f median %.3f max %.3f" % (v.min(), np.median(v), v.max()))


if __name__ == "__main__":
    main()
