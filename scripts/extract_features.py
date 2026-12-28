"""
extract_features.py - unsmoothed band-power series for every (window, hop), saved once.

The grid in estimator_grid.py re-reads the raw EEG every time a scoring rule changes. This
script runs the deployed FeatureExtractor over each public session once and saves the
unsmoothed alpha power and log10(beta/alpha) of every valid window, so that every scoring
rule in scripts/heldout_grid.py runs from one small file.

EEGBCI sessions here are NOT the 30/60/30 s splice of public_data.eegbci_session. Each
subject gives two sessions with a full 60 s before the change:
    rise   eyes-open run 0-60 s,   then eyes-closed run 0-60 s
    fall   eyes-closed run 0-60 s, then eyes-open run 0-60 s
A full minute before the change leaves room for a baseline and a SEPARATE stretch in which
to measure false alarms.  HEROIC sessions already have ~61 s before their real transition.

Output: one .npz per source with, for session i, channel pair p and key "W_H":
    t_i_p_W_H, a_i_p_W_H (alpha power, uV^2), r_i_p_W_H (log10 beta/alpha)
plus a JSON string "meta" holding names, subjects, timelines and the rejected fraction.

Usage:
    python scripts/extract_features.py --source eegbci --out results/public/features_eegbci.npz
    python scripts/extract_features.py --source heroic --out results/public/features_heroic.npz
    python scripts/extract_features.py --source synthetic --out results/public/features_synth.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from eeg_features import FeatureConfig, FeatureExtractor  # noqa: E402
from public_data import (EC, EEGBCI_CHANNELS, EEGBCI_FS, EEGBCI_SUBJECTS, EO, Session,  # noqa: E402
                         _join, eegbci_runs, sessions, site, synthetic_session)

WINDOWS = (1.0, 2.0, 4.0)
HOPS = (0.25, 0.5, 1.0)
PAIRS = {"AF": ("AF7", "AF8"), "TP": ("TP9", "TP10")}


def eegbci_60():
    n = int(60 * EEGBCI_FS)
    for s in EEGBCI_SUBJECTS:
        eo, ec = eegbci_runs(s)
        for kind, first, second, a, b in (("rise", eo, ec, EO, EC), ("fall", ec, eo, EC, EO)):
            x = _join([first[:, :n], second[:, :n]], EEGBCI_FS)
            # _join overlaps the parts by the 50 ms fade, so the change sits at 60 - 0.05 s.
            tt = 60.0 - 0.05
            yield Session(chans=x, fs=EEGBCI_FS, channels=EEGBCI_CHANNELS,
                          name=f"S{s:03d}-{kind}", subject=f"S{s:03d}",
                          timeline=[(0.0, a), (tt, b), (x.shape[1] / EEGBCI_FS, None)])


def source_sessions(source, seeds, ratio):
    if source == "eegbci":
        return eegbci_60()
    if source == "synthetic":
        return (synthetic_session(k, ratio) for k in range(seeds))
    return sessions(source)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--source", choices=["eegbci", "heroic", "synthetic"], required=True)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--ratio", type=float, default=1.34)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    arrays, meta = {}, []
    for i, s in enumerate(source_sessions(args.source, args.seeds, args.ratio)):
        rec = {"name": s["name"], "subject": s.get("subject", s["name"]),
               "timeline": s["timeline"], "fs": s["fs"], "rejected": {}}
        for pk, names in PAIRS.items():
            if args.source == "synthetic" and pk == "TP":
                continue
            pair = tuple(site(q, args.source) for q in names)
            for w, h in itertools.product(WINDOWS, HOPS):
                cfg = FeatureConfig(sampling_rate=s["fs"], window_seconds=w, hop_seconds=h,
                                    channels=s["channels"], frontal_channels=pair)
                ex = FeatureExtractor(cfg)
                nw, nh = cfg.window_samples, cfg.hop_samples
                t, a, r, tot = [], [], [], 0
                for s0 in range(0, s["chans"].shape[1] - nw + 1, nh):
                    tot += 1
                    f = ex.extract(s["chans"][:, s0:s0 + nw])
                    if f.valid and f.alpha > 0 and np.isfinite(f.log_beta_alpha):
                        t.append((s0 + nw) / s["fs"])
                        a.append(f.alpha)
                        r.append(f.log_beta_alpha)
                key = f"{i}_{pk}_{w:g}_{h:g}"
                arrays["t_" + key] = np.asarray(t, dtype=np.float32)
                arrays["a_" + key] = np.asarray(a, dtype=np.float32)
                arrays["r_" + key] = np.asarray(r, dtype=np.float32)
                rec["rejected"][f"{pk}_{w:g}_{h:g}"] = 1 - len(t) / max(tot, 1)
        meta.append(rec)
        print(f"  {i + 1:4d} {s['name']}", end="\r", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, meta=np.array(json.dumps(meta)), **arrays)
    print(f"\n  {len(meta)} sessions, {len({m['subject'] for m in meta})} subjects -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
