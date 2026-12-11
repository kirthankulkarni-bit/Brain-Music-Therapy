"""Miss-aware version of the 5% false-alarm comparison, computed from saved grid JSONs.

Two rules, both applied to the deployed reference too:
  cap:     a setting counts only if its pooled miss rate is <= CAP (default 0.10).
  penalty: per session, latency = (1 - miss) * detect_fa + miss * 55 s.
           Exact for sessions with 2 transitions (EEGBCI: median of 2 = mean);
           an approximation where sessions have more transitions (HEROIC, synthetic).
Subject medians, then the median across subjects, as in estimator_grid.py.
Usage: python scripts/miss_analysis.py results/public/grid_*.json [--out summary.json]
"""
import json, sys
import numpy as np

CAP, MISS_S = 0.10, 55.0

def subj_median(rows, subject_of, f):
    by = {}
    for r in rows:
        v = f(r)
        if v is not None and np.isfinite(v):
            by.setdefault(subject_of[r["session"]], []).append(v)
    meds = [np.median(v) for v in by.values()]
    return float(np.median(meds)) if meds else float("nan")

def penal(r):
    m, d = r["miss_fa"], r["detect_fa"]
    if m is None or not np.isfinite(m):
        return None
    if m >= 1.0:
        return MISS_S
    return (1 - m) * d + m * MISS_S

def analyse(path):
    g = json.load(open(path))
    so, per = g["subject_of"], g["per_session"]
    res = {}
    for n, rows in per.items():
        miss = [r["miss_fa"] for r in rows if r["miss_fa"] is not None and np.isfinite(r["miss_fa"])]
        res[n] = {"miss_pooled": float(np.mean(miss)) if miss else float("nan"),
                  "detect_fa": subj_median(rows, so, lambda r: r["detect_fa"]),
                  "detect_pen": subj_median(rows, so, penal),
                  "R": subj_median(rows, so, lambda r: r["R"])}
    out = {"file": path.split("/")[-1], "n_subjects": g["n_subjects"], "configs": res, "refs": {}}
    for ref in g["references"].values():
        rr = res[ref]
        cap_ok = rr["miss_pooled"] <= CAP
        beats_cap = [n for n, v in res.items() if n != ref and v["miss_pooled"] <= CAP
                     and v["detect_fa"] < rr["detect_fa"] and v["R"] > rr["R"]]
        beats_pen = [n for n, v in res.items() if n != ref
                     and v["detect_pen"] < rr["detect_pen"] and v["R"] > rr["R"]]
        n_cap = sum(v["miss_pooled"] <= CAP for v in res.values())
        best = sorted(res.items(), key=lambda kv: kv[1]["detect_pen"])[:3]
        out["refs"][ref] = {"ref": rr, "ref_passes_cap": bool(cap_ok), "n_settings_pass_cap": int(n_cap),
                            "beats_cap": len(beats_cap), "beats_pen": len(beats_pen),
                            "beats_pen_list": sorted(beats_pen, key=lambda n: res[n]["detect_pen"]),
                            "fastest_pen": [(n, v["detect_pen"], v["R"], v["miss_pooled"]) for n, v in best]}
    return out

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    allres = []
    for p in args:
        if p == outp: continue
        o = analyse(p); allres.append(o)
        print(f"\n{o['file']} ({o['n_subjects']} subjects)")
        for ref, r in o["refs"].items():
            x = r["ref"]
            print(f"  ref {ref}: det@5% {x['detect_fa']:.2f}s  miss {x['miss_pooled']:.2f}  "
                  f"penalised {x['detect_pen']:.2f}s  R {x['R']:.2f}")
            print(f"    settings with miss<=0.10: {r['n_settings_pass_cap']}/90 (ref passes: {r['ref_passes_cap']}); "
                  f"beat ref under cap: {r['beats_cap']}; beat ref with 55 s penalty: {r['beats_pen']}")
            print("    fastest penalised: " + "; ".join(f"{n} {d:.2f}s R {R:.2f} miss {m:.2f}" for n, d, R, m in r["fastest_pen"]))
    if outp:
        json.dump(allres, open(outp, "w"), indent=1)
