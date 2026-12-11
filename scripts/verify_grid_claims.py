"""Checks every grid-sweep number planned for the IEEE version against the saved JSONs.

Each claim: (id, description, function returning the value, expected, tolerance).
Run: python scripts/verify_grid_claims.py [results/public]  -> prints PASS/FAIL per claim; exit 1 on any FAIL.
Add a claim here before a new grid number goes into the paper.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from miss_analysis import analyse  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "public")
G = {k: json.load(open(os.path.join(D, f"grid_{k}.json"))) for k in
     ("eegbci_af", "eegbci_tp", "heroic_tp", "heroic_af", "synth")}
M = {k: analyse(os.path.join(D, f"grid_{k}.json")) for k in G}
A, L = "alpha 4/1/3", "lbr 4/1/3"

def beats_mid(k, ref): return sum(v[ref] for n, v in G[k]["beats_reference_on_medians"].items() if n != ref)
def beats_fa(k, ref): return sum(v[ref] for n, v in G[k]["beats_reference_fa"].items() if n != ref)
def ss(k, n, key): return G[k]["subject_summary"][n][key]["median"]

CLAIMS = [
    ("G01", "EEGBCI AF settings beating alpha ref, midpoint rule", lambda: beats_mid("eegbci_af", A), 87, 0),
    ("G02", "EEGBCI AF settings beating lbr ref, midpoint rule", lambda: beats_mid("eegbci_af", L), 82, 0),
    ("G03", "EEGBCI AF beating alpha ref at 5% FA", lambda: beats_fa("eegbci_af", A), 49, 0),
    ("G04", "EEGBCI AF beating lbr ref at 5% FA", lambda: beats_fa("eegbci_af", L), 18, 0),
    ("G05", "EEGBCI TP beating alpha / lbr ref at 5% FA", lambda: (beats_fa("eegbci_tp", A), beats_fa("eegbci_tp", L)), (10, 1), 0),
    ("G06", "HEROIC TP beating alpha / lbr ref at 5% FA", lambda: (beats_fa("heroic_tp", A), beats_fa("heroic_tp", L)), (57, 62), 0),
    ("G07", "Synthetic beating alpha / lbr ref at 5% FA", lambda: (beats_fa("synth", A), beats_fa("synth", L)), (2, 24), 0),
    ("G08", "EEGBCI AF lbr ref midpoint latency (s)", lambda: ss("eegbci_af", L, "detect"), 4.50, 0.005),
    ("G09", "EEGBCI AF lbr ref R", lambda: ss("eegbci_af", L, "R"), 2.40, 0.005),
    ("G10", "EEGBCI AF lbr ref penalised latency (s)", lambda: M["eegbci_af"]["refs"][L]["ref"]["detect_pen"], 5.00, 0.005),
    ("G11", "EEGBCI AF settings beating lbr ref with misses = 55 s", lambda: M["eegbci_af"]["refs"][L]["beats_pen"], 0, 0),
    ("G12", "EEGBCI TP settings beating lbr ref with misses = 55 s", lambda: M["eegbci_tp"]["refs"][L]["beats_pen"], 0, 0),
    ("G13", "HEROIC TP settings beating lbr ref with misses = 55 s", lambda: M["heroic_tp"]["refs"][L]["beats_pen"], 16, 0),
    ("G14", "HEROIC TP lbr 2/1/1 penalised latency (s)", lambda: M["heroic_tp"]["configs"]["lbr 2/1/1"]["detect_pen"], 7.47, 0.01),
    ("G15", "HEROIC TP lbr ref penalised latency (s)", lambda: M["heroic_tp"]["refs"][L]["ref"]["detect_pen"], 9.72, 0.01),
    ("G16", "Settings with pooled miss <= 0.10 (EEGBCI AF, EEGBCI TP, HEROIC TP, HEROIC AF, synth)",
     lambda: tuple(M[k]["refs"][L]["n_settings_pass_cap"] for k in ("eegbci_af", "eegbci_tp", "heroic_tp", "heroic_af", "synth")),
     (4, 2, 11, 0, 9), 0),
    ("G17", "Subjects: EEGBCI, HEROIC", lambda: (G["eegbci_af"]["n_subjects"], G["heroic_tp"]["n_subjects"]), (109, 13), 0),
]

bad = 0
for cid, desc, f, exp, tol in CLAIMS:
    got = f()
    ok = np.allclose(np.atleast_1d(got), np.atleast_1d(exp), atol=tol, rtol=0)
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {cid} {desc}: {got} (expected {exp})")
print(f"\n{len(CLAIMS) - bad}/{len(CLAIMS)} pass")
sys.exit(1 if bad else 0)
