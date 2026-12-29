"""
verify_paper_claims.py - recompute the main results quoted in the paper from results/public/.

Each claim is (id, text as printed in the paper, value recomputed here and formatted the same way).
A claim passes when the recomputed text equals the printed text. With a LaTeX file as argument, the
printed text must also occur in that file.

Not covered: the recording counts in Section III-B (61, 25, 36), which come from loading the raw data,
and numbers cited from other papers.

Usage: python scripts/verify_paper_claims.py              recompute and compare, no other file needed
       python scripts/verify_paper_claims.py main.tex     also check that main.tex prints each value
       python scripts/verify_paper_claims.py --list       show every claim with its recomputed value
       python scripts/verify_paper_claims.py --table      print the LaTeX rows of the main table
"""
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout_grid as hg  # noqa: E402

js = lambda n: json.load(open(os.path.join(hg.RES, n)))                                  # noqa: E731
H = js("heldout_grid.json")
G = {d: js(f"grid_{d}.json")["subject_summary"] for d in H}
P = {k: js(f"placebo_{k}.json") for k in ("af", "tp")}
A, MU = js("analyses.json")["alpha"], js("heroic_analyses.json")["alpha"]
DEP, BEST = "lbr 4/1/3", "lbr 1/0.5/2"
AF = H["eegbci_af"]["settings"]
LABEL = {"eegbci_af": "PhysioNet AF7/AF8", "eegbci_tp": "PhysioNet T9/T10", "heroic_tp": "Muse~2 TP9/TP10",
         "heroic_af": "Muse~2 AF7/AF8", "synth": "Synthetic"}


def minus(x, d=1):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", "$-$")


def rows():
    out = []
    for d, o in H.items():
        S, ne = o["settings"], o["nested"]
        b = min(S, key=lambda n: S[n]["delay"])
        x, y = S[DEP], S[b]
        ci = lambda v: f"[{v[0]:.1f}, {v[1]:.1f}]"                                       # noqa: E731
        bi, bc = b.split()
        nm = (r"\lbr{} " if bi == "lbr" else "alpha ") + bc
        dd, dh = ne["delay_picked"] - ne["delay_deployed"], 100 * (ne["hit_picked"] - ne["hit_deployed"])
        out.append(f"{LABEL[d]} & {x['n_changes']} ({x['n_subjects']}) & {x['delay']:.1f} {ci(x['delay_ci'])} & "
                   f"{100 * x['hit']:.0f}\\% & {nm} & {y['delay']:.1f} {ci(y['delay_ci'])} & {100 * y['hit']:.0f}\\% & "
                   f"{minus(dd)} [{minus(ne['delay_diff_ci'][0])}, {minus(ne['delay_diff_ci'][1])}] & "
                   f"{minus(dh, 0)} [{minus(100 * ne['hit_diff_ci'][0], 0)}, {minus(100 * ne['hit_diff_ci'][1], 0)}] \\\\")
    return out


def rank(q, n):
    return 1 + sum(v < q[n] - 1e-12 for v in q.values())


mid = {d: {n: v["detect"]["median"] for n, v in G[d].items()} for d in G}
dly = {d: {n: v["delay"] for n, v in H[d]["settings"].items()} for d in H}
sep = {d: {n: v["d"]["median"] for n, v in G[d].items()} for d in G}
rho = lambda a, b: spearmanr([a[n] for n in b], [b[n] for n in b])[0]                    # noqa: E731
fa = {k: np.array([100 * o["fa_placebo"] for o in v.values()]) for k, v in P.items()}
byw = lambda w: np.median([100 * o["fa_placebo"] for n, o in P["af"].items() if n.split()[1].startswith(f"{w}/")])  # noqa: E731
tied = [n for n in mid["eegbci_af"] if mid["eegbci_af"][n] <= min(mid["eegbci_af"].values()) + 1e-9]
sig = [n for n in AF if AF[n]["delay_minus_deployed_ci"][1] < 0]
slow = [n for n in AF if AF[n]["delay_minus_deployed_ci"][0] > 0]
hit_at = lambda n, f: 100 * dict(zip(H["eegbci_af"]["rate_curves"][n][0],                # noqa: E731
                                     H["eegbci_af"]["rate_curves"][n][1]))[f]["hit"]
fa_at = lambda n, f: 100 * dict(zip(*H["eegbci_af"]["rate_curves"][n]))[f]["fa"]        # noqa: E731
FAS = H["eegbci_af"]["rate_curves"][BEST][0]
lead = lambda f: hit_at(BEST, f) - hit_at(DEP, f)                                        # noqa: E731
hopm = [np.mean([dly["eegbci_af"][n] for n in AF if n.split("/")[1] == h]) for h in ("0.25", "0.5", "1")]
TR = hg.dataset_traces("eegbci_af")


def split(n):
    ev = hg.evaluate(TR[n])
    h = lambda s: 100 * (ev["w"] * np.isfinite(ev["lat"]))[ev["sign"] == s].sum() / ev["w"][ev["sign"] == s].sum()  # noqa: E731
    return h(1), h(-1), float(np.median(ev["lat"][np.isfinite(ev["lat"])]))


sb, sd = split(BEST), split(DEP)
rob = H["eegbci_af"]["robustness"]
ne = {d: H[d]["nested"] for d in H}
gain = lambda d: f"{ne[d]['delay_deployed'] - ne[d]['delay_picked']:.1f}"                # noqa: E731
gci = lambda d: f"{-ne[d]['delay_diff_ci'][1]:.1f} to {-ne[d]['delay_diff_ci'][0]:.1f}"  # noqa: E731
sr = sorted(rho(sep[d], dly[d]) for d in H)
mr = sorted(rho(mid[d], dly[d]) for d in H)
m = lambda v: f"$-{abs(v):.2f}$" if v < 0 else f"{v:.2f}"                                # noqa: E731
runs = [o["n_runs"] for o in P["af"].values()]

CLAIMS = [
    ("abstract rho", "correlation 0.08", f"correlation {mr and rho(mid['eegbci_af'], dly['eegbci_af']):.2f}"),
    ("abstract fa range", r"12\% to 46\%", rf"{fa['af'].min():.0f}\% to {fa['af'].max():.0f}\%"),
    ("abstract delays", "17.0~s against 22.2~s", f"{AF[BEST]['delay']:.1f}~s against {AF[DEP]['delay']:.1f}~s"),
    ("abstract hits", r"55\% of transitions against 40\%", rf"{100 * AF[BEST]['hit']:.0f}\% of transitions against {100 * AF[DEP]['hit']:.0f}\%"),
    ("best setting", r"\lbr{} 1/0.5/2, with a mean delay", r"\lbr{} " + min(AF, key=lambda n: AF[n]["delay"]).split()[1] + ", with a mean delay"),
    ("usable counts", "176 transitions from 96 subjects", f"{AF[DEP]['n_changes']} transitions from {AF[DEP]['n_subjects']} subjects"),
    ("usable counts tp", "218\nfrom 109 subjects", f"{H['eegbci_tp']['settings'][DEP]['n_changes']}\nfrom {H['eegbci_tp']['settings'][DEP]['n_subjects']} subjects"),
    ("usable heroic", "29 from 11 subjects", f"{H['heroic_tp']['settings'][DEP]['n_changes']} from {H['heroic_tp']['settings'][DEP]['n_subjects']} subjects"),
    ("midpoint rank", "88th of 90", f"{rank(mid['eegbci_af'], DEP)}th of {len(AF)}"),
    ("midpoint budget", "\\tau\\ln 2 = 4.58", f"\\tau\\ln 2 = {4 / 2 + 1 / 2 + 3 * np.log(2):.2f}"),
    ("conclusion fa range", r"rates of 12\% to 46\%", rf"rates of {fa['af'].min():.0f}\% to {fa['af'].max():.0f}\%"),
    ("midpoint latency", "4.50~s", f"{mid['eegbci_af'][DEP]:.2f}~s"),
    ("tie", "two fastest settings, alpha 1/0.25/0.25 and \\lbr{} 1/0.25/0.25, both detected in 0.875~s", f"{ {2: 'two'}[len(tied)]} fastest settings, {sorted(tied)[0]} and {sorted(tied)[1].replace('lbr', chr(92) + 'lbr{}')}, both detected in {mid['eegbci_af'][tied[0]]:.3f}~s"),
    ("midpoint early", "all 90 settings, and before every transition in 55", f"all {sum(v['false_alarm']['median'] >= .5 for v in G['eegbci_af'].values())} settings, and before every transition in {sum(v['false_alarm']['median'] >= 1 for v in G['eegbci_af'].values())}"),
    ("in-sample af", r"11.5\% to 45.9\%", rf"{fa['af'].min():.1f}\% to {fa['af'].max():.1f}\%"),
    ("in-sample median", r"28.3\%", rf"{np.median(fa['af']):.1f}\%"),
    ("in-sample tp", r"13.3\% to 42.7\%", rf"{fa['tp'].min():.1f}\% to {fa['tp'].max():.1f}\%"),
    ("in-sample deployed", r"41.7\%", rf"{100 * P['af'][DEP]['fa_placebo']:.1f}\%"),
    ("in-sample windows", "18\\% for 1~s windows, 28\\% for 2~s and 40\\% for\n4~s", f"{byw(1):.0f}\\% for 1~s windows, {byw(2):.0f}\\% for 2~s and {byw(4):.0f}\\% for\n4~s"),
    ("no-change runs", "192 to 217", f"{min(runs)} to {max(runs)}"),
    ("achieved fa", "5\\% and 6\\% for every setting", f"{100 * min(v['fa'] for d in ('eegbci_af', 'eegbci_tp') for v in H[d]['settings'].values()):.0f}\\% and {100 * max(v['fa'] for d in ('eegbci_af', 'eegbci_tp') for v in H[d]['settings'].values()):.0f}\\% for every setting"),
    ("tied ranks", "\\lbr{} 1/0.25/0.25 ranked 14th and alpha 1/0.25/0.25 ranked 78th", "\\lbr{{}} 1/0.25/0.25 ranked {}th and alpha 1/0.25/0.25 ranked {}th".format(rank(dly["eegbci_af"], "lbr 1/0.25/0.25"), rank(dly["eegbci_af"], "alpha 1/0.25/0.25"))),
    ("deployed rank", "ranked 50th", f"ranked {rank(dly['eegbci_af'], DEP)}th"),
    ("hits 55 v 40", "hit rate of 55\\% against 40\\%", f"hit rate of {100 * AF[BEST]['hit']:.0f}\\% against {100 * AF[DEP]['hit']:.0f}\\%"),
    ("nested af", "by 5.1~s\n(95\\% interval 3.6 to 6.8~s)", f"by {gain('eegbci_af')}~s\n(95\\% interval {gci('eegbci_af')}~s)"),
    ("nine settings", "nine settings the interval", f"{ {9: 'nine'}[len(sig)]} settings the interval"),
    ("none slower", "none did it lie entirely above", {0: "none"}[len(slow)] + " did it lie entirely above"),
    ("nine are lbr, 1-2 s, tau>=.5", "All nine used", "All nine used" if all(n[:3] == "lbr" and float(n.split()[1].split("/")[0]) <= 2 and float(n.split("/")[2]) >= .5 for n in sig) else "no"),
    ("45 timings", "all 45 timings", f"all {sum(AF[n]['delay'] < AF['alpha' + n[3:]]['delay'] for n in AF if n[:3] == 'lbr')} timings"),
    ("hop", "less than 1~s between hops", "less than 1~s between hops" if max(hopm) - min(hopm) < 1 else "no"),
    ("missed", r"missed 45\%", rf"missed {100 - round(100 * AF[BEST]['hit']):.0f}\%"),
    ("caught latency", "4.5~s, against about 9~s", f"{sb[2]:.1f}~s, against about {sd[2]:.0f}~s"),
    ("direction", "62\\% against 49\\% for the\nbest setting and 55\\% against 28\\% for the deployed", f"{sb[0]:.0f}\\% against {sb[1]:.0f}\\% for the\nbest setting and {sd[0]:.0f}\\% against {sd[1]:.0f}\\% for the deployed"),
    ("nested tp", "nested gain was 1.5~s (0.6 to\n2.5~s)", f"nested gain was {gain('eegbci_tp')}~s ({gci('eegbci_tp').replace(' to ', ' to' + chr(10))}~s)"),
    ("tp hits", r"20\% to 31\%", rf"{100 * ne['eegbci_tp']['hit_deployed']:.0f}\% to {100 * ne['eegbci_tp']['hit_picked']:.0f}\%"),
    ("muse rank", "78th, but the 95\\% interval of its rank ran from 7th to 90th", f"{rank(dly['heroic_tp'], DEP)}th, but the 95\\% interval of its rank ran from {H['heroic_tp']['deployed_rank_ci'][0]:.0f}th to {H['heroic_tp']['deployed_rank_ci'][1]:.0f}th"),
    ("muse nested", "3.3~s, interval 0.5 to 6.1~s", f"{gain('heroic_tp')}~s, interval {gci('heroic_tp')}~s"),
    ("muse fa", r"reached 13\%", rf"reached {100 * max(v['fa'] for v in H['heroic_tp']['settings'].values()):.0f}\%"),
    ("muse af nested", "0.1~s, interval $-2.3$ to 2.3~s", f"{ne['heroic_af']['delay_picked'] - ne['heroic_af']['delay_deployed']:.1f}~s, interval $-{-ne['heroic_af']['delay_diff_ci'][0]:.1f}$ to {ne['heroic_af']['delay_diff_ci'][1]:.1f}~s"),
    ("muse af max hit", "more than\n30\\%", f"more than\n{100 * max(v['hit'] for v in H['heroic_af']['settings'].values()):.0f}\\%"),
    ("muse alpha tp", "$1.82\\times$, in 10 of 13", f"${MU['TP9/TP10']['ratio_median_subjects']:.2f}\\times$, in {MU['TP9/TP10']['subjects_increase']} of {MU['TP9/TP10']['n_subjects']}"),
    ("muse alpha tp p", "p = 0.021", f"p = {MU['TP9/TP10']['wilcoxon_p_subjects']:.3f}"),
    ("muse alpha af", "$1.06\\times$, in 9 of 13 subjects (Wilcoxon $p = 0.11$)", f"${MU['AF7/AF8']['ratio_median_subjects']:.2f}\\times$, in {MU['AF7/AF8']['subjects_increase']} of {MU['AF7/AF8']['n_subjects']} subjects (Wilcoxon $p = {MU['AF7/AF8']['wilcoxon_p_subjects']:.2f}$)"),
    ("cap alpha", "$1.80\\times$, in 87\\% of the 91 subjects", f"${A['AF7/AF8']['ratio_median']:.2f}\\times$, in {100 * A['AF7/AF8']['fraction_increase']:.0f}\\% of the {A['AF7/AF8']['n_subjects']} subjects"),
    ("muse recordings", "35 recordings, 13 subjects", f"{MU['AF7/AF8']['n_sessions']} recordings, {MU['AF7/AF8']['n_subjects']} subjects"),
    ("robust ranks", "between 34th and 53rd", f"between {min(v['deployed_rank'] for v in rob.values())}th and {max(v['deployed_rank'] for v in rob.values())}rd"),
    ("robust best", "1~s window of \\lbr{} with a time constant of 2 or 3~s", "1~s window of \\lbr{} with a time constant of 2 or 3~s" if all(re.match(r"lbr 1/[\d.]+/[23]$", v["best"]) for v in rob.values()) else "no"),
    ("20% hits", "at 20\\% they detected 72\\% and 66\\%", f"at 20\\% they detected {hit_at(BEST, .2):.0f}\\% and {hit_at(DEP, .2):.0f}\\%"),
    ("lead at 5%", "15 points at a 5\\% false-alarm rate", f"{lead(.05):.0f} points at a 5\\% false-alarm rate"),
    ("lead elsewhere", "8 points or fewer at every other rate we tested from 2\\% to 50\\%", f"{max(round(lead(f)) for f in FAS if f not in (.01, .05))} points or fewer at every other rate we tested from {100 * FAS[1]:.0f}\\% to {100 * FAS[-1]:.0f}\\%"),
    ("2% hits", "At 2\\%, the two settings detected 38\\% and 30\\%", f"At 2\\%, the two settings detected {hit_at(BEST, .02):.0f}\\% and {hit_at(DEP, .02):.0f}\\%"),
    ("2% measured rates equal", "At 2\\%", "At 2\\%" if abs(fa_at(BEST, .02) - fa_at(DEP, .02)) < .05 else "no"),
    ("1% measured rates", "(1.6\\% against 1.0\\%)", f"({fa_at(BEST, .01):.1f}\\% against {fa_at(DEP, .01):.1f}\\%)"),
    ("synthetic nested", "1.7~s\n(0.9 to 2.6~s)", f"{gain('synth')}~s\n({gci('synth')}~s)"),
    ("rho separation", "$\\rho = -0.67$ to $-0.48$", f"$\\rho = {sr[0]:.2f}$ to ${sr[-1]:.2f}$"),
    ("rho midpoint", "$\\rho = -0.53$ to $0.13$", f"$\\rho = {mr[0]:.2f}$ to ${mr[-1]:.2f}$"),
    ("budgets", "2.75~s against 5.5~s", f"{hg.budget(1, .5, 2):g}~s against {hg.budget(4, 1, 3):g}~s"),
    ("lost subjects", "13 of 109 subjects", f"{109 - AF[DEP]['n_subjects']} of 109 subjects"),
]

TABLE = [
    r"PhysioNet AF7/AF8 & 176 (96) & 22.2 [18.4, 24.7] & 40\% & \lbr{} 1/0.5/2 & 17.0 [14.8, 21.5] & 55\% & $-$5.1 [$-$6.8, $-$3.6] & 16 [10, 22] \\",
    r"PhysioNet T9/T10 & 218 (109) & 25.5 [23.9, 26.9] & 20\% & \lbr{} 1/0.5/2 & 23.4 [21.7, 25.9] & 33\% & $-$1.5 [$-$2.5, $-$0.6] & 11 [6, 16] \\",
    r"Muse~2 TP9/TP10 & 29 (11) & 24.0 [18.4, 27.9] & 32\% & alpha 1/0.25/1 & 20.2 [16.0, 24.6] & 47\% & $-$3.3 [$-$6.1, $-$0.5] & 17 [0, 35] \\",
    r"Muse~2 AF7/AF8 & 29 (11) & 26.8 [22.9, 29.9] & 20\% & \lbr{} 2/0.5/0.25 & 24.2 [19.4, 30.0] & 30\% & 0.1 [$-$2.3, 2.3] & $-$3 [$-$16, 9] \\",
    r"Synthetic & 250 (50) & 27.0 [25.5, 28.5] & 17\% & alpha 2/1/3 & 25.3 [23.5, 28.4] & 29\% & $-$1.7 [$-$2.6, $-$0.9] & 11 [6, 16] \\",
]

if __name__ == "__main__":
    if "--table" in sys.argv:
        print("\n".join(rows()))
        raise SystemExit(0)
    norm = lambda s: re.sub(r"\s+", " ", s)                                              # noqa: E731
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    tex = norm(open(files[0], encoding="utf-8").read()) if files else None
    checks = [(c, p, g) for c, p, g in CLAIMS] + [(f"table row {i + 1}", p, g)
                                                 for i, (p, g) in enumerate(zip(TABLE, rows()))]
    bad = 0
    for cid, printed, got in checks:
        same, there = norm(printed) == norm(got), tex is None or norm(printed) in tex
        bad += not (same and there)
        if "--list" in sys.argv:
            print(f"{'ok  ' if same else 'DIFF'} {cid}: {norm(got)}")
        if not same:
            print(f"FAIL {cid}: value differs; printed {norm(printed)!r}, recomputed {norm(got)!r}")
        elif not there:
            print(f"FAIL {cid}: not in the paper; {norm(printed)!r}")
    print(f"{len(checks) - bad}/{len(checks)} claims pass"
          + ("" if files else " (recomputed values against the printed values stored in this script)"))
    raise SystemExit(1 if bad else 0)
