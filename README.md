# How False Alarms Reorder EEG Band-Power Estimators for Wearables

Code and derived results for the paper of the same name by Kirthan Kulkarni.

The paper scores 90 settings of a band-power estimator (window, hop, smoothing, index) on known
eyes-open and eyes-closed transitions. It compares three detection rules: a midpoint rule, a 5%
threshold set on the data used to scale the signal, and a 5% threshold set on other subjects.

## Check the main results

This uses the saved results and needs no download and no other file. It takes about 15 seconds.

```bash
pip install -r requirements.txt
python scripts/verify_paper_claims.py          # recompute and compare
python scripts/verify_paper_claims.py --list   # show each result
```

The script recomputes 63 results from `results/public/` and compares them with the values printed in
the paper, which are stored in the script. It does not cover the recording counts in Section III-B, which
come from loading the raw data, or numbers cited from other papers. If you have the LaTeX source, add its
path to check that it prints the same values.

## Repeat the analysis from raw data

```bash
# 1. Band power for every window and hop
python scripts/extract_features.py --source eegbci    --out results/public/features_eegbci.npz
python scripts/extract_features.py --source heroic    --out results/public/features_heroic.npz
python scripts/extract_features.py --source synthetic --out results/public/features_synth.npz

# 2. Midpoint and in-sample rules
python scripts/estimator_grid.py --source eegbci    --pair AF7 AF8  --out results/public/grid_eegbci_af.json
python scripts/estimator_grid.py --source eegbci    --pair TP9 TP10 --out results/public/grid_eegbci_tp.json
python scripts/estimator_grid.py --source heroic    --pair AF7 AF8  --out results/public/grid_heroic_af.json
python scripts/estimator_grid.py --source heroic    --pair TP9 TP10 --out results/public/grid_heroic_tp.json
python scripts/estimator_grid.py --source synthetic --seeds 50      --out results/public/grid_synth.json

# 3. In-sample rule on recordings without a transition
python scripts/placebo_check.py --pair AF7 AF8  --out results/public/placebo_af.json
python scripts/placebo_check.py --pair TP9 TP10 --out results/public/placebo_tp.json

# 4. Held-out rule, nested test and bootstrap intervals
python scripts/heldout_grid.py

# 5. Alpha power with eyes closed and open
python scripts/public_analyses.py --only alpha
python scripts/heroic_analyses.py

# 6. Figures
python scripts/make_paper_figures.py
```

`TP9 TP10` on PhysioNet means T9/T10, because that cap has no TP9/TP10. The other options of
`public_analyses.py` belong to the music system on the `main` branch and do not run here.

## Data

| data | source | license |
|---|---|---|
| PhysioNet EEG Motor Movement/Imagery | https://doi.org/10.13026/C28G6P, downloaded by MNE-Python | see the dataset page |
| HEROIC, Muse 2 | https://doi.org/10.5281/zenodo.11493897, download by hand and set `HEROIC_DIR` | CC BY 4.0 |
| synthetic sessions | generated in `scripts/public_data.py` | |

The files in `results/public/` hold band power and scores computed from these datasets. They
contain no raw EEG. No data were recorded for the paper.
