# LAGS: cycle-anchored Lévy-area path signatures of bilateral gait

Code for the draft paper *"LAGS: Cycle-Anchored Lévy-Area Path Signatures of Bilateral Gait
Dynamics for Interpretable Assessment of Neurodegenerative Gait Disorders"* (IEEE TNSRE-style
draft, 16 December 2026). Every number, table and figure in the draft was produced by this code.

## Method in one paragraph
Each walk is a multichannel path (left/right vertical ground-reaction force normalised by body
weight and, for 8+8-sensor insoles, the antero-posterior force moments). Windows spanning
k = 1, 2, 4 gait cycles are anchored at successive left heel strikes. Every window is augmented
to `[t (s), x(t), x_{1:2}(t - 0.25 s)]` and its depth-2 path signature is computed exactly with
Chen's identity (`lags/signature.py`). The antisymmetric part of level 2 is the matrix of Lévy
areas, i.e. the signed areas swept by every pair of channels (left-right force phase, force-delay
loops). LAGS keeps the window mean of the signature (signed k-th root of level-k terms) and the
log across-window standard deviation of levels 1-2, then fits L2 logistic / ridge regression with
nested CV (`lags/features.py`, `lags/models.py`). Stride-interval series use windows of
16/32/64 strides with time = cumulative stride time.

## Files
| file | content |
|---|---|
| `lags/signature.py` | exact truncated signature (depth ≤ 4), Lévy-area matrix, Chen product |
| `lags/features.py` | cycle-anchored windows, path augmentation, LAGS feature map |
| `lags/data.py` | loaders for PhysioNet gaitpdb, gaitndd, gait-maturation-db |
| `lags/baselines.py` | features for the 20 comparison algorithms (incl. a NumPy ROCKET) |
| `lags/models.py` | estimator zoo (classification + regression) |
| `lags/evaluate.py` | subject-wise CV, metrics |
| `run_experiments.py` | all experiments (stages main, binary, cohort, reg, ablation, robust, clf, runtime, interp, fusion) |
| `analysis/` | figure and table generation from `results/*.json` |
| `tests/` | unit tests (Chen identity, shuffle identity, Lévy area of a circle, reparametrisation invariance) |

## Run
```bash
pip install -r requirements.txt
bash scripts/download_data.sh data          # ~310 MB from physionet-open.s3.amazonaws.com
python scripts/build_caches.py data results # feature caches for all methods
OMP_NUM_THREADS=1 python run_experiments.py --data data --out results --stage all
python analysis/make_figures.py results figures
python analysis/make_tables.py results tables
pytest -q tests
```
On 4 CPU cores the full run takes about 10 minutes.

## Data
* Gait in Parkinson's Disease (gaitpdb, PhysioNet): 93 PD, 73 controls, 3 cohorts (Ga, Ju, Si); 165 subjects have a baseline walk `_01`.
* Gait Dynamics in Neuro-Degenerative Disease (gaitndd, PhysioNet): 16 CO, 13 ALS, 20 HD, 15 PD, force signals 300 Hz.
* Gait Maturation Database (gait-maturation-db, PhysioNet): 50 children, 40-163 months, stride intervals.

## Honest summary of results
LAGS is competitive but not uniformly best: on gaitpdb, MOM-ET and CYC-MLP reach a higher
balanced accuracy; on gaitndd 4-class, spatio-temporal features with RF (GT-RF) are clearly better;
no method predicts total UPDRS from these walks. See the paper for all numbers.

## Licence
MIT (code). Datasets keep their PhysioNet licences.
