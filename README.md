# The Observer Effect

*what does a machine notice in a changing sky that a simple, human-inspired observer misses?*

**Research and experiments:** November 2026 · **First public GitHub release:** December 2026

An independent astronomy/ML experiment using **PLAsTiCC simulated light curves**. I compared a rule-based "perceptual" score (big jumps, rapid changes, apparent brightness) with statistical anomaly detection, then looked at the objects where they disagreed.

![Top-decile observer disagreement](figures/observer_disagreement.svg)

## What I found

I analyzed **7,848 objects / 1,421,705 observations**, using the full PLAsTiCC training release. Each observer picked the top **785** unusual objects (10%).

| Selection | Objects |
|---|---:|
| Both observers | **281** |
| Statistical observer only | **504** |
| Perceptual observer only | **504** |
| Neither | **6,559** |

**1,008 objects were selected by only one observer.** I also tried a different feature representation, focusing more on light-curve shape and less on absolute brightness. That left **503 / 785 (64.1%)** of the statistical top-k unchanged.

*little field note: i originally thought brightness was doing most of the work. changing the features definitely changed the rankings, but the evidence doesn't say brightness alone caused it. annoying, but also more interesting.*

In a separate **100-object review-budget** test, the hybrid shortlist covered **12 of the dataset's 14 simulated classes**, versus 11 for the perceptual ranking and 8 for the statistical ranking. That's *class coverage*, not a discovery rate.

![Measured feature-representation sensitivity](figures/representation_ablation.svg)

## The notebook

Open [the guided notebook](observer_effect_experiment.ipynb) for the full analysis workflow, or inspect [the original Python implementation](scripts/observer_effect.py). The notebook regenerates the detailed PNG diagnostics when run with PLAsTiCC data.

## How it works

1. Read irregularly sampled, six-passband PLAsTiCC light curves and their errors.
2. Derive variability, temporal slope, brightness, sampling and passband features.
3. Score each object with a transparent weighted perceptual-salience proxy.
4. Fit Isolation Forest on engineered features, with shape-focused and LOF comparisons.
5. Compare top-k sets, ranks, representation sensitivity and simulated-class coverage.

The project also uses **t-SNE** to explore the learned feature space. The perceived-human observer is a mathematical proxy, **not** an actual human-subject experiment.

## Reproduce

```bash
python -m venv .venv
# activate the virtual environment
pip install -r requirements.txt
python scripts/observer_effect.py
```

Download `plasticc_train_metadata.csv` and `plasticc_train_lightcurves.csv` from the [official PLAsTiCC release](https://zenodo.org/records/2539456), and place them in `data/raw/`. You can also set `PLASTICC_META` and `PLASTICC_LC` to alternate file paths.

Source: [PLAsTiCC / Zenodo DOI 10.5281/zenodo.2539456](https://doi.org/10.5281/zenodo.2539456). The light curves are **simulated**.

## A note on interpretation

Anomaly rankings depend on how the data are represented. A high novelty score is not proof of an unknown astronomical phenomenon. I use class labels only for post-hoc evaluation, not to train the anomaly detectors.

**Stack:** Python · Pandas · NumPy · SciPy · scikit-learn · Matplotlib
