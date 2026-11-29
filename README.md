# Neuro-Tau

**Predicting regional tau-PET accumulation in Alzheimer's disease from longitudinal ADNI imaging.**

Given a subject's current tau-PET scan, the matching amyloid-PET scan and basic clinical information, a multi-output neural network predicts tau SUVR at the next visit in 80 brain regions. Models are evaluated with subject-level nested cross-validation against a no-change baseline, and an ablation study measures what each group of inputs contributes.

## Contents

- [Background](#background)
- [Data](#data)
- [Method](#method)
- [Findings](#findings)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Limitations and next steps](#limitations-and-next-steps)

## Background

Neurofibrillary tau tangles spread through the brain in a fairly stereotyped order, starting in the medial temporal lobe (entorhinal cortex, hippocampus) and moving into the neocortex. Regional tau burden tracks cognitive decline more closely than amyloid does. Forecasting where and how fast tau will accumulate in an individual could help pick participants and endpoints for clinical trials.

This project asks:

1. Can an MLP forecast next-visit regional tau better than assuming no change?
2. How much do amyloid and demographic and genetic information (age, sex, APOE4, diagnosis) add on top of the current tau scan?
3. For which groups of patients are forecasts least reliable?

## Data

All data come from the [Alzheimer's Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu). Access requires an approved application, and the data cannot be redistributed, so **no ADNI data are included in this repository**.

| Table | Used for |
|---|---|
| `UCBERKELEY_TAUPVC_6MM` | Regional tau-PET SUVR (partial-volume corrected) |
| `UCBERKELEY_AMY_6MM` | Regional amyloid-PET SUVR |
| `ADNIMERGE` | Age, sex, APOE4 copies, baseline diagnosis |

**Regions:** 34 Desikan-Killiany cortical regions and 6 subcortical structures (amygdala, caudate, hippocampus, pallidum, putamen, thalamus) per hemisphere, giving 80 regions.

**Cohort construction**

1. Keep tau scans with complete regional SUVRs.
2. Pair each tau scan with the nearest amyloid scan within ±365 days.
3. Add covariates from ADNIMERGE. Age at scan is baseline age plus time since the baseline visit.
4. Keep subjects with at least two usable tau scans.

The 2024 analysis (February 2024 ADNI tables) produced 588 scans from 263 subjects across five baseline diagnoses: cognitively unimpaired (CU), subjective memory complaints (SMC), early and late MCI, and AD.

## Method

```
scan i ──► [Δt, tau_i (80), amyloid_i (80), age, sex, APOE4, diagnosis] ──► MLP ──► Δtau (80) ──► tau_{i+1} = tau_i + Δtau
```

- **Samples:** every pair of consecutive scans from the same subject. Each pair is weighted by `1 / pairs per subject`, so every subject contributes equally.
- **Target:** the network predicts the change in regional SUVR. The change is added back to the current scan for evaluation.
- **Model:** fully connected network with a linear 80-unit output layer, trained with MAE loss (Keras). The hyperparameter search covers activation (ReLU, ELU, leaky ReLU, swish), learning rate, depth (2–4 layers) and width (16–128 units).
- **Validation:** 5 × 5 nested cross-validation.
  - Folds are split **by subject**, so no person appears in both training and test data.
  - Folds are stratified by baseline diagnosis.
  - Inputs and targets are standardised using training-fold statistics only.
  - The inner loop selects hyperparameters, and the outer loop gives the performance estimate.
- **Baseline:** "no change" (tau at the next visit equals tau now). Given how slowly tau accumulates, any useful model has to beat it.
- **Statistics:** MAE per region and per subject. A paired Wilcoxon signed-rank test compares per-subject errors of the model and the baseline.
- **Ablation:** `tau`, `tau + amyloid`, `tau + amyloid + demographics`. The interval between scans is an input in every set.

## Findings

From the 2024 analysis:

- MLPs captured regional tau trajectories across all diagnostic groups. The best configurations used 4 hidden layers with ELU or leaky-ReLU activations.
- Prediction error was similar for men and women.
- Error was highest for **younger subjects (< 60)** and for **APOE4 homozygotes**. Both groups are small in ADNI and tend to progress faster and less predictably.
- The ablation pointed to demographic information (age, sex, APOE4) as an important input alongside regional tau.

The pipeline was refactored in 2026 to tighten the evaluation: subject-level scaling inside every fold, a proper inner-loop model selection with refitting, amyloid matching by date rather than calendar year, an explicit no-change baseline, and per-subject statistics. Running `notebooks/neuro_tau_pipeline.ipynb` on the ADNI tables reproduces all tables and figures.

## Project structure

```
Neuro-Tau/
├── notebooks/
│   └── neuro_tau_pipeline.ipynb   # end-to-end analysis (Colab friendly)
├── scripts/
│   └── run_nested_cv.py           # command-line version of the full study
├── src/neurotau/
│   ├── regions.py                 # 80-region definition, ggseg label mapping
│   ├── data.py                    # load + merge tau, amyloid, ADNIMERGE
│   ├── features.py                # consecutive-visit pairs, feature sets
│   ├── model.py                   # Keras MLP (+ scikit-learn stand-in)
│   ├── cv.py                      # subject-level nested cross-validation
│   ├── evaluation.py              # MAE, baseline comparison, subgroups
│   ├── plotting.py                # cohort, region and subgroup figures
│   └── synthetic.py               # fake data with the ADNI layout, for testing
├── tests/
│   └── test_pipeline.py
├── pyproject.toml
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/haneenalfauri/Neuro-Tau.git
cd Neuro-Tau
pip install -e ".[keras,brain,dev]"
```

**Without ADNI access:** run the whole pipeline on synthetic data with the same table layout. The numbers mean nothing biologically; this run only shows that the code works.

```bash
python scripts/run_nested_cv.py --synthetic --backend sklearn --quick
pytest
```

**With ADNI access:** put the three CSV files in `data/` (ignored by git), then:

```bash
python scripts/run_nested_cv.py \
    --tau data/UCBERKELEY_TAUPVC_6MM_14Feb2024.csv \
    --amyloid data/UCBERKELEY_AMY_6MM_17Feb2024.csv \
    --adnimerge data/ADNIMERGE_17Feb2024.csv \
    --out results/
```

The script writes the ablation table, per-region and per-subgroup errors, the selected hyperparameters for each outer fold, and figures to `results/`. On Google Colab, open the notebook, install the package from the first cell, and point `DATA_DIR` at your Drive folder.

## Limitations and next steps

- **Small, imbalanced subgroups.** Few subjects are under 60 or carry two APOE4 copies, so subgroup estimates are uncertain.
- **Short follow-up.** Most subjects have 2–3 tau scans, so each subject contributes only a few transitions.
- **Measurement noise.** Test–retest variability of tau-PET SUVR is of the same order as the annual change in many regions. A noise model, or targets averaged over larger regions, would help separate signal from noise.
- **Spatial structure is ignored.** The MLP treats regions as independent inputs. Graph-based models on structural connectivity, or network-diffusion priors, are a natural next step, given that tau spreads along connected pathways.
- **Fourier feature mapping** of the inputs, to help the network capture sharper, non-smooth changes.

## Acknowledgements

Data collection and sharing for this project was funded by the Alzheimer's Disease Neuroimaging Initiative (ADNI). Investigators within ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing of this work. A complete list of ADNI investigators is available on the ADNI website.

## License

Code is released under the [MIT License](LICENSE). Use of ADNI data is governed by the ADNI Data Use Agreement.
