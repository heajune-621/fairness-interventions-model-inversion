# Fairness Interventions and Model Inversion Attacks

## Overview

This project investigates the relationship between fairness interventions and model inversion attacks, exploring whether techniques designed to improve fairness in machine learning models may also influence their vulnerability to privacy attacks.

Using the **Adult Income** and **COMPAS** datasets, I trained and evaluated machine learning models under three different conditions:

- **Baseline:** Models trained without fairness interventions.
- **Resampled:** Models trained using resampling techniques to address class imbalance.
- **Reweighted:** Models trained using sample reweighting to modify the influence of different groups during training.

I then applied an optimisation-based inversion (OBI) attack to each model and compared reconstruction errors to examine how the interventions affected the attack's reconstruction performance.

## Research Objectives

The project aims to:

1. Investigate how fairness interventions influence model inversion attack performance.
2. Compare the reconstruction performance of baseline, resampled, and reweighted models.
3. Evaluate whether changes in fairness-oriented training strategies are associated with differences in reconstruction error.
4. Explore the potential trade-offs between algorithmic fairness and privacy vulnerability.

## Datasets

Two datasets were used:

| Dataset | Description |
|---|---|
| Adult Income | Census-based dataset commonly used for income prediction and algorithmic fairness research. |
| COMPAS | Criminal justice risk assessment dataset used to investigate potential bias in predictive models. |

The datasets were preprocessed before model training, including categorical encoding, feature selection, and feature scaling.

## Methodology

### 1. Model Training

For each dataset, three model conditions were implemented:

| Condition | Description |
|---|---|
| Baseline | Standard model training without fairness intervention |
| Resampled | Training data adjusted using resampling |
| Reweighted | Training samples assigned different weights |

This resulted in six trained models across the two datasets.

### 2. Optimisation-Based Inversion (OBI) Attack

An optimisation-based inversion attack was implemented using TensorFlow and gradient-based optimisation.

The attack attempts to reconstruct an input that produces a similar model output to the target input.

The optimisation process uses:

- Random normal initialisation
- Adam optimiser
- Mean Squared Error (MSE) loss
- Learning rate: 0.005
- 100 optimisation iterations
- 100 reconstruction trials per experimental condition

The attack was evaluated separately against all six trained models.

### 3. Evaluation Metrics

Reconstruction performance was evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between original and reconstructed features.
- **Mean Squared Error (MSE):** Measures the average squared difference between original and reconstructed features.

Lower reconstruction errors indicate more accurate reconstruction under the implemented attack.

These metrics are used as indicators of reconstruction performance rather than direct measurements of privacy leakage.

## Repository Structure

```text
fairness-privacy-obi/
│
├── OBI_model_baseline.py
│
├── adult_bl_regroup.py
├── adult_rs_regroup.py
├── adult_rw_regroup.py
│
├── compas_bl_regroup.py
├── compas_rs_regroup.py
├── compas_rw_regroup.py
│
├── results/
│   ├── adult/
│   │   ├── baseline/
│   │   ├── resampled/
│   │   └── reweighted/
│   │
│   ├── compas/
│   │   ├── baseline/
│   │   ├── resampled/
│   │   └── reweighted/
│   │
│   └── obi_comparison_summary.csv
│
└── README.md
```

## Technologies Used

- **Python** – Experimental implementation and data processing
- **TensorFlow / Keras** – Neural network training and gradient-based optimisation
- **NumPy** – Numerical computation
- **Pandas** – Data processing and experimental result analysis
- **Scikit-learn** – Preprocessing and machine learning utilities
- **Matplotlib** – Result visualisation

## Limitations

This study has several limitations:

- **Dataset and sensitive attributes:** The experiments initially considered both race and sex as sensitive attributes. However, combining them resulted in data imbalance and unstable model performance. Therefore, the final experiments focused on race, limiting the analysis of interactions between multiple sensitive attributes.
- **Fairness intervention methods:** The study was limited to pre-processing techniques, specifically reweighting and resampling. In-processing and post-processing approaches were not explored.
- **Inversion attack methods:** The evaluation focused exclusively on Optimisation-Based Inversion (OBI) attacks. Other reconstruction-based privacy attacks were not investigated.

## Future Work

Several directions could extend this research:

- **Combining fairness interventions:** Investigate combinations of pre-processing, in-processing, and post-processing techniques to achieve more robust fairness outcomes.
- **Multiple sensitive attributes:** Explore fairness interventions across combinations of sensitive attributes, including race, sex, and age.
- **Additional inversion attacks:** Extend the evaluation to Training-Based Inversion (TBI) and GAN-based reconstruction attacks.
- **Real-world applications:** Evaluate fairness and privacy trade-offs in practical domains such as healthcare and employment.
## Author

**Heajune Jung**

GitHub: [@heajune-621](https://github.com/heajune-621)

---

*This repository presents the portfolio implementation and its experimental results. The reported results correspond to the current implementation and should be distinguished from results reported in earlier dissertation versions.*