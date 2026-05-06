# Parkinson’s Disease Detection from Acoustic Voice Biomarkers

**Python | TensorFlow | Scikit-learn | SHAP | Clinical ML Evaluation**

---

# Abstract

This project presents a reproducible machine learning workflow for exploratory detection of Parkinson’s disease using acoustic voice biomarkers derived from sustained phonation recordings. Using the UCI Parkinson’s dataset (195 voice recordings from 31 individuals), Random Forest and TensorFlow-based neural network classifiers were developed and evaluated using clinically relevant metrics, with emphasis placed on sensitivity, specificity, and ROC-AUC rather than accuracy alone.

The workflow includes preprocessing, imbalance handling, explainability analysis using SHAP, and threshold optimization for screening-oriented evaluation. Under the evaluation split used in this exploratory analysis, the optimized model achieved 100% sensitivity and 80% specificity with a ROC-AUC of approximately 0.98. These findings should be interpreted cautiously due to the limited cohort size and repeated participant recordings within the dataset.

SHAP analysis identified several clinically relevant acoustic biomarkers — including PPE, spread1, and Jitter:DDP — as major contributors to model predictions.

---

# Clinical Background

Parkinson’s disease affects fine motor control of the laryngeal and respiratory musculature, producing measurable acoustic instability that may emerge before severe motor symptoms become clinically apparent. Voice abnormalities associated with Parkinson’s disease include increased pitch instability, reduced vocal periodicity, breathiness, and impaired phonatory control.

Acoustic biomarkers such as jitter and shimmer quantify cycle-to-cycle irregularities in vocal fold vibration, while nonlinear measures such as Pitch Period Entropy (PPE) capture impaired vocal motor coordination and reduced periodicity. These biomarkers provide a non-invasive and low-cost signal that may support earlier neurological screening workflows.

Because voice recordings can be collected remotely and repeatedly, voice-based biomarkers remain an active area of research in digital health and computational neurology.

---

# Machine Learning Workflow

The project follows a reproducible end-to-end biomedical machine learning workflow:

```text
Raw Acoustic Biomarker Data
→ Exploratory Data Analysis
→ Feature Validation & Preprocessing
→ Stratified Train/Test Split
→ SMOTE Balancing (Training Only)
→ Random Forest Classification
→ TensorFlow Neural Network
→ Model Evaluation
→ SHAP Explainability
→ Threshold Optimization
→ Clinical Interpretation
```

The workflow emphasizes:

* reproducibility,
* explainability,
* imbalance-aware training,
* and sensitivity-focused evaluation appropriate for exploratory healthcare screening tasks.

---

# Clinical Evaluation Strategy

In exploratory healthcare screening systems, false negatives may carry substantially greater clinical risk than false positives because missed cases can delay neurological assessment and intervention. Model evaluation therefore prioritized sensitivity, recall, and ROC-AUC rather than accuracy alone.

Threshold optimization was applied to evaluate sensitivity-specificity trade-offs across different decision boundaries, reflecting considerations commonly encountered in screening-oriented clinical machine learning workflows.

---

# Dataset

**Source:** UCI Machine Learning Repository
**Dataset:** Parkinson’s Disease Dataset

Dataset characteristics:

* 195 voice recordings
* 31 participants
* 22 acoustic features
* Binary classification target (Parkinson’s vs Healthy Control)

The dataset contains pre-extracted acoustic biomarkers derived from sustained vowel phonation recordings rather than raw audio waveforms.

---

# Feature Categories

The acoustic biomarkers included in the dataset represent multiple dimensions of vocal motor stability and phonatory control:

| Feature Type                      | Clinical Relevance                                        |
| --------------------------------- | --------------------------------------------------------- |
| Jitter Measures                   | Frequency instability in vocal fold vibration             |
| Shimmer Measures                  | Amplitude instability during phonation                    |
| Noise Ratios (NHR/HNR)            | Breathiness and vocal noise characteristics               |
| Nonlinear Features (PPE, spread1) | Impaired vocal motor coordination and reduced periodicity |

Several of these features are associated with Parkinson’s-related impairment in laryngeal motor control and phonatory regulation.

---

# Preprocessing & Model Development

## Data Preprocessing

* Removal of non-predictive identifier columns
* Stratified train/test split
* Standardization using `StandardScaler`
* SMOTE oversampling applied exclusively to training data
* Imbalance-aware training configuration

## Random Forest Pipeline

* `GridSearchCV` optimization
* Recall-focused hyperparameter tuning
* Clinical evaluation metrics

## Neural Network Pipeline

* TensorFlow/Keras implementation
* Dense architecture with Batch Normalization and Dropout
* Early stopping to reduce overfitting risk
* Class-weighted training

---

# Explainability Analysis

SHAP (SHapley Additive exPlanations) analysis was used to evaluate global and local feature contributions to model predictions.

The analysis consistently identified:

* **PPE**
* **spread1**
* **Jitter:DDP**

as influential acoustic biomarkers contributing to Parkinson’s classification probability.

These findings are biologically consistent with impaired vocal motor coordination and increased phonatory instability observed in Parkinson’s disease.

---

# Results

| Metric      | Default Threshold (0.5) | Optimized Threshold (~0.17) |
| ----------- | ----------------------- | --------------------------- |
| Sensitivity | 0.897                   | 1.000                       |
| Specificity | 0.900                   | 0.800                       |
| ROC-AUC     | ~0.98                   | ~0.98                       |

Following threshold optimization, the evaluation split produced zero false negatives while maintaining moderate specificity. Because missed Parkinson’s cases may delay further neurological evaluation, the workflow prioritized sensitivity during model assessment.

The results should be interpreted as exploratory rather than clinically validated due to:

* limited cohort size,
* repeated participant recordings,
* absence of external validation,
* and the use of a public benchmark dataset.

---

# Dataset & Validation Considerations

The dataset contains multiple recordings from individual participants. If strict subject-level separation is not enforced during train/test splitting, model performance estimates may be optimistic due to repeated speaker-specific characteristics appearing across evaluation splits.

This project should therefore be interpreted as a reproducible exploratory machine learning workflow rather than a clinically deployable diagnostic system.

Robust clinical generalization would require:

* subject-level cross-validation,
* larger multi-center cohorts,
* demographic diversity,
* longitudinal voice recordings,
* and independent external validation datasets.

---

# Repository Structure

```text
parkinsons_voice_analysis/
│
├── data/
│   └── parkinsons.data
│
├── notebooks/
│   └── parkinsons_voice_analysis.ipynb
│
├── figures/
│   ├── clinically_relevant_voice_biomarkers.png
│   ├── sensitivity_specificity_threshold_analysis.png
│   ├── roc_auc_clinical_evaluation.png
│   ├── correlation_heatmap.png
│   └── feature_distributions.png
│
├── models/
│   ├── random_forest.pkl
│   └── neural_network.h5
│
├── reports/
│   └── parkinsons_voice_analysis_report.pdf
│
├── requirements.txt
└── README.md
```

---

# Example Visual Outputs

## SHAP Biomarker Analysis

*SHAP summary analysis identifying clinically relevant acoustic biomarkers contributing to Parkinson’s disease classification.*

## Threshold Optimization Analysis

*Sensitivity-specificity trade-off analysis used to optimize screening-oriented decision thresholds.*

## ROC Evaluation

*ROC analysis comparing classifier discrimination performance across decision thresholds.*

---

# Requirements

Key libraries used:

```python
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
imbalanced-learn==0.12.2
tensorflow==2.16.1
shap==0.45.1
matplotlib==3.8.4
seaborn==0.13.2
missingno
```

---

# Reproducibility

## Clone Repository

```bash
git clone https://github.com/Romakhalil/parkinsons_voice_analysis.git
cd parkinsons_voice_analysis
```

## Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\\Scripts\\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Notebook

```bash
jupyter notebook
```

Run:

```text
notebooks/parkinsons_voice_analysis.ipynb
```

---

# Limitations

* Small cohort size (31 participants)
* Limited demographic diversity
* Repeated participant recordings
* No external validation cohort
* Pre-extracted features rather than raw audio analysis
* Neural network performance constrained by dataset size and recording diversity
* Potential overestimation risk if strict patient-level separation is not enforced

---

# Future Work

Future work will extend the workflow toward raw audio analysis pipelines using:

* librosa-based feature extraction,
* MFCC representations,
* spectrogram-based deep learning,
* CNN and Transformer audio architectures,
* and longitudinal voice analysis across larger multi-center cohorts.

Additional directions include:

* subject-level cross-validation,
* multimodal clinical integration,
* longitudinal disease progression modelling,
* and external validation studies.

---

# Clinical Disclaimer

This repository is intended exclusively for research and educational purposes. It does not represent a validated medical device or clinically approved diagnostic system and must not be used for medical decision-making without appropriate regulatory and clinical validation.

---

# Author

**Roma Khalil Bhurgri**
M.Sc. Data Science
Berliner Hochschule für Technik

GitHub: [Romakhalil GitHub](https://github.com/Romakhalil?utm_source=chatgpt.com)

---

# Acknowledgements

* UCI Machine Learning Repository
* Little et al. (2007) — foundational Parkinson’s voice biomarker research
* Open-source scientific Python ecosystem
