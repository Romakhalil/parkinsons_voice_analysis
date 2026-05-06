# Parkinson's Disease Detection from Voice Biomarkers

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-green)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Abstract

This project presents an end-to-end machine learning pipeline for the non-invasive detection of Parkinson's disease using acoustic voice biomarkers. Using the UCI Parkinson's dataset (195 recordings, 22 features), we develop and compare a Random Forest classifier and a Keras-based neural network, evaluated using clinically relevant metrics — specifically sensitivity and specificity rather than accuracy alone.

Post-hoc explainability is provided via SHAP analysis, and decision threshold optimization is applied to align model behaviour with clinical screening priorities. The final model achieves **100% sensitivity** and **80% specificity** after threshold optimization, with a **ROC-AUC of ~0.98**. SHAP analysis identifies **spread1, PPE, and Jitter:DDP** as the most influential voice biomarkers for disease classification.

---

## Clinical Context

Parkinson's disease disrupts the fine motor control of the laryngeal muscles, producing measurable changes in voice — including increased pitch instability (jitter), amplitude variation (shimmer), and elevated noise levels — that can appear before other motor symptoms become clinically apparent. Voice-based biomarkers offer a scalable, non-invasive screening approach that can be collected remotely and at low cost.

In this project, **sensitivity is prioritized over accuracy**: a missed Parkinson's diagnosis (false negative) carries substantially greater clinical risk than an unnecessary follow-up test (false positive).

---

## Pipeline

```
Raw Data → EDA → Preprocessing → Random Forest → Neural Network
        → Model Comparison → SHAP Explainability → Threshold Optimization
                → Clinical Interpretation
```

| Stage | Description |
|---|---|
| EDA | Class distribution, feature distributions, correlation heatmap, boxplots |
| Preprocessing | Drop identifier, stratified split, SMOTE (train only), StandardScaler |
| Random Forest | GridSearchCV optimized for recall, clinical evaluation function |
| Neural Network | Keras with Dropout + BatchNorm, EarlyStopping, class weights |
| Model Comparison | Side-by-side metrics, bar chart visualization |
| SHAP | Global importance (bar), beeswarm, waterfall plots for individual cases |
| Threshold Optimization | Sensitivity/specificity curve, optimal threshold selection |

---

## Results

| Metric | Default Threshold (0.5) | Optimized Threshold (~0.17) |
|---|---|---|
| Sensitivity | 0.897 | **1.000** |
| Specificity | 0.900 | 0.800 |
| ROC-AUC | ~0.98 | ~0.98 |
| False Negatives | >0 | **0** |

**Top voice biomarkers identified by SHAP:**
1. `spread1` — nonlinear measure of fundamental frequency variation
2. `PPE` — pitch period entropy; irregularity in vocal pitch cycles
3. `Jitter:DDP` — cycle-to-cycle frequency variation

These features are clinically consistent with Parkinson's-related impairment of laryngeal motor control.

---

## Repository Structure

```
parkinsons_voice_analysis/
│
├── data/                     
│   └── parkinsons.data           # UCI Parkinson's dataset
│
├── notebooks/
│   └── parkinsons_voice_analysis.ipynb   # Main end-to-end analysis
│
├── figures/                     # All generated visualizations
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── boxplots.png
│   ├── violin_plots.png
│   └── missing_data_matrix.png
│
├── models/                      # Trained models
│   ├── random_forest.pkl
│   └── neural_network.h5
│
├── reports/
│   └── parkinsons_voice_analysis_report.pdf   # Project report
│
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Romakhalil/parkinsons_voice_analysis.git
cd parkinsons_voice_analysis
```

**2. Download the dataset**

Download from [UCI ML Repository](https://archive.ics.uci.edu/dataset/174/parkinsons) and place `parkinsons.data` in the `data/` folder.

**3. Create and activate virtual environment**
```bash
# Create
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — Mac/Linux
source venv/bin/activate
```

**4. Install dependencies**
```bash
pip install -r requirements.txt
```

**5. Launch Jupyter Notebook**
```bash
jupyter notebook
```

Open `notebooks/parkinsons_voice_analysis.ipynb` and run all cells top to bottom.

---

## Requirements

Key libraries used:

```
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

Full list available in `requirements.txt`.

---

## Limitations

- Small dataset (195 samples from 31 individuals) — limits generalizability
- Pre-extracted features — raw audio signals not directly analyzed
- Limited demographic diversity — single cohort
- No external validation dataset
- Deep learning performance constrained by dataset size

Future work will focus on raw audio pipelines using `librosa`, larger multi-center cohorts, and longitudinal tracking of voice changes over time.

---

## Clinical Disclaimer

This project is for **research and educational purposes only**. It is not a validated diagnostic tool and must not be used for clinical decision-making without appropriate regulatory approval (e.g., CE marking under EU MDR).

---

## Author

**Roma Khalil Bhurgri**  
M.Sc. Data Science — Berliner Hochschule für Technik (BHT Berlin)  
romakhalil803@gmail.com  
[GitHub](https://github.com/Romakhalil) · [LinkedIn](https://linkedin.com/in/roma-khalil-bhurgri-a63a95387)

---

## Acknowledgements

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/174/parkinsons) — dataset source
- Little et al. (2007) — original Parkinson's voice biomarker research
- Built as part of preparation for clinical AI research in digital health
