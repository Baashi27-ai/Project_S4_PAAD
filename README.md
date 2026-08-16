# S4 Signature in Pancreatic Ductal Adenocarcinoma (PAAD)

## A Multi-Cohort Validation Study of a 5-Gene Transcriptomic Signature

---

## 📋 Overview

This repository contains the complete computational pipeline for the **validation of the S4 signature** — a 5-gene transcriptomic signature (KRT14, KRT6A, TP63, KRT5, KRT17) — as a prognostic biomarker in Pancreatic Ductal Adenocarcinoma (PAAD).

**Key Finding:** S4-high patients have a **35.6% higher risk of death** compared to S4-low patients (Pooled HR = 1.356, 95% CI: 1.101-1.670, p = 0.004).

---

## 🧬 The S4 Signature

| Gene | Function | Role in PAAD |
|------|----------|--------------|
| **KRT14** | Basal keratin, stem cell marker | High in basal-like PAAD, poor prognosis |
| **KRT6A** | Wound healing, hyperproliferation | Cancer stemness, gemcitabine resistance |
| **TP63** | p53 family, basal cell identity | Drives squamous-like features |
| **KRT5** | Basal keratin | Co-expressed with KRT14 |
| **KRT17** | Stress-induced keratin | Validated poor prognosis marker (Nature, 2020) |

**Biological Rationale:** S4 captures the **basal-like subtype** of PAAD — the most aggressive form — using only 5 genes that can be measured via qPCR or IHC.

---

## 📊 Key Results

### Meta-Analysis Summary

| Metric | Value |
|--------|-------|
| **Total Cohorts** | 5 |
| **Total Samples** | 785 |
| **Samples with Survival** | 607 |
| **Pooled HR (Random-Effects)** | **1.356** |
| **95% CI** | **1.101 - 1.670** |
| **p-value** | **0.004** |
| **Interpretation** | S4-high = 35.6% higher risk of death |

### Cohort-Level Results

| Cohort | Platform | n | HR | 95% CI | p-value |
|--------|----------|---|-----|--------|---------|
| ICGC_AU | RNA-seq | 176 | 1.41 | 0.93 - 2.12 | 0.103 |
| ICGC_CA | RNA-seq | 95 | **2.44** | **1.45 - 4.11** | **0.0006** |
| GSE78229 | Microarray | 49 | **2.15** | **1.02 - 4.52** | **0.040** |
| E-MTAB-6134 | Microarray | 287 | 1.03 | 0.77 - 1.38 | 0.837 |
| TCGA-PAAD | RNA-seq | 178 | **1.68** | **1.10 - 2.56** | **0.016** |

### External Validation (TCGA-PAAD)

| Metric | Value |
|--------|-------|
| **HR** | **1.681** |
| **95% CI** | **1.103 - 2.563** |
| **p-value** | **0.016** |
| **Median Survival S4-high** | 16.4 months |
| **Median Survival S4-low** | 21.9 months |

**Verdict:** ✅ S4 is **EXTERNALLY VALIDATED** in TCGA-PAAD.

---

## 💊 Drug Response Prediction

### Key Finding: S4-high PAAD cells are HDAC Inhibitor Sensitive

| Drug | Mechanism | FDA Status | Effect |
|------|-----------|------------|--------|
| **Trichostatin-A** | HDAC Inhibitor | ✅ FDA-approved | S4-high MORE sensitive |
| **BEBT-908** | PI3K/HDAC Inhibitor | Phase II | S4-high MORE sensitive |
| **Mocetinostat** | HDAC Inhibitor | Phase II | S4-high MORE sensitive |
| **AZD4573** | CDK9 Inhibitor | Phase I/II | S4-high MORE sensitive |

**Clinical Implication:** S4-high PAAD patients may benefit from **HDAC inhibitor therapy**, with Trichostatin-A offering an immediate repurposing opportunity.

---

## 🔬 Biomarker Comparison

S4 was compared against **16 clinical biomarkers** in TCGA-PAAD:

| Biomarker | Direction | p-value | Interpretation |
|-----------|-----------|---------|----------------|
| **Days to Sample Collection** | S4-high LOWER | **0.0009** | S4-high tumors collected sooner |
| **OS_MONTHS** | S4-high LOWER | **0.0020** | S4-high = worse survival |
| **TBL_SCORE** | S4-high HIGHER | **0.0137** | S4-high = more immune-infiltrated |
| **Sample Initial Weight** | S4-high HIGHER | **0.0481** | S4-high tumors larger |

**No correlation with TMB, MSI, or genomic instability** — S4 is an **independent** biomarker.

---

## 📂 Repository Structure

Project_S4_PAAD/
│
├── Code/
│ ├── analysis/
│ │ ├── s4_classifier.py # S4 score computation
│ │ ├── survival_analysis.py # KM + Cox regression
│ │ ├── meta_analysis.py # Meta-analysis
│ │ ├── drug_response_analysis.py # PRISM drug sensitivity
│ │ └── compare_s4_with_biomarkers.py # Biomarker comparison
│ ├── data_processing/
│ │ └── preprocess_cohorts.py # Data preprocessing
│ └── requirements.txt # Python dependencies
│
├── Results/
│ ├── survival_analysis/
│ │ ├── figures/ # KM plots, forest plots
│ │ └── tables/ # Summary CSVs
│ ├── drug_response/
│ │ ├── figures/ # Drug response plots
│ │ └── tables/ # Drug correlation CSVs
│ ├── biomarker_comparison/
│ │ ├── figures/ # Boxplots
│ │ └── tables/ # Biomarker comparison CSV
│ └── s4_classification/ # S4 labels for all cohorts
│
└── README.md

text

---

## 🛠️ Requirements

```bash
pip install -r requirements.txt
Python 3.8+ with:

pandas >= 2.0.0

numpy >= 1.24.0

lifelines >= 0.27.0

matplotlib >= 3.7.0

seaborn >= 0.12.0

scipy >= 1.10.0

statsmodels >= 0.14.0

🚀 How to Run
1. Preprocess Data
bash
python Code/data_processing/preprocess_cohorts.py
2. Compute S4 Scores
bash
python Code/analysis/s4_classifier.py
3. Run Survival Analysis
bash
python Code/analysis/survival_analysis.py
4. Meta-Analysis
bash
python Code/analysis/meta_analysis.py
5. Drug Response Prediction
bash
python Code/analysis/drug_response_analysis.py
6. Biomarker Comparison
bash
python Code/analysis/compare_s4_with_biomarkers.py
📊 Cohorts Included
Cohort	Platform	Samples	Survival Data
ICGC_AU	RNA-seq	177	✅
ICGC_CA	RNA-seq	96	✅
GSE78229	Microarray	50	✅
E-MTAB-6134	Microarray	308	✅
TCGA-PAAD	RNA-seq	178	✅
TOTAL	—	785	607 with survival
 Key Findings Summary
Finding	Evidence
S4 is a prognostic biomarker	Pooled HR = 1.356, p = 0.004
S4 is externally validated	TCGA-PAAD: HR = 1.681, p = 0.016
S4 predicts drug response	HDAC inhibitors in S4-high PAAD
S4 is independent of TMB/MSI	No correlation with genomic biomarkers
S4-high tumors are immune-infiltrated	Higher TBL_SCORE (p = 0.014)
📝 Citation
If you use this code or findings in your research, please cite:

Baashi, B. R. C. (2026). S4 Signature in Pancreatic Ductal Adenocarcinoma: A Multi-Cohort Validation Study. bioRxiv. (Preprint forthcoming)

📧 Contact
For questions, collaborations, or feedback:

GitHub: Baashi27-ai

Email: bhaskarch.1602@gmail.com

LinkedIn: linkedin.com/in/bhaskararao-ch-6b8316206

📜 License
This project is licensed under the MIT License — see the LICENSE file for details.

🙏 Acknowledgments
TCGA Research Network

ICGC, CPTAC, GEO, ArrayExpress consortia

Open-source community for analytical tools

✅ Reproducibility
All code is provided. Data is publicly available from:

ICGC Data Portal

GEO

ArrayExpress

cBioPortal
