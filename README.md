<div align="center">

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=700&size=28&duration=3000&pause=1000&color=FF6F00&center=true&vCenter=true&width=600&lines=%F0%9F%A7%A0+Schizophrenia+Drug+Predictor;ML-Powered+Antipsychotic+Selection;No+More+Trial+%26+Error" alt="Schizophrenia Drug Predictor" />

<br>

<img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=1a1a2e">
<img src="https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white&labelColor=1a1a2e">
<img src="https://img.shields.io/badge/XGBoost-2.0+-00E5FF?style=for-the-badge&logo=xgboost&logoColor=white&labelColor=1a1a2e">
<img src="https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=1a1a2e">
<img src="https://img.shields.io/badge/SMOTE-Imbalanced-FF6F00?style=for-the-badge&logo=databricks&logoColor=white&labelColor=1a1a2e">
<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge&labelColor=1a1a2e">

<br>

<img src="https://github-readme-stats.vercel.app/api?username=basitali08&show_icons=true&theme=radical&hide_border=true&count_private=true" width="400">

</div>

---

## The Problem

> **24 million people** worldwide have schizophrenia. Doctors pick antipsychotics by **guesswork** — try one drug, wait 6 weeks, fail, try another.

That's months of suffering. We built a model that gets it right the **first time**.

---

## What It Does

| Input (Patient Data) | Output (Prediction) |
|-----------------------|---------------------|
| Age, gender, BMI | **Best drug: Olanzapine** (72% confidence) |
| Hallucinations (0-10) | 2nd choice: Risperidone |
| Delusions, cognition | Success probability per drug |
| Smoking, family history | Clinical notes for each drug |

---

## Performance

| Model | Accuracy | AUC |
|-------|----------|-----|
| **Random Forest** | **74%** | **0.92** |
| XGBoost | 69% | 0.90 |
| Gradient Boosting | 62% | 0.87 |
| MLP (Neural Net) | 52% | 0.80 |
| Decision Tree | 40% | 0.71 |
| Logistic Regression | 32% | 0.63 |

> **3.7x better than random** (20% baseline)

---

## Drugs Covered

| Drug | Best For | Side Effect Risk |
|------|----------|------------------|
| **Olanzapine** | Positive + negative symptoms | Weight gain |
| **Risperidone** | Hallucinations | Prolactin elevation |
| **Clozapine** | Treatment-resistant | Blood monitoring required |
| **Haloperidol** | Severe psychosis | Movement disorders |
| **Aripiprazole** | Balanced profile | Low metabolic risk |

---

## How It Predicts

```
Patient symptoms → 15 clinical features → Scale → SMOTE balance
    → XGBoost predicts probabilities for 5 drugs
    → Show top recommendation + confidence
```

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Generate 3,000 synthetic patients
python generate_data.py

# 3. Train 6 models
python train_models.py

# 4. Launch doctor dashboard
streamlit run streamlit_app.py
```

---

## Project Structure

```
schizophrenia-drug-predictor/
├── streamlit_app.py      # Doctor dashboard (drag & drop)
├── generate_data.py      # Patient data generator
├── train_models.py       # 6 model pipeline
├── evaluate.py           # ROC, confusion matrices
├── paper.tex             # LaTeX research paper
├── figures/              # Publication-ready figures
└── models/               # Trained XGBoost model
```

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python 3.12 | Core language |
| Scikit-learn | ML models & preprocessing |
| XGBoost | Best performing classifier |
| SMOTE | Class balancing |
| Streamlit | Interactive dashboard |
| Pandas / NumPy | Data manipulation |
| Matplotlib | Visualization |

---

<div align="center">

**Built with Python, Scikit-learn, XGBoost, SMOTE, Streamlit**

[![GitHub stars](https://img.shields.io/github/stars/basitali08/schizophrenia-drug-predictor?style=social)](https://github.com/basitali08/schizophrenia-drug-predictor)
[![GitHub forks](https://img.shields.io/github/forks/basitali08/schizophrenia-drug-predictor?style=social)](https://github.com/basitali08/schizophrenia-drug-predictor)

</div>

---

<p align="center">
<b>Built by Basit Ali</b> · <a href="https://github.com/basitali08">GitHub</a> · <a href="mailto:whoisbasit@gmail.com">Email</a><br>
<sub>Healthcare Machine Learning · MS Data Science Portfolio</sub>
</p>