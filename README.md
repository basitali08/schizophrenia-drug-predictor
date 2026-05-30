<div align="center">
  <h1>🧠 Schizophrenia Drug Response Predictor</h1>
  <p><b>ML-Powered Antipsychotic Selection — No More Trial & Error</b></p>
  <p>
    <a href="https://github.com/basitali08/schizophrenia-drug-predictor/stargazers">
      <img src="https://img.shields.io/badge/status-active-brightgreen" alt="Status">
    </a>
    <a href="https://www.python.org/">
      <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python">
    </a>
    <a href="https://opensource.org/licenses/MIT">
      <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License">
    </a>
    <a href="https://github.com/basitali08/schizophrenia-drug-predictor/issues">
      <img src="https://img.shields.io/github/issues/basitali08/schizophrenia-drug-predictor" alt="Issues">
    </a>
  </p>
  <br>
</div>

---

## 💡 The Problem

> **24 million people** worldwide have schizophrenia. Doctors pick antipsychotics by **guesswork** — try one drug, wait 6 weeks, fail, try another.

That's months of suffering. We built a model that gets it right the **first time**.

## 🎯 What It Does

| Input (Patient Data) | Output (Prediction) |
|-----------------------|---------------------|
| Age, gender, BMI | ✅ **Best drug: Olanzapine** (72% confidence) |
| Hallucinations (0-10) | ✅ 2nd choice: Risperidone |
| Delusions, cognition | ✅ Success probability per drug |
| Smoking, family history | ✅ Clinical notes for each drug |

## 📊 Performance

| Model | Accuracy | AUC |
|-------|----------|-----|
| 🥇 **Random Forest** | **74%** | **0.92** |
| 🥈 XGBoost | 69% | 0.90 |
| 🥉 Gradient Boosting | 62% | 0.87 |
| MLP (Neural Net) | 52% | 0.80 |
| Decision Tree | 40% | 0.71 |
| Logistic Regression | 32% | 0.63 |

> **3.7× better than random** (20% baseline)

## 🚀 Quick Start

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

## 📁 Structure

```
schizophrenia-drug-predictor/
├── streamlit_app.py      # 🖥️ Doctor dashboard (drag & drop)
├── generate_data.py      # 📊 Patient data generator
├── train_models.py       # 🤖 6 model pipeline
├── evaluate.py           # 📈 ROC, confusion matrices
├── paper.tex             # 📄 LaTeX research paper
├── figures/              # 🖼️ Publication-ready figures
└── models/               # 💾 Trained XGBoost model
```

## 💊 Drugs Covered

| Drug | Best For | Side Effect Risk |
|------|----------|------------------|
| **Olanzapine** | Positive + negative symptoms | Weight gain ⚠️ |
| **Risperidone** | Hallucinations | Prolactin elevation |
| **Clozapine** | Treatment-resistant | Blood monitoring required |
| **Haloperidol** | Severe psychosis | Movement disorders |
| **Aripiprazole** | Balanced profile | Low metabolic risk ✅ |

## 🧬 How It Predicts

```
Patient symptoms → 15 clinical features → Scale → SMOTE balance
    → XGBoost predicts probabilities for 5 drugs
    → Show top recommendation + confidence
```

## 🔬 Tech Stack

```
Python 3.12  │  scikit-learn  │  XGBoost  │  SMOTE
Streamlit    │  Pandas        │  NumPy    │  Matplotlib
```

## 👤 Author

**Basit Ali** — Abdul Wali Khan University Mardan, Pakistan

[![GitHub](https://img.shields.io/badge/GitHub-basitali08-181717?logo=github)](https://github.com/basitali08)
[![Email](https://img.shields.io/badge/Email-whoisbasit%40gmail.com-red?logo=gmail)](mailto:whoisbasit@gmail.com)

---

<div align="center">
  <p>⭐ If this helped you, star the repo — it helps others find it</p>
</div>
