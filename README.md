# Schizophrenia Drug Response Predictor

A machine learning system that predicts the most effective antipsychotic drug for schizophrenia patients based on symptoms and clinical history.

## How it works

1. Enter patient data (age, symptoms, history)
2. Model predicts which of 5 drugs will work best
3. Shows confidence score and response probability

## Quick Start

```bash
pip install -r requirements.txt
python generate_data.py       # creates 3000 patient records
python train_models.py         # trains 6 models, saves best
streamlit run streamlit_app.py # launches dashboard
```

## Project Structure

| File | Purpose |
|------|---------|
| `generate_data.py` | Synthetic patient data generator (3000 records, 15 features) |
| `train_models.py` | 6 classifiers + binary + regression |
| `evaluate.py` | Confusion matrices, ROC curves, feature importance |
| `streamlit_app.py` | Doctor's dashboard |
| `paper.tex` | Research paper |

## Drugs Predicted

- Olanzapine
- Risperidone
- Clozapine
- Haloperidol
- Aripiprazole

## Author

**Basit Ali** — Abdul Wali Khan University Mardan, Pakistan
