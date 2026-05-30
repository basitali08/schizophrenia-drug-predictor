import numpy as np
import pandas as pd
import joblib
import os
import sys

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, r2_score, mean_absolute_error)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, XGBRegressor

RANDOM_STATE = 42
DRUGS = ['Olanzapine', 'Risperidone', 'Clozapine', 'Haloperidol', 'Aripiprazole']
FEATURE_COLS = [
    'Age', 'Gender', 'IllnessDurationYears', 'HallucinationsScore',
    'DelusionsScore', 'DisorganizedSpeechScore', 'NegativeSymptomsScore',
    'CognitiveScore', 'DepressionScore', 'AnxietyScore', 'SleepDisturbanceScore',
    'PreviousHospitalizations', 'BMI', 'Smoker', 'FamilyHistory',
]


def log(msg):
    print(msg)
    sys.stdout.flush()


log("Loading data...")
df = pd.read_csv('schizophrenia_data.csv')
X = df[FEATURE_COLS].copy()
y = df['BestDrug'].copy()

log("Preprocessing...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

smote = SMOTE(random_state=RANDOM_STATE)
X_res, y_res = smote.fit_resample(X_scaled, y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, stratify=y_res, random_state=RANDOM_STATE
)

log(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

models = {
    'Logistic Regression': LogisticRegression(solver='lbfgs', max_iter=1000, random_state=RANDOM_STATE),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_features='sqrt', n_jobs=-1, random_state=RANDOM_STATE),
    'MLP (Neural Net)': MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', max_iter=200, random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, subsample=0.8, max_depth=5, random_state=RANDOM_STATE),
    'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, subsample=0.8, eval_metric='mlogloss', random_state=RANDOM_STATE),
}

log("\nTraining classification models...")
results = []
trained_models = {}

for name, model in models.items():
    log(f"  Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    proba = model.predict_proba(X_test)
    y_test_ohe = pd.get_dummies(y_test).reindex(columns=range(len(DRUGS)), fill_value=0)
    auc = roc_auc_score(y_test_ohe, proba, multi_class='ovr', average='weighted')

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1-Score': round(f1, 4),
        'ROC-AUC': round(auc, 4),
    })
    trained_models[name] = model
    log(f"    Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

results_df = pd.DataFrame(results)
log("\n" + "=" * 80)
log("Drug Response Prediction Results")
log("=" * 80)
log(results_df.to_string(index=False))

log("\nTraining binary classifiers (XGBoost per drug)...")
binary_results = {}
for i, drug in enumerate(DRUGS):
    y_train_bin = (y_train == i).astype(int)
    y_test_bin = (y_test == i).astype(int)
    model = XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=RANDOM_STATE)
    model.fit(X_train, y_train_bin)
    y_proba = model.predict_proba(X_test)[:, 1]
    binary_results[drug] = {
        'model': model,
        'auc': roc_auc_score(y_test_bin, y_proba),
        'y_test': y_test_bin,
        'y_proba': y_proba,
    }
    log(f"  {drug:20s} | AUC: {binary_results[drug]['auc']:.4f}")

log("\nTraining response probability regression...")
X_orig = scaler.transform(df[FEATURE_COLS].values)
all_indices = np.arange(len(df))
train_idx, test_idx = train_test_split(all_indices, test_size=0.2, stratify=le.transform(df['BestDrug']), random_state=RANDOM_STATE)
reg_results = {}
for drug in DRUGS:
    resp_col = f'{drug}_ResponseProb'
    y_train_reg = df.iloc[train_idx][resp_col].values
    y_test_reg = df.iloc[test_idx][resp_col].values
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE)
    model.fit(X_orig[train_idx], y_train_reg)
    y_pred = model.predict(X_orig[test_idx])
    r2 = r2_score(y_test_reg, y_pred)
    mae = mean_absolute_error(y_test_reg, y_pred)
    reg_results[drug] = {'model': model, 'r2': r2, 'mae': mae}
    log(f"  {drug:20s} | R²: {r2:.4f} | MAE: {mae:.4f}")

os.makedirs('models', exist_ok=True)
joblib.dump(trained_models['XGBoost'], 'models/xgboost_classifier.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le, 'models/label_encoder.pkl')
joblib.dump(FEATURE_COLS, 'models/feature_cols.pkl')
joblib.dump(DRUGS, 'models/drugs.pkl')
joblib.dump(results_df, 'models/classification_results.pkl')
log("\nAll models saved to models/")
