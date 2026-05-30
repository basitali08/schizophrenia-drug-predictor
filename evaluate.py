import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (ConfusionMatrixDisplay, roc_curve, auc)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
DRUGS = ['Olanzapine', 'Risperidone', 'Clozapine', 'Haloperidol', 'Aripiprazole']
FEATURE_COLS = [
    'Age', 'Gender', 'IllnessDurationYears', 'HallucinationsScore',
    'DelusionsScore', 'DisorganizedSpeechScore', 'NegativeSymptomsScore',
    'CognitiveScore', 'DepressionScore', 'AnxietyScore', 'SleepDisturbanceScore',
    'PreviousHospitalizations', 'BMI', 'Smoker', 'FamilyHistory',
]

sns.set_style('whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 300})


def plot_class_distribution(df, save_dir='figures'):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df['BestDrug'].value_counts()
    colors = sns.color_palette('Set2', len(counts))
    ax.bar(counts.index, counts.values, color=colors, edgecolor='black')
    ax.set_xlabel('Drug', fontsize=12)
    ax.set_ylabel('Number of Patients', fontsize=12)
    ax.set_title('Distribution of Patients Across Best Drug', fontsize=14)
    for i, (_, v) in enumerate(counts.items()):
        ax.text(i, v + 10, str(v), ha='center', fontsize=9)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/class_distribution.png', bbox_inches='tight')
    plt.close()


def plot_confusion_matrices(models, X_test, y_test, save_dir='figures'):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    for ax, (name, model) in zip(axes, list(models.items())[:5]):
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, ax=ax, cmap='Blues',
            normalize='true', colorbar=False
        )
        ax.set_title(name, fontsize=12)
        ax.set_xticklabels(DRUGS, rotation=20, ha='right', fontsize=7)
        ax.set_yticklabels(DRUGS, fontsize=7)
    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/confusion_matrices.png', bbox_inches='tight')
    plt.close()


def plot_roc_curves(models, X_test, y_test, save_dir='figures'):
    y_test_dummies = pd.get_dummies(y_test)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    xgb_model = models.get('XGBoost') or models.get('Random Forest')
    proba = xgb_model.predict_proba(X_test)
    for i, drug in enumerate(DRUGS):
        fpr, tpr, _ = roc_curve(y_test_dummies[i], proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=colors[i], label=f'{drug} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC-AUC Curves per Drug (XGBoost)', fontsize=14)
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/roc_curves.png', bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, save_dir='figures'):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [FEATURE_COLS[i].replace('Score', '').replace('Years', ' Yrs') for i in indices[::-1]]
    ax.barh(range(10), importances[indices][::-1], color='steelblue')
    ax.set_yticks(range(10))
    ax.set_yticklabels(labels)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title('Top 10 Predictors of Drug Response', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/feature_importance.png', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    df = pd.read_csv('schizophrenia_data.csv')
    X = df[FEATURE_COLS]
    y = df['BestDrug']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_scaled, y_encoded)

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, stratify=y_res, random_state=RANDOM_STATE
    )

    models = {
        'Logistic Regression': LogisticRegression(solver='lbfgs', max_iter=1000, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_features='sqrt', n_jobs=-1, random_state=RANDOM_STATE),
        'MLP': MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', max_iter=200, random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, subsample=0.8, max_depth=5, random_state=RANDOM_STATE),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, subsample=0.8, eval_metric='mlogloss', random_state=RANDOM_STATE),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)

    plot_class_distribution(df)
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    plot_feature_importance(models['XGBoost'])

    print("\nAll figures saved to figures/")
