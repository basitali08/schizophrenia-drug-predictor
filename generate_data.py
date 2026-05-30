import numpy as np
import pandas as pd

np.random.seed(42)

DRUGS = ['Olanzapine', 'Risperidone', 'Clozapine', 'Haloperidol', 'Aripiprazole']
N_SAMPLES = 3000
DRUG_PRIORS = [0.25, 0.25, 0.15, 0.15, 0.20]

SYMPTOM_INFO = {
    'Age': {'mean': 35, 'std': 12, 'low': 15, 'high': 75, 'discrete': True},
    'Gender': {'mean': 0.5, 'std': 0.5, 'low': 0, 'high': 1, 'discrete': True},
    'IllnessDurationYears': {'mean': 5, 'std': 5, 'low': 0.1, 'high': 30},
    'HallucinationsScore': {'mean': 5, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'DelusionsScore': {'mean': 5, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'DisorganizedSpeechScore': {'mean': 4, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'NegativeSymptomsScore': {'mean': 5, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'CognitiveScore': {'mean': 4, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'DepressionScore': {'mean': 3, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'AnxietyScore': {'mean': 4, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'SleepDisturbanceScore': {'mean': 5, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'PreviousHospitalizations': {'mean': 2, 'std': 2, 'low': 0, 'high': 10, 'discrete': True},
    'BMI': {'mean': 27, 'std': 5, 'low': 16, 'high': 45},
    'Smoker': {'mean': 0.4, 'std': 0.49, 'low': 0, 'high': 1, 'discrete': True},
    'FamilyHistory': {'mean': 0.25, 'std': 0.43, 'low': 0, 'high': 1, 'discrete': True},
}

DRUG_WEIGHTS = {
    'Olanzapine': {
        'HallucinationsScore': 0.15, 'DelusionsScore': 0.12,
        'DisorganizedSpeechScore': 0.10, 'BMI': 0.08,
        'SleepDisturbanceScore': 0.12, 'NegativeSymptomsScore': 0.06,
    },
    'Risperidone': {
        'HallucinationsScore': 0.18, 'DelusionsScore': 0.15,
        'DisorganizedSpeechScore': 0.08, 'AnxietyScore': 0.10,
        'SleepDisturbanceScore': 0.06, 'CognitiveScore': 0.12,
    },
    'Clozapine': {
        'NegativeSymptomsScore': 0.20, 'DepressionScore': 0.15,
        'PreviousHospitalizations': 0.12, 'CognitiveScore': 0.10,
        'HallucinationsScore': 0.08, 'IllnessDurationYears': 0.10,
    },
    'Haloperidol': {
        'HallucinationsScore': 0.20, 'DelusionsScore': 0.18,
        'DisorganizedSpeechScore': 0.12, 'AnxietyScore': 0.08,
        'PreviousHospitalizations': 0.06, 'Age': 0.05,
    },
    'Aripiprazole': {
        'NegativeSymptomsScore': 0.12, 'DepressionScore': 0.10,
        'CognitiveScore': 0.15, 'BMI': -0.10,
        'AnxietyScore': 0.12, 'SleepDisturbanceScore': 0.10,
    },
}


def sample_symptom(info):
    low, high = info['low'], info['high']
    mean, std = info['mean'], info['std']
    val = np.random.normal(mean, std)
    val = np.clip(val, low, high)
    if info.get('discrete'):
        val = int(round(val))
    return val


def generate_data(n_samples=N_SAMPLES):
    rows = []
    for _ in range(n_samples):
        row = {}
        for name, info in SYMPTOM_INFO.items():
            row[name] = sample_symptom(info)
        rows.append(row)

    df = pd.DataFrame(rows)

    logits = np.zeros((n_samples, len(DRUGS)))
    for j, drug in enumerate(DRUGS):
        weights = DRUG_WEIGHTS[drug]
        for feat, w in weights.items():
            logits[:, j] += w * df[feat].values
        logits[:, j] += np.random.normal(0, 0.4, n_samples)

    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    probs = 0.7 * probs + 0.3 * np.array(DRUG_PRIORS)
    probs /= probs.sum(axis=1, keepdims=True)

    df['BestDrug'] = [
        DRUGS[i] for i in np.array([
            np.random.choice(len(DRUGS), p=row_probs)
            for row_probs in probs
        ])
    ]

    for j, drug in enumerate(DRUGS):
        score = 0
        weights = DRUG_WEIGHTS[drug]
        for feat, w in weights.items():
            score += w * 3 * df[feat].values
        base_response = 0.5 + 0.5 * (score - score.mean()) / score.std()
        df[f'{drug}_ResponseProb'] = np.clip(base_response + np.random.normal(0, 0.1, n_samples), 0.0, 1.0)

    df['PANSS_Total'] = (
        df['HallucinationsScore'] + df['DelusionsScore'] +
        df['DisorganizedSpeechScore'] + df['NegativeSymptomsScore'] +
        df['CognitiveScore'] + df['DepressionScore'] +
        df['AnxietyScore'] + df['SleepDisturbanceScore']
    )

    return df


if __name__ == '__main__':
    df = generate_data()
    df.to_csv('schizophrenia_data.csv', index=False)
    print(f"Generated {len(df)} patient records")
    print(f"Drug distribution:\n{df['BestDrug'].value_counts(normalize=True).round(3)}")
    print(f"\nSample columns: {list(df.columns[:8])}")
