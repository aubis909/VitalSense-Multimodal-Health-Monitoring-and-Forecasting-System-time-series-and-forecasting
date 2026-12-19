"""Train a patient-held-out rule-imitation model. No clinical outcome is used."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from tsfa.analysis import analyze
from tsfa.data import patient_ids, read_patient
from tsfa.model import snapshot


def main():
    rows, labels, groups = [], [], []
    # Deterministic spread across archive IDs, limited for a quick demo.
    ids = patient_ids()[::6]
    for patient in ids:
        frame = read_patient(patient)
        if frame.empty:
            continue
        times = sorted(frame.minute.unique())
        for fraction in (0.25, 0.5, 0.75, 1.0):
            minute = times[min(int(len(times) * fraction), len(times) - 1)]
            features, label = snapshot(analyze(frame, minute))
            if label is not None:
                rows.append(features)
                labels.append(label)
                groups.append(patient)
    X = pd.DataFrame(rows)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, labels, groups))
    y = pd.Series(labels)
    model = make_pipeline(SimpleImputer(strategy='constant', fill_value=-999),
                          RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                                 random_state=42, n_jobs=-1))
    model.fit(X.iloc[train], y.iloc[train])
    pred = model.predict(X.iloc[test])
    report = (f'Rule imitation only. No clinical outcome validation.\n'
              f'Train snapshots: {len(train)}; test snapshots: {len(test)}\n'
              f'Train records: {len(set(groups[i] for i in train))}; '
              f'test records: {len(set(groups[i] for i in test))}\n'
              + classification_report(y.iloc[test], pred, labels=[0, 1], zero_division=0)
              + '\nConfusion matrix [no flag, flag]:\n' + str(confusion_matrix(y.iloc[test], pred, labels=[0, 1])))
    Path('models').mkdir(exist_ok=True)
    joblib.dump(model, 'models/rule_comparison.joblib')
    Path('models/evaluation.txt').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
