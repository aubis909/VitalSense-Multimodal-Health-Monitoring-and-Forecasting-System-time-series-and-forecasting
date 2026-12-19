"""Optional model that imitates the demonstration rules, for comparison only."""
import pandas as pd

FEATURES = ('HR', 'systolic', 'diastolic', 'Temp', 'SaO2')


def snapshot(results):
    if results.empty:
        return {key: float('nan') for name in FEATURES for key in (name, name + '_delta')}, None
    fresh = results[results.fresh].set_index('signal')
    choices = {'HR': ['HR'], 'systolic': ['SysABP', 'NISysABP'],
               'diastolic': ['DiasABP', 'NIDiasABP'], 'Temp': ['Temp'], 'SaO2': ['SaO2']}
    features = {}
    selected = []
    for name, candidates in choices.items():
        available = [s for s in candidates if s in fresh.index]
        if available:
            signal = min(available, key=lambda s: (fresh.loc[s, 'age'], candidates.index(s)))
            row = fresh.loc[signal]
            selected.append(int(row.score))
            features[name] = float(row.value)
            features[name + '_delta'] = float(row.delta) if pd.notna(row.delta) else float('nan')
        else:
            features[name] = float('nan')
            features[name + '_delta'] = float('nan')
    # Require at least three distinct fresh modalities for a comparison.
    return features, (int(any(s > 0 for s in selected)) if len(selected) >= 3 else None)
