"""Transparent demonstration rules and observation-based forecasts."""
import pandas as pd

from tsfa.data import SIGNALS

# Illustrative bands and jumps for this prototype. They are not clinical criteria.
BANDS = {'HR': (50, 110, 30), 'SysABP': (90, 160, 35),
         'NISysABP': (90, 160, 35), 'DiasABP': (50, 100, 25),
         'NIDiasABP': (50, 100, 25), 'Temp': (36, 38, 1.5),
         'SaO2': (94, 100, 5)}


def analyze(frame, minute, max_age=120):
    history = frame[frame.minute <= minute]
    results = []
    for signal, group in history.groupby('signal'):
        group = group.sort_values('minute')
        last = group.iloc[-1]
        age = int(minute - last.minute)
        value = float(last.value)
        previous = group.iloc[-2] if len(group) > 1 else None
        delta = value - float(previous.value) if previous is not None else None
        lo, hi, jump = BANDS[signal]
        fresh = age <= max_age
        outside = fresh and not lo <= value <= hi
        sudden = (fresh and previous is not None and last.minute - previous.minute <= max_age
                  and abs(delta) >= jump)
        score = int(outside) * 2 + int(sudden)
        results.append({'signal': signal, 'value': value, 'age': age, 'delta': delta,
                        'fresh': fresh, 'outside': outside, 'sudden': bool(sudden), 'score': score})
    return pd.DataFrame(results, columns=['signal', 'value', 'age', 'delta', 'fresh', 'outside', 'sudden', 'score'])


def forecast(group, window=3):
    """Next observation estimate from the last window of observed values."""
    values = group.sort_values('minute').value
    return float(values.tail(window).mean()) if len(values) >= 2 else None


def backtest(frame, window=3):
    """Expanding chronological one-observation-ahead MAE per signal."""
    rows = []
    for signal, group in frame.groupby('signal'):
        values = group.sort_values('minute').value.reset_index(drop=True)
        prediction = values.shift(1).rolling(window, min_periods=2).mean()
        valid = prediction.notna()
        if valid.any():
            rows.append({'signal': signal, 'n': int(valid.sum()),
                         'rolling_mae': float((values[valid] - prediction[valid]).abs().mean()),
                         'last_value_mae': float((values[valid] - values.shift(1)[valid]).abs().mean())})
    return pd.DataFrame(rows, columns=['signal', 'n', 'rolling_mae', 'last_value_mae'])
