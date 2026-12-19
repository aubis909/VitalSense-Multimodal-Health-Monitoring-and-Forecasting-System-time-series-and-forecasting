"""Read PhysioNet 2012 records from the original archive."""
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[1] / 'data' / 'set-a.zip'
SIGNALS = {
    'HR': ('Heart rate', 'bpm'),
    'SysABP': ('Systolic pressure · invasive', 'mmHg'),
    'NISysABP': ('Systolic pressure · non-invasive', 'mmHg'),
    'DiasABP': ('Diastolic pressure · invasive', 'mmHg'),
    'NIDiasABP': ('Diastolic pressure · non-invasive', 'mmHg'),
    'Temp': ('Temperature', '°C'),
    'SaO2': ('Arterial oxygen saturation', '%'),
}
# Broad data-quality limits, not clinical thresholds.
LIMITS = {'HR': (10, 300), 'SysABP': (20, 300), 'NISysABP': (20, 300),
          'DiasABP': (10, 220), 'NIDiasABP': (10, 220),
          'Temp': (25, 45), 'SaO2': (1, 100)}


def patient_ids(archive=ARCHIVE):
    with ZipFile(archive) as z:
        return sorted(Path(n).stem for n in z.namelist() if n.startswith('set-a/') and n.endswith('.txt'))


def read_patient(patient_id, archive=ARCHIVE):
    if not str(patient_id).isdigit():
        raise ValueError('Invalid record ID')
    with ZipFile(archive) as z:
        rows = csv.DictReader(io.StringIO(z.read(f'set-a/{patient_id}.txt').decode('utf-8-sig')))
        records = []
        for row in rows:
            signal = row['Parameter']
            if signal not in SIGNALS:
                continue
            try:
                hours, minutes = map(int, row['Time'].split(':'))
                value = float(row['Value'])
                lo, hi = LIMITS[signal]
                if hours < 0 or not 0 <= minutes < 60 or not lo <= value <= hi:
                    continue
                records.append((hours * 60 + minutes, signal, value))
            except (ValueError, TypeError):
                continue
    frame = pd.DataFrame(records, columns=['minute', 'signal', 'value'])
    # Multiple values at the same time for one signal are averaged.
    return frame.groupby(['minute', 'signal'], as_index=False)['value'].mean().sort_values('minute')
