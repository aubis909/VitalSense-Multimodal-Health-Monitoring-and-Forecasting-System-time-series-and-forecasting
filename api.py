"""Read-only local API for replaying selected observations."""
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from tsfa.analysis import analyze
from tsfa.data import patient_ids, read_patient
from tsfa.model import snapshot

app = FastAPI(title='TSFA educational replay', version='1.0')


@lru_cache(maxsize=1)
def ids():
    return set(patient_ids())


@app.get('/patients')
def patients():
    return {'record_ids': sorted(ids())}


@app.get('/patients/{record_id}/snapshot')
def get_snapshot(record_id: str, minute: int = Query(ge=0, le=2880),
                 max_age: int = Query(default=120, ge=15, le=240)):
    if record_id not in ids():
        raise HTTPException(status_code=404, detail='Record not found')
    results = analyze(read_patient(record_id), minute, max_age)
    _, label = snapshot(results)
    # JSON conversion handles missing deltas as null.
    import json
    return {'record_id': record_id, 'minute': minute, 'review_flag': label,
            'readings': json.loads(results.to_json(orient='records')),
            'notice': 'Educational replay only; not validated for clinical use.'}
