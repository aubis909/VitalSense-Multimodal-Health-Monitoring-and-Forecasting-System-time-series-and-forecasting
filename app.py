"""Streamlit replay dashboard for the TSFA educational prototype."""
from pathlib import Path
import time

import joblib
import pandas as pd
import streamlit as st

from tsfa.analysis import BANDS, analyze, backtest, forecast
from tsfa.data import ARCHIVE, SIGNALS, patient_ids, read_patient
from tsfa.model import snapshot

st.set_page_config(page_title='TSFA | Vital monitoring', page_icon='🫀', layout='wide')


@st.cache_data
def get_ids():
    return patient_ids()


@st.cache_data
def get_record(patient):
    return read_patient(patient)


@st.cache_resource
def get_model(path):
    return joblib.load(path)


st.title('TSFA · Vital monitoring')
st.caption('Educational replay of de-identified ICU observations · PhysioNet 2012, set A')
st.warning('Research demonstration only. Flags and forecasts are unvalidated and must not guide patient care.')
if not ARCHIVE.exists():
    st.error('Dataset missing. Run python download_data.py first.')
    st.stop()

ids = get_ids()
with st.sidebar:
    st.header('Replay controls')
    patient = st.selectbox('ICU record', ids)
    max_age = st.slider('Maximum reading age (minutes)', 15, 240, 120, 15)
    window = st.slider('Forecast window (observations)', 2, 8, 3)
    playing = st.toggle('Play replay', value=False)

frame = get_record(patient)
if frame.empty:
    st.info('This record has no usable selected signals. Choose another record.')
    st.stop()
end = int(frame.minute.max())
@st.fragment(run_every=2 if playing else None)
def render_replay():
    key = 'replay_' + patient
    if key not in st.session_state:
        st.session_state[key] = min(end, 360)
    if playing:
        now = time.monotonic()
        last = st.session_state.get('last_tick', now)
        if now - last >= 2:
            st.session_state[key] = min(end, st.session_state[key] + 15)
            st.session_state['last_tick'] = now
        elif 'last_tick' not in st.session_state:
            st.session_state['last_tick'] = now
    else:
        st.session_state.pop('last_tick', None)
    minute = st.slider('Replay time since ICU admission (minutes)', 0, max(1, end), key=key)
    history = frame[frame.minute <= minute]
    results = analyze(frame, minute, max_age)
    if results.empty:
        st.info('No selected observations yet. Advance the replay time.')
        st.stop()

    features, label = snapshot(results)
    fresh = results[results.fresh]
    dominant = fresh.sort_values('score', ascending=False).iloc[0] if not fresh.empty else None
    c1, c2, c3 = st.columns(3)
    c1.metric('Elapsed time', f'{minute // 60}h {minute % 60:02d}m')
    c2.metric('Fresh signal types', len(fresh))
    c3.metric('Rule status', 'Insufficient data' if label is None else 'Review flag' if label else 'No flag')
    if dominant is not None and dominant.score > 0:
        st.info(f'Highest flagged signal · {SIGNALS[dominant.signal][0]}')

    overview, trends, evaluation = st.tabs(['Current readings', 'Trends & forecast', 'Evaluation'])
    with overview:
        rows = []
        for signal in SIGNALS:
            match = results[results.signal == signal]
            name, unit = SIGNALS[signal]
            if match.empty:
                rows.append({'Signal': name, 'Reading': '—', 'Age (min)': None, 'Status': 'Missing'})
                continue
            r = match.iloc[0]
            status = ('Stale' if not r.fresh else ', '.join(x for x, yes in [('Outside band', r.outside), ('Jump', r.sudden)] if yes) or 'Within demo band')
            rows.append({'Signal': name, 'Reading': f'{r.value:.1f} {unit}', 'Age (min)': int(r.age), 'Status': status})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        with st.expander('How the flags work'):
            st.write('Each fresh signal receives 2 points outside its demo band and 1 point for a large change since its previous reading within the age limit. The latest pressure method is used for each pressure type. At least three fresh modalities are required for an overall status.')
            st.dataframe(pd.DataFrame([{'Signal': SIGNALS[s][0], 'Band': f'{lo}–{hi}', 'Jump size': jump} for s, (lo, hi, jump) in BANDS.items()]), hide_index=True)
        path = Path('models/rule_comparison.joblib')
        if path.exists() and label is not None:
            model = get_model(path)
            predicted = int(model.predict(pd.DataFrame([features]))[0])
            st.write('Random Forest rule imitation', 'Review flag' if predicted else 'No flag')
            st.caption('Trained to imitate these demo rules. Its output is not a clinical prediction.')

    with trends:
        signal = st.selectbox('Signal to plot', list(SIGNALS), format_func=lambda s: SIGNALS[s][0])
        group = history[history.signal == signal].sort_values('minute')
        if group.empty:
            st.info('No observations for this signal at the selected time.')
        else:
            chart = group.set_index('minute')[['value']].rename(columns={'value': f'{SIGNALS[signal][0]} ({SIGNALS[signal][1]})'})
            st.line_chart(chart, x_label='Minutes since admission')
            estimate = forecast(group, window)
            if estimate is not None:
                st.metric('Next observation · rolling mean', f'{estimate:.1f} {SIGNALS[signal][1]}')
                st.caption('The next observation time is unknown. The estimate uses only past readings.')

    with evaluation:
        st.subheader('Forecast backtest for this replay')
        metrics = backtest(history, window)
        if metrics.empty:
            st.info('More observations are needed for backtesting.')
        else:
            metrics['signal'] = metrics.signal.map(lambda s: SIGNALS[s][0])
            st.dataframe(metrics.round(2), hide_index=True, width='stretch')
        st.caption('MAE uses one-observation-ahead predictions. Compare the rolling mean with the last observed value on the same points.')
        report = Path('models/evaluation.txt')
        if report.exists():
            st.subheader('Random Forest comparison')
            st.code(report.read_text(encoding='utf-8'))


render_replay()
