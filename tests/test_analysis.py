import unittest

import pandas as pd

from tsfa.analysis import analyze, backtest, forecast
from tsfa.model import snapshot


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([(0, 'HR', 80), (10, 'HR', 120), (20, 'HR', 100),
                                   (0, 'Temp', 37), (10, 'SaO2', 90)],
                                  columns=['minute', 'signal', 'value'])

    def test_no_future_data_and_jump(self):
        result = analyze(self.frame, 10).set_index('signal')
        self.assertEqual(result.loc['HR', 'value'], 120)
        self.assertTrue(result.loc['HR', 'sudden'])
        self.assertEqual(result.loc['HR', 'score'], 3)

    def test_stale_not_scored(self):
        result = analyze(self.frame, 200, max_age=30)
        self.assertFalse(result.fresh.any())
        self.assertEqual(result.score.sum(), 0)
        self.assertIsNone(snapshot(result)[1])

    def test_forecast_and_backtest(self):
        hr = self.frame[self.frame.signal == 'HR']
        self.assertEqual(forecast(hr, 2), 110)
        metrics = backtest(hr, 2).iloc[0]
        self.assertEqual(metrics.n, 1)
        self.assertEqual(metrics.rolling_mae, 0)
        self.assertEqual(metrics.last_value_mae, 20)

    def test_snapshot_requires_three_modalities(self):
        _, label = snapshot(analyze(self.frame, 10))
        self.assertEqual(label, 1)
        _, label = snapshot(analyze(self.frame, 0))
        self.assertIsNone(label)
        _, label = snapshot(analyze(self.frame, -1))
        self.assertIsNone(label)


if __name__ == '__main__':
    unittest.main()
