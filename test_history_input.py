import unittest
from unittest.mock import patch
import pandas as pd
from history_input import select_series, saved_daily


class SeriesTests(unittest.TestCase):
    def test_do_not_mix_tickers_or_fill_missing_closes(self):
        frame = pd.DataFrame({"Date":["2026-01-06","2026-01-05","2026-01-05","2026-01-07"],
                              "Symbol":["ABC","abc","XYZ","ABC"], "Close":[110,100,500,None]})
        with self.assertRaises(ValueError):
            select_series(frame)
        clean = select_series(frame,"abc")
        self.assertEqual(clean["Close"].tolist(),[100,110])
        self.assertAlmostEqual(clean["Close"].pct_change().iloc[-1],0.1)

    def test_archive_must_match(self):
        with patch("history_input._read",return_value={"symbol":"XYZ"}):
            with self.assertRaises(ValueError):
                saved_daily("ABC")

    def test_forming_bars_excluded(self):
        bars = [dict(date=str(t.date()),close=10,end_ts=t.timestamp(),complete=True)
                for t in pd.date_range("2024-01-01", periods=80, tz="UTC")]
        bars.append(dict(bars[-1],complete=False,close=42))
        doc = dict(symbol="ABC",timeframes={"1D":{"bars":bars,"quality":"PASS"}})
        with patch("history_input._read",return_value=doc):
            self.assertEqual(len(saved_daily("ABC")),80)
