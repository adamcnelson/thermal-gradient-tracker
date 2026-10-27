import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "make_multitrack_video",
    Path(__file__).resolve().parent.parent / "scripts" / "make_multitrack_video.py",
)
mmv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mmv)


def test_frame_offset_handles_distinct_first_frame():
    assert mmv.frame_offset(0, 1000, 800) == 0
    assert mmv.frame_offset(1, 1000, 800) == 1000
    assert mmv.frame_offset(5, 1000, 800) == 1000 + 4 * 800


def test_trace_up_to_interpolates_cursor_point():
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 10.0, 20.0])
    tt, yy = mmv.trace_up_to(t, y, 1.5)
    np.testing.assert_allclose(tt, [0.0, 1.0, 1.5])
    np.testing.assert_allclose(yy, [0.0, 10.0, 15.0])


def test_trace_up_to_before_first_sample_is_empty():
    tt, yy = mmv.trace_up_to(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0.5)
    assert len(tt) == 0 and len(yy) == 0


def test_in_bout_inclusive_edges_and_gaps():
    bouts = [(10.0, 20.0), (30.0, 40.0)]
    assert mmv.in_bout(bouts, 10.0) and mmv.in_bout(bouts, 40.0)
    assert not mmv.in_bout(bouts, 25.0)
    assert not mmv.in_bout([], 15.0)


def test_gaussian_smooth_keeps_gaps_and_level():
    import pandas as pd
    y = pd.Series([30.0, 31.0, 30.0, 31.0, np.nan, 30.0, 31.0, 30.0, 31.0])
    s = mmv.gaussian_smooth(y, 2.0)
    assert np.isnan(s[4])                      # gap is not bridged
    assert s.drop(4).between(30.2, 30.8).all()  # alternation damped toward the mean
    pd.testing.assert_series_equal(mmv.gaussian_smooth(y, 0), y)
