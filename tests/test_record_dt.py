"""The demos' frame period stored in a checkpoint (CALL-M addition, RMB fork b63a45c).

A rollout spaces its plan by record_dt * skip, so record_dt must be the demos' period.
Needs no policy dependencies.
"""

import importlib
import types

import numpy as np
import pytest

from robo_manip_baselines.common import DataKey


def test_record_dt_is_the_median_frame_period_over_all_demos(monkeypatch):
    """A rollout spaces its plan by record_dt * skip, so it must be the demos' period."""
    train_base = importlib.import_module("robo_manip_baselines.common.base.TrainBase")
    times = {
        "a.rmb": np.array([0.0, 0.035, 0.070, 0.106]),
        "b.rmb": np.array([1.0, 1.034, 1.069]),
    }

    class FakeRmbData:
        def __init__(self, filename):
            self.filename = filename

        def __enter__(self):
            return {DataKey.TIME: times[self.filename]}

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(train_base, "RmbData", FakeRmbData)
    trainer = types.SimpleNamespace(all_filenames=list(times))
    # Frame periods 0.035, 0.035, 0.036 and 0.034, 0.035: the median is 0.035.
    assert train_base.TrainBase.calc_record_dt(trainer) == pytest.approx(0.035)
