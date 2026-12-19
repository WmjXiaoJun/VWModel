"""Tests for the physical-frame stride benchmark helpers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import bench_fast  # noqa: E402
from vwmodel import schema  # noqa: E402


def test_window_starts_are_physical_frames():
    assert bench_fast.window_starts(128, 120, 3) == [0, 4, 7]
    assert bench_fast.window_starts(128, 60, 3) == [0, 34, 67]


def test_metric_indices_match_physical_frames():
    # stride-2 model: call 1 -> frame 2, call 30 -> frame 60
    assert bench_fast.metric_indices(60, 2, 2) == list(range(30))
    # stride-1 baseline scored on the same even-frame grid:
    assert bench_fast.metric_indices(6, 1, 2) == [1, 3, 5]
    assert bench_fast.metric_indices(60, 1, 2) == list(range(1, 60, 2))


def test_make_batch_stride_samples_every_second_frame_and_scales_dt():
    t, n = 9, 2
    data = {
        "pos": np.arange(t * n * 3, dtype=np.float32).reshape(1, t, n, 3),
        "quat": np.zeros((1, t, n, 4), np.float32),
        "linvel": np.zeros((1, t, n, 3), np.float32),
        "angvel": np.zeros((1, t, n, 3), np.float32),
        "action": np.zeros((1, t, n, 6), np.float32),
        "glob": np.zeros((1, t, 7), np.float32),
        "time_mask": np.ones((1, t), np.float32),
        "static": np.zeros((1, n, schema.STATIC_DIM), np.float32),
        "entity_mask": np.ones((1, n), bool),
    }
    data["glob"][..., schema.G_DT] = 1.0
    b = bench_fast.make_batch(data, [0], start=0, horizon=4, model_stride=2)
    assert b["pos"].shape == (1, 3, n, 3)
    # sampled frames are 0, 2, 4
    np.testing.assert_array_equal(b["pos"][0, 1, 0].numpy(), data["pos"][0, 2, 0])
    np.testing.assert_array_equal(b["glob"][..., schema.G_DT].numpy(), 2.0)
