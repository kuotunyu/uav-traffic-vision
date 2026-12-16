"""Recompute the stored Windows comparison without model weights or a GPU."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_windows_parity():
    evidence = json.loads((ROOT / "reports/windows_parity.json").read_text())
    assert len(evidence["samples"]) == 3
    for idx, (sample, count) in enumerate(
        zip(evidence["samples"], (152, 10, 25), strict=True), 1
    ):
        assert sample["image"] == f"example{idx}.jpg"
        image = ROOT / "app/examples" / sample["image"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == sample["sha256"]
        a, b = (np.asarray(sample[key]) for key in ("cpu", "gpu"))
        for boxes in (a, b):
            assert boxes.shape == (count, 6) and np.isfinite(boxes).all()
            assert ((boxes[:, 4] >= 0.25) & (boxes[:, 4] <= 1)).all()
            assert (boxes[:, 2:4] > boxes[:, :2]).all()
            assert np.isin(boxes[:, 5], np.arange(10)).all()
        c = a[:, None, :]
        inter = np.maximum(
            0, np.minimum(c[..., 2:4], b[:, 2:4]) - np.maximum(c[..., :2], b[:, :2])
        ).prod(-1)
        area_a = (c[..., 2:4] - c[..., :2]).prod(-1)
        area_b = (b[:, 2:4] - b[:, :2]).prod(-1)
        iou = inter / (area_a + area_b - inter)
        pairs = sorted(
            (
                (iou[i, j], i, j)
                for i, j in zip(
                    *np.where((iou >= 0.5) & (c[..., 5] == b[:, 5])), strict=True
                )
            ),
            reverse=True,
        )
        left, right = set(), set()
        for value, i, j in pairs:
            if i in left or j in right:
                continue
            assert value >= 0.923
            assert abs(a[i, 4] - b[j, 4]) <= 0.022461
            left.add(i)
            right.add(j)
        assert len(left) == len(right) == count


def test_windows_timings():
    times = json.loads((ROOT / "reports/windows_parity.json").read_text())["times_ms"]
    for key, expected in [
        ("cpu", [175.430, 172.529, 196.115]),
        ("gpu", [3.047, 2.865, 4.051]),
    ]:
        values = np.asarray(times[key])
        assert values.shape == (100,) and (values > 0).all()
        np.testing.assert_allclose(
            [values.mean(), *np.percentile(values, [50, 95])],
            expected,
            atol=0.000501,
            rtol=0,
        )
