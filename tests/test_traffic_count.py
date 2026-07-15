"""Offline tests for traffic-line geometry and per-track counting."""

import numpy as np
import pytest

from scripts.traffic_count import LineCounter, parse_line, segments_intersect


@pytest.mark.parametrize(
    ("p1", "p2", "q1", "q2", "expected"),
    [
        ((0, 0), (2, 2), (0, 2), (2, 0), True),
        ((0, 0), (2, 0), (2, 0), (2, 2), True),
        ((0, 0), (3, 0), (1, 0), (2, 0), True),
        ((0, 0), (2, 0), (3, 0), (4, 0), False),
        ((0, 0), (2, 0), (0, 1), (2, 1), False),
    ],
)
def test_segments_intersect_handles_crossing_touching_and_collinear_cases(
    p1,
    p2,
    q1,
    q2,
    expected,
):
    assert segments_intersect(p1, p2, q1, q2) is expected


def test_line_counter_counts_each_vehicle_track_once_and_records_direction():
    counter = LineCounter((0, 5), (10, 5))

    assert counter.update(7, 3, np.array([5, 8])) is None
    assert counter.update(7, 3, np.array([5, 2])) == "dir_pos"
    assert counter.update(7, 3, np.array([5, 8])) is None

    assert counter.update(8, 4, np.array([7, 2])) is None
    assert counter.update(8, 4, np.array([7, 8])) == "dir_neg"

    assert counter.totals() == {"dir_pos": 1, "dir_neg": 1}
    assert counter.counts["dir_pos"]["car"] == 1
    assert counter.counts["dir_neg"]["van"] == 1


def test_line_counter_ignores_nonvehicles_and_motion_along_the_line():
    counter = LineCounter((0, 5), (10, 5))

    counter.update(1, 0, np.array([5, 8]))
    assert counter.update(1, 0, np.array([5, 2])) is None

    counter.update(2, 3, np.array([2, 5]))
    assert counter.update(2, 3, np.array([8, 5])) is None
    assert counter.totals() == {"dir_pos": 0, "dir_neg": 0}


def test_line_counter_rejects_a_zero_length_counting_line():
    with pytest.raises(ValueError, match="endpoints must be different"):
        LineCounter((5, 5), (5, 5))


def test_parse_line_supports_normalized_and_pixel_coordinates():
    assert parse_line("0.1,0.2,0.9,0.8", 100, 50) == ((10.0, 10.0), (90.0, 40.0))
    assert parse_line("10,20,90,40", 100, 50) == ((10.0, 20.0), (90.0, 40.0))


def test_parse_line_rejects_the_wrong_number_of_coordinates():
    with pytest.raises(SystemExit, match="expects x1,y1,x2,y2"):
        parse_line("0,0,1", 100, 50)
