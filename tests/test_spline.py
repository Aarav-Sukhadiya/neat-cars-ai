"""Regression tests for the track-authoring spline (tools/track_editor.py, tools/auto_import.py)."""

import math

import pytest

from src.spline import spline_points

SQUARE = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def test_closed_spline_joins_last_node_back_to_first():
    """Regression: the closing segment (last node -> first node) was never generated,
    so the editor drew a wall across it and laps were impossible."""
    pts = spline_points(SQUARE, closed=True)
    assert _dist(pts[0], SQUARE[0]) < 1e-6
    assert _dist(pts[-1], SQUARE[0]) < 1e-6
    # No jump between consecutive points anywhere on the loop.
    assert max(_dist(a, b) for a, b in zip(pts, pts[1:])) < 100


@pytest.mark.parametrize("closed", [False, True])
def test_spline_passes_through_every_node(closed):
    pts = spline_points(SQUARE, closed=closed)
    for node in SQUARE:
        assert min(_dist(p, node) for p in pts) < 1e-6


def test_open_spline_ends_at_last_node_without_overshoot():
    """Regression: an extra degenerate segment after the last node made the open
    spline hook up to ~7% of the last segment's length past the end and back."""
    pts = spline_points(SQUARE, closed=False)
    assert _dist(pts[-1], SQUARE[-1]) < 1e-6
    # The last segment runs from (1000, 1000) to (0, 1000): x must never go below 0.
    assert min(p[0] for p in pts) > -1e-6


def test_fewer_than_two_nodes_gives_no_points():
    assert spline_points([]) == []
    assert spline_points([(5, 5)], closed=True) == []
