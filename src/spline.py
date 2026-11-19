"""Catmull-Rom splines through track nodes (shared by the track-authoring tools)."""

import numpy as np


def catmull_rom(P0, P1, P2, P3, steps=20):
    """``steps`` points from P1 (t=0) to P2 (t=1); P0 and P3 shape the tangents."""
    t = np.linspace(0, 1, steps)
    t2 = t * t
    t3 = t2 * t
    q1 = -t3 + 2.0 * t2 - t
    q2 = 3.0 * t3 - 5.0 * t2 + 2.0
    q3 = -3.0 * t3 + 4.0 * t2 + t
    q4 = t3 - t2
    xs = 0.5 * (P0[0] * q1 + P1[0] * q2 + P2[0] * q3 + P3[0] * q4)
    ys = 0.5 * (P0[1] * q1 + P1[1] * q2 + P2[1] * q3 + P3[1] * q4)
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def spline_points(nodes, closed=False, steps=20):
    """Points of a Catmull-Rom spline through ``nodes``, in order.

    Open: from the first node to the last. Closed: also joins the last node back to
    the first. Fewer than 2 nodes gives ``[]``.
    """
    if len(nodes) < 2:
        return []
    pts = list(nodes)
    # padded[i] -> padded[i + 1] is one segment, with padded[i - 1] / padded[i + 2] as
    # tangent controls. Open: duplicate each end node as its own outer control.
    # Closed: wrap around, which adds the extra segment last node -> first node.
    if closed:
        padded = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        padded = [pts[0]] + pts + [pts[-1]]

    out = []
    for i in range(1, len(padded) - 2):
        out.extend(catmull_rom(padded[i - 1], padded[i], padded[i + 1], padded[i + 2], steps))
    return out
