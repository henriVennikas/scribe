"""Coordinates are millimetres here. Stored contours use integer micrometres."""

import numpy as np


def matrix(m):
    return np.vstack((m, [0.0, 0.0, 1.0]))


def frames(g, state):
    cut = np.eye(3)
    cut[:2, :2] = g["plate_cut"]["affine_xy"]
    stencil = matrix(g["stencil_pose"]["matrix_xy_mm"])
    scan = matrix(g["placements"][state]["matrix_xy_mm"])
    return scan @ stencil, scan @ cut, np.linalg.inv(cut) @ stencil


def transform(xy, m):
    return np.asarray(xy) @ m[:2, :2].T + m[:2, 2]


def parts(g, k):
    r, l = np.split(np.array(g[k], float) / 1000, 2)
    return r[:, 1], l[::-1, 0], r[:, 0]


def aperture(g, after, paint):
    y, l, r = parts(g, "full_footprint" if after else "scribe")
    if not paint:
        return y, l, r
    t, a, b = parts(g, "topcoat_opening")
    if not after:
        return t, a, b
    inside = (y >= t[0]) & (y <= t[-1])
    assert np.array_equal(y[inside], t)
    crossings = []
    for gap in [l[inside] - a, r[inside] - b]:
        ix = np.flatnonzero(gap[1:] * gap[:-1] < 0)
        crossings.extend(t[ix] + np.diff(t)[ix] * gap[ix] / (gap[ix] - gap[ix + 1]))
    stations = np.unique(np.r_[t, crossings])
    # Primer shoulders terminate at the original endpoints. Duplicate a station
    # only at a physical step, without extending the reference geometry.
    left = np.minimum(np.interp(stations, t, a), np.interp(stations, y, l))
    right = np.maximum(np.interp(stations, t, b), np.interp(stations, y, r))
    pre = y < t[0]
    post = y > t[-1]
    if pre.any() and (left[0] != l[inside][0] or right[0] != r[inside][0]):
        pre |= y == t[0]
    if post.any() and (left[-1] != l[inside][-1] or right[-1] != r[inside][-1]):
        post |= y == t[-1]
    return tuple(
        np.r_[v[pre], mid, v[post]] for v, mid in [(y, stations), (l, left), (r, right)]
    )
