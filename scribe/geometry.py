"""Construct stochastic contours and verify the clipped width in integer micrometres."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import plate as pv

PROFILE = (0.085, 0.020, 0.018)
calibration = json.loads(
    (Path(__file__).resolve().parents[1] / "assets/calibration.json").read_text()
)
steps, response, palette = (calibration[k] for k in ("steps", "response", "palette"))


def fine_noise(seed, mean_um):
    # A plate-specific amplitude, independent of mean width above 0.4 mm.
    gain = float(np.random.default_rng([seed, 30]).uniform(0.8, 1.2)) * min(
        1.0, mean_um / 400
    )
    return 32.0 * gain, 22.8 * gain


def field(Y, rng, length):
    v = gaussian_filter1d(rng.standard_normal(len(Y)), length / 20, mode="reflect")
    return (v - v.mean()) / v.std()


def make_shared(Y, seed, mean_um, *, fine_um, profile):
    rng = np.random.default_rng(seed)
    # Independent exploratory parameters for the substrate, not fitted to the optical traces.
    centre = 11 * field(Y, rng, 2200) + 3 * field(Y, rng, 170)
    width = 340 + 9 * field(Y, rng, 1700)
    steel = (
        np.array(
            [centre + side * width / 2 + 3.5 * field(Y, rng, 70) for side in (-1, 1)]
        )
        .round()
        .astype(int)
    )
    major, medium, asymmetry = profile
    broad = 1 + major * field(Y, rng, 4200) + medium * field(Y, rng, 660)
    fine = field(Y, rng, 105)
    # Keep the original draw order so both variants use identical random fields.
    sides = [(field(Y, rng, 410), field(Y, rng, 50)) for _ in range(2)]

    def integral(a):
        return a[:, 1:-1].sum() + 0.5 * a[:, [0, -1]].sum()

    target = mean_um * (len(Y) - 1) * 2
    # Add high spatial frequencies in physical units. Only fit the larger front.
    common, local = fine_um
    front = np.array([np.maximum(0, broad + asymmetry * a) for a, b in sides])
    offset = np.array([common * fine + local * b for a, b in sides])
    offset[front == 0] = 0

    def grown(scale):
        return np.maximum(0, scale * front + offset)

    lo, hi = 0.0, max(1.0, 2.0 * mean_um)
    assert integral(grown(lo)) <= target
    while integral(grown(hi)) < target:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi) / 2
        if integral(grown(mid)) < target:
            lo = mid
        else:
            hi = mid
    advance = grown(lo)
    q = np.floor(advance).astype(int)
    # Half-weight endpoints require an even total of endpoint micrometres.
    frac = advance - q
    residual = 2 * target - 2 * q[:, 1:-1].sum() - q[:, [0, -1]].sum()
    order = np.argsort(-frac[:, [0, -1]].ravel())
    options = [
        j for j in range(residual % 2, 5, 2) if 0 <= residual - j <= 2 * q[:, 1:-1].size
    ]
    count = min(options, key=lambda j: abs(j - frac[:, [0, -1]].sum()))
    for i in order[:count]:
        q[i // 2, (0, -1)[i % 2]] += 1
    count = (residual - count) // 2
    q[:, 1:-1].flat[np.argsort(-frac[:, 1:-1].ravel())[:count]] += 1
    assert integral(q) == target
    return steel, steel + np.array([[-1], [1]]) * q


def lip_width(Y, rng, base):
    f = (
        base
        + (3 if base < 30 else 10) * field(Y, rng, 100)
        + 0.085 * base * field(Y, rng, 1700)
    )
    return np.maximum(10, np.rint(f)).astype(int)


def ring(Y, a):
    return [
        [int(x), int(y)]
        for xs, ys in [(a[1], Y), (a[0, ::-1], Y[::-1])]
        for x, y in zip(xs, ys)
    ]


def area2(poly):
    return abs(sum(x * v - u * y for (x, y), (u, v) in zip(poly, poly[1:] + poly[:1])))


def end_ring(y, edges):
    return np.column_stack(
        (np.r_[edges[1], edges[0, ::-1]], np.r_[y, y[::-1]])
    ).tolist()


def extend(Y, seed, steel, rust):
    ys = [Y]
    xs = [rust]
    spec = {}
    for end, sign, i in [("lower", -1, 0), ("upper", 1, -1)]:
        rng = np.random.default_rng([seed, 33, int(sign > 0)])
        left, right = rust[:, i]
        radius = (right - left) / 2
        spread = radius - (steel[1, i] - steel[0, i]) / 2
        factor = rng.uniform(0.65, 1.22)
        reach = round(spread * factor)
        power = rng.uniform(1.75, 2.50)
        drift = rng.uniform(-0.16, 0.16) * spread
        spec[end] = dict(
            extension_um=reach, reach_factor=factor, exponent=power, drift_um=drift
        )
        if reach <= 0:
            continue
        # More sections near the tip, with a single closure point.
        d = np.unique(
            np.rint(
                reach
                * np.sin(np.linspace(0, np.pi / 2, max(12, 1 + round(reach / 12))))
            ).astype(int)
        )
        u = d / reach

        def noise(scale):
            knots = np.arange(0, reach + 21, 20)
            f = gaussian_filter1d(
                rng.standard_normal(len(knots)), scale / 20, mode="reflect"
            )
            return np.interp(d, knots, (f - f.mean()) / max(0.10, f.std()))

        centre = (left + right) / 2 + drift * u**1.5
        w = radius * np.maximum(0, 1 - u**power) ** (1 / power)
        sides = []
        for side in (-1, 1):
            delta = min(80, 0.035 * spread) * noise(360) + min(
                22, 0.032 * spread
            ) * noise(72)
            delta *= np.minimum(1, d / 140) * np.sqrt(1 - u)
            sides.append(
                np.rint(centre + side * np.maximum(0.75 * w, w + delta)).astype(int)
            )
        x = np.array(sides)
        assert np.array_equal(x[:, 0], rust[:, i]) and x[0, -1] == x[1, -1]
        assert np.all(x[0, :-1] < x[1, :-1])
        y = Y[i] + sign * d[1:]
        if sign < 0:
            ys.insert(0, y[::-1])
            xs.insert(0, x[:, 1:][:, ::-1])
        else:
            ys.append(y)
            xs.append(x[:, 1:])
    y = np.concatenate(ys)
    x = np.concatenate(xs, axis=1)
    assert np.all(np.diff(y) > 0) and max(abs(y)) < 73000 and np.max(abs(x)) < 15000
    return end_ring(y, x), spec


def clip(full, limits):
    # The generator inserts vertices exactly where the clipping planes intersect both sides.
    n = len(full) // 2
    sides = [full[:n], full[n:]]
    cropped = [[p for p in side if limits[0] <= p[1] <= limits[1]] for side in sides]
    assert [cropped[0][0][1], cropped[0][-1][1]] == limits
    assert [cropped[1][-1][1], cropped[1][0][1]] == limits
    return cropped[0] + cropped[1]


def colour(row):
    target = np.array([int(row["target_" + k]) for k in "RGB"])

    def lookup(a):
        return np.interp(a, response, steps)

    rgb = lookup(target)
    if row["family"] == "anchor":
        c = palette[row["colour"]]
        rgb += np.array(c["linear"]) - lookup(c["preview_rgb"])
    return np.clip(rgb, 0.0001, 1).tolist()


def make(row):
    seed = int(row["seed"])
    um = int(row["mean_um"])
    rng = np.random.default_rng([seed, 40])
    pose = pv.sample_stencil_pose(seed, [-55000, 55000])
    lo, hi = pose["axis_stations_um"]
    # Station length is an integer multiple of 20 um for all allowed end draws.
    Y = np.arange(lo, hi + 1, 20)
    width = int(rng.integers(500, 2001))
    total = int(rng.integers(75, 151))
    primer = round(0.4 * total)
    noise = fine_noise(seed, um)
    steel, rust = make_shared(Y, seed, um, fine_um=noise, profile=PROFILE)
    shift = np.array([[-((width - 340) // 2)], [(width - 339) // 2]])
    steel += shift
    rust += shift
    lip = int(rng.integers(65, 151))
    opening = steel + np.array([d * lip_width(Y, rng, lip) for d in (-1, 1)])
    full, ends = extend(Y, seed, steel, rust)
    g = dict(
        seed=seed,
        unit="um",
        plate_size_um=[100000, 150000, 500],
        stencil_pose=pose,
        limits_y=[lo, hi],
        station_spacing_um=20,
        nominal_steel_um=width,
        lip_um=lip,
        primer_um=primer,
        topcoat_um=total - primer,
        groove_depth_um=12,
        case="B",
        colour=row["colour"],
        paint_linear=colour(row),
        paint_strength=float(rng.uniform(0.25, 1)),
        field_offset=rng.random(2).tolist(),
        plan=row,
        front_coefficients=list(PROFILE),
        fine_noise_um=dict(shared=noise[0], per_side=noise[1]),
        scribe=ring(Y, steel),
        topcoat_opening=ring(Y, opening),
        footprint=clip(full, [lo, hi]),
        full_footprint=full,
        end_parameters=ends,
    )
    assert g["footprint"] == ring(Y, rust)
    pv.apply_plate_cut(g, seed)
    g["placements"] = {
        s: pv.scanner_pose(g, i) for i, s in enumerate(["before", "after"])
    }
    return g


def reference(g):
    area = {
        k: area2(g[k])
        for k in ["scribe", "footprint", "full_footprint", "topcoat_opening"]
    }
    net = area["footprint"] - area["scribe"]
    lo, hi = g["limits_y"]
    Y = np.arange(lo, hi + 1, g["station_spacing_um"])

    def widths(k):
        a, b = np.split(np.array(g[k], dtype=np.int64), 2)
        assert np.array_equal(a[:, 1], Y) and np.array_equal(a[:, 1], b[::-1, 1])
        return np.array([-b[::-1, 0], a[:, 0]])

    delta = widths("footprint") - widths("scribe")
    assert delta.min() >= 0 and np.all(widths("topcoat_opening") > widths("scribe"))
    assert (
        net
        == int((delta[:, 1:] + delta[:, :-1]).sum(0) @ np.diff(Y))
        == 4 * (hi - lo) * int(g["plan"]["mean_um"])
    )
    extra = area["full_footprint"] - area["footprint"]
    assert extra >= 0
    return dict(
        area_mm2={k: v / 2e6 for k, v in area.items()},
        net_corrosion_mm2=net / 2e6,
        length_mm=(hi - lo) / 1000,
        reference_mm=net / (4000 * (hi - lo)),
        excluded_ends_mm2=extra / 2e6,
        shoelace_equal_to_trapezoids=True,
        baseline="original steel opening",
    )
