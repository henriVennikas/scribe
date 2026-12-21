"""Seeded plate-local deposit on an existing layered scribe. All lengths are mm."""

import json

import cv2
import numpy as np

PITCH = 0.025
X0, Y0 = -28.0, -75.0
W, H = round(-2 * X0 / PITCH), round(-2 * Y0 / PITCH)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def draw_sources(g, seed, angle, length, radius, density, breakup, others):
    rng = np.random.default_rng(seed)
    ring = np.asarray(g["footprint"]) / 1000
    n = len(ring) // 2
    sides = [ring[n:][::-1], ring[:n]]
    assert np.all(np.diff(sides[0][:, 1]) > 0)
    sources = []
    for i in range(others + 1):
        if not i:
            y = 15.0
            a = angle
            L = length
            r = radius
            q = density
            gaps = breakup
        else:
            y = (
                rng.choice([-1, 1]) * rng.uniform(23, 51)
                if i > 1
                else rng.uniform(5, 11)
            )
            a = angle + rng.normal(0, 6)
            L = rng.uniform(0.25, 0.87) * length
            r = radius * rng.uniform(0.38, 0.93)
            q = density * rng.uniform(0.24, 0.86)
            gaps = rng.uniform(0.2, 0.87)
        side = sides[int(a > 0)]
        x = np.interp(y, side[:, 1], side[:, 0])
        sources.append(
            dict(
                seed=int(rng.integers(2**31)),
                xy_mm=[float(x), float(y)],
                angle_deg=float(a),
                travel_mm=float(L),
                radius_mm=float(r),
                density=float(q),
                breakup=float(gaps),
            )
        )
    return sources


def track(shape, scale, rng):
    # A bilinearly sampled texture with a specified approximate lattice pitch.
    h, w = shape
    grid = rng.standard_normal(
        (max(2, round(h * PITCH / scale)), max(2, round(w * PITCH / scale)))
    ).astype("f")
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def deposit(canvas, spec):
    rng = np.random.default_rng(spec["seed"])
    x, y = spec["xy_mm"]
    a = np.deg2rad(spec["angle_deg"])
    L, R, Q, B = [spec[k] for k in ("travel_mm", "radius_mm", "density", "breakup")]
    sn, cs = float(np.sin(a)), float(np.cos(a))
    pad = 5 * R + 2.5

    def bounds(z, z2, lo, N):
        return np.clip(
            [
                int((min(z, z2) - pad - lo) / PITCH),
                int((max(z, z2) + pad - lo) / PITCH) + 1,
            ],
            0,
            N,
        )

    i, j = bounds(x, x + L * sn, X0, W)
    k, l = bounds(y, y - L * cs, Y0, H)
    dx = ((np.arange(i, j, dtype="f") + 0.5) * PITCH + X0 - x)[None, :]
    dy = ((np.arange(k, l, dtype="f") + 0.5) * PITCH + Y0 - y)[:, None]
    along = dx * sn - dy * cs
    across = dx * cs + dy * sn
    shape = along.shape

    def noise(s):
        return track(shape, s, rng)

    fleck = noise(0.038)
    ripple = noise(0.16)
    tide = noise(0.58)
    along += R * (0.12 * tide + 0.06 * ripple + 0.016 * fleck)
    u = np.clip(along / L, 0, 1)

    def coord(scale):
        size = max(5, int(np.ceil(L / scale)) + 1)
        return cv2.remap(
            rng.standard_normal((1, size)).astype("f"),
            u * (size - 1),
            np.zeros_like(u),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # A continuous path plus capillary meander, irregular retreat and a pooled tail.
    bend = (0.46 * coord(4.5) + 0.13 * coord(1.35)) * (1 - np.exp(-6 * u))
    t = across / R - bend - 0.10 * tide - 0.063 * ripple - 0.018 * fleck
    width = np.clip(1 + 0.22 * coord(2.4) + 0.11 * coord(0.64), 0.48, 1.66)
    width *= 1 - 0.47 * u + 0.55 * np.exp(-(((u - 0.97) / 0.092) ** 2))
    width += 0.5 * np.exp(-u * 16)
    dist = np.hypot(t / width, np.maximum(-along, along - L).clip(0) / R)
    gap = np.clip((0.46 + 0.76 * coord(1.45) + 0.28 * tide) * B, 0, 1)
    dist += gap * 1.35 * np.minimum(1, 6 * u)
    cloud = np.clip((1.05 - dist) * 9, 0, 1) * (0.64 + 0.36 * np.maximum(0, 1 - dist))
    rim = np.exp(-(((dist - 0.9) / 0.083) ** 2))
    band = (cloud + 0.48 * rim) * (0.26 + 0.74 * np.exp(-3.3 * u))
    band *= np.clip(0.95 + 0.22 * noise(1.5) + 0.09 * ripple + 0.08 * fleck, 0.15, 1.9)

    # A darker uneven source and a few offset drying marks along the trajectory.
    def pool(at, offset, radius, stretch):
        d = np.hypot((t - offset) / radius, (along - at) / (radius * R * stretch))
        return np.clip((1.045 - d) * 9, 0, 1) * (
            0.63 + 0.77 * np.exp(-(((d - 0.86) / 0.10) ** 2))
        )

    band += pool(0.05 * R, 0, 1.45, 1.5) * 0.8
    for _ in range(int(rng.integers(6, 14))):
        pos = rng.uniform(0, L)
        band += (
            pool(
                pos,
                rng.normal(0.0, 0.85),
                rng.uniform(0.18, 0.79),
                rng.uniform(0.8, 2.1),
            )
            * rng.uniform(0.09, 0.64)
            * (1 - 0.68 * pos / L)
        )
    band += pool(L, 0, 0.98, 1.4) * rng.uniform(0.09, 0.48)
    band += 0.12 * np.exp(-1.6 * dist**2 - 2 * u)
    canvas[k:l, i:j] += Q * band * np.clip(1 + 0.14 * tide + 0.06 * fleck, 0.34, 1.7)


def make_map(g, sources, pigment):
    # Unoccluded pigment field. Only paint and exposed primer receive it in Blender.
    density = np.zeros((H, W), np.float32)
    for source in sources:
        deposit(density, source)
    coeff = np.asarray(pigment["extinction"], dtype="f")
    # RGB fractional mixing weights. Black outside the support means zero effect.
    field = np.rint(-np.expm1(-density[:, :, None] * coeff) * 255).astype("uint8")
    return field[::-1].copy()
