"""Generate repeatable optical and relief fields on the 100 x 150 mm coated face."""

import hashlib
import json

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
P = 25  # texels/mm
H, W = 150 * P, 100 * P


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(x):
    return np.clip(x, 0, 1)


def byte(x):
    return np.rint(unit(x) * 255).astype("uint8")


def noise(r, step):
    return cv.resize(
        r.standard_normal(
            (max(2, round(150 / step)), max(2, round(100 / step))), dtype="f"
        ),
        (W, H),
        interpolation=cv.INTER_CUBIC,
    )


def blank():
    return np.zeros((H, W), np.float32)


def write(path, *channels):
    assert cv.imwrite(
        str(path), cv.merge(channels[::-1]), [cv.IMWRITE_PNG_COMPRESSION, 4]
    )


def daubs(field, r, num, median, sigma, limits, centres=None):
    """Overlapping irregular seeds for inclusions, colonies and their satellites."""
    radii = np.clip(r.lognormal(np.log(median), sigma, num), *limits) * P
    if centres is None:
        xy = r.uniform([0, 0], [W, H], (num, 2))
    else:
        xy = centres
    for (x, y), rad in zip(xy, radii):
        ratio = r.uniform(0.48, 1.0)
        angle = r.uniform(0, 180)
        strength = r.uniform(0.26, 0.99)
        a, b = max(1, round(rad)), max(1, round(rad * ratio))
        cv.ellipse(field, (round(x), round(y)), (a, b), angle, 0, 360, strength, -1)
        if rad >= 3:
            for _ in range(r.integers(2, 8)):
                cx, cy = r.normal([x, y], rad * 0.55)
                cv.circle(
                    field,
                    (round(cx), round(cy)),
                    max(1, round(rad * r.uniform(0.17, 0.55))),
                    strength * r.uniform(0.57, 1.0),
                    -1,
                )


def paint(r1, r2, count, bumps, separate=None):
    # Subpixel pigment flecks and larger inclusions have different distributions.
    light = blank()
    dark = blank()
    x, y = r1.integers([0, 0], [W, H], (count, 2)).T
    signs = r1.random(count) < 0.60
    strength = r1.uniform(0.15, 1.0, count).astype("f") ** 2
    for sign, field in [(True, dark), (False, light)]:
        k = signs == sign
        field[y[k], x[k]] = strength[k]
        small = cv.GaussianBlur(field, (5, 5), 0.67)
        field[:] = unit(0.7 * field + 1.26 * small)
    height = blank()
    daubs(height, r2, bumps, 0.105, 0.62, (0.05, 0.42))
    height = cv.GaussianBlur(height, (7, 7), 0.94)
    br = noise(r2, 1.65) > 0.32
    if separate is not None:
        separate.update(speckles=byte(np.maximum(dark, light)), inclusions=byte(height))
    dark += height * (~br) * 0.87
    light += height * br * 0.87
    return byte(0.91 * dark), byte(0.36 * light), byte(height)


def edge_layer(r, scale):
    if scale == 0:
        return blank(), 0
    # Signed inward distance to the rounded perimeter (1.2 mm corner radius).
    x = np.abs((np.arange(W, dtype="f") + 0.5) / P - 50) - 48.8
    y = np.abs((np.arange(H, dtype="f") + 0.5) / P - 75) - 73.8
    d = (
        1.2
        - np.maximum(x[None, :], y[:, None]).clip(max=0)
        - np.hypot(x.clip(min=0)[None, :], y.clip(min=0)[:, None])
    )
    broad = noise(r, 8.5)
    patch = noise(r, 1.6)
    grain = noise(r, 0.26)
    depth = scale * (
        0.29 + 0.58 * broad + 0.44 * patch + 0.19 * grain + 0.082 * noise(r, 0.078)
    )
    # A few larger lobes joined to a cut edge. A stochastic subset of small breaks.
    n = int(r.poisson(17 * scale))
    islands = blank()
    for _ in range(n):
        rad = r.uniform(0.36, 2.1) * scale
        side = r.integers(4)
        x, y = [
            [0, r.integers(H)],
            [W - 1, r.integers(H)],
            [r.integers(W), 0],
            [r.integers(W), H - 1],
        ][side]
        cv.ellipse(
            islands,
            (x, y),
            (round(P * rad), round(P * rad * r.uniform(0.6, 1.55))),
            0,
            0,
            360,
            1.0,
            -1,
        )
    lobes = cv.GaussianBlur(islands, (0, 0), 3.7)
    body = unit((depth - d) * 5 + 0.4)
    cover = np.maximum(body, unit(lobes * 1.35 + 0.24 * grain - 0.25) * unit(lobes * 9))
    cover *= unit(0.62 + 0.16 * patch + 0.14 * grain + 0.14 * noise(r, 0.087))
    cover = np.maximum(
        cover, 0.22 * unit((depth + 0.55 - d) * 2) * unit(0.6 + 0.32 * broad)
    )
    cover[d > 6] = 0
    return cover, n


def weather(r, r2, r3, count, scale, fade):
    # Mixed clusters and isolated discoloured flecks. Use plate-local coordinates.
    colonies = blank()
    n = int(r.integers(5, 16))
    xy = r.uniform([0, 0], [W, H], (count, 2))
    k = round(count * 0.62)
    xy[:k] = r.normal(
        r.uniform([0, 0], [W, H], (n, 2))[r.integers(n, size=k)], P * r.uniform(4, 13)
    )
    daubs(colonies, r, count, 0.18 if count < 1000 else 0.30, 0.78, (0.047, 1.28), xy)
    colonies = cv.GaussianBlur(colonies, (5, 5), 0.68)
    colonies *= unit(0.74 + 0.17 * noise(r, 0.14) + 0.13 * noise(r, 0.067))
    # Independent perimeter damage, combined only for the appearance layer.
    edge, lobes = edge_layer(r2, scale)
    oxide = 1 - (1 - edge) * (1 - colonies)
    pigment = unit(
        0.42 + 0.24 * noise(r, 2.4) + 0.17 * noise(r, 0.37) + 0.14 * noise(r, 0.086)
    )
    pigment[oxide < 0.002] = 0
    # Near-neutral colour shift over broad patches with some sharp drying fronts.
    field = (
        noise(r3, 18) * 0.58
        + noise(r3, 5.6) * 0.28
        + noise(r3, 1.55) * 0.17
        + noise(r3, 0.23) * 0.042
    )
    fade_map = 0.5 + fade * (field + 0.18 * np.tanh(5 * (field - 0.44)) + 0.09)
    return (
        (byte(oxide), byte(pigment), byte(fade_map)),
        (byte(edge), byte(colonies)),
        n,
        lobes,
    )


def generate(path, seed, preset):
    tag = path.name
    path.mkdir(exist_ok=True)
    g = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    dots, bumps, spots, edge, fade = preset
    samples = [int(r.poisson(v)) for r, v in zip(g, (dots, bumps, spots))]
    paintmaps = paint(*g[:2], *samples[:2])
    write(path / "coating.png", *paintmaps)
    exp, masks, n, lobes = weather(*g[2:5], samples[2], edge, fade)
    write(path / "exposure.png", *exp)
    # Keep diagnostic fields independent. RGB = edge, random spots, fixed inclusions.
    write(path / "sources.png", *masks, paintmaps[2])
    assert not masks[0][7 * P : -7 * P, 7 * P : -7 * P].any()
    assert (
        np.abs(
            exp[0].astype(int) - byte(1 - (1 - masks[0] / 255) * (1 - masks[1] / 255))
        ).max()
        <= 1
    )
    names = ["coating.png", "exposure.png", "sources.png"]
    src = path
    inputs = ["film.png", "runoff.json", "geometry.json", "reference.json"]
    info = dict(
        tag=tag,
        seed=seed,
        texels_per_mm=P,
        source=".",
        expected_counts=[dots, bumps, spots],
        specks=samples[0],
        inclusions=samples[1],
        spot_seeds=samples[2],
        cluster_centres=n,
        edge_lobes=lobes,
        edge_factor=edge,
        discolouration_factor=fade,
        sha256={s: digest(path / s) for s in names},
        original_sha256={s: digest(src / s) for s in inputs},
    )
    (path / "parameters.json").write_text(json.dumps(info, indent=2) + "\n")
