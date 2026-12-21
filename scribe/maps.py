"""Area integrals for arbitrary rigid poses and sampled 16-bit material maps."""

import json

import numpy as np
from PIL import Image

from . import runoff, surface
from .frames import aperture, frames, matrix, transform


def read(path):
    return json.loads(path.read_text())


import cv2 as cv

W, H = 1440, 2160
P = 164 / H


def coverage(points, m):
    # Split each polygon edge at all integer grid crossings. On each subedge
    # clamp(x-column,0,1) is linear, so its integral against -dy is exact.
    a = transform(points, m) * [1 / P, -1 / P] + [W / 2, H / 2]
    assert np.all(a > 0) and np.all(a < [W, H])
    d = np.roll(a, -1, axis=0) - a
    at = [np.arange(len(a))]
    for j in (0, 1):
        lo = np.minimum(a[:, j], a[:, j] + d[:, j])
        hi = np.maximum(a[:, j], a[:, j] + d[:, j])
        k = np.floor(lo).astype(int) + 1
        counts = np.maximum(0, np.ceil(hi).astype(int) - k)
        idx = np.repeat(np.arange(len(a)), counts)
        cuts = k[idx] + np.arange(len(idx)) - (np.cumsum(counts) - counts)[idx]
        at.append(idx + (cuts - a[idx, j]) / d[idx, j])
    at = np.sort(np.concatenate(at))
    i = at.astype(int)
    q = a[i] + (at - i)[:, None] * d[i]
    end = np.roll(q, -1, axis=0)
    mid = (q + end) / 2
    x, y = mid.astype(int).T
    h = q[:, 1] - end[:, 1]
    result = np.zeros((H, W), float)
    np.add.at(result, (y, x), h * (mid[:, 0] - x))
    np.add.at(result, (y, x - 1), h * (1 - (mid[:, 0] - x)))
    out = np.cumsum(result[:, ::-1], axis=1)[:, ::-1]
    assert out.min() > -1e-6 and out.max() < 1.000001
    return np.clip(out, 0, 1).astype("f")


def sample(data, m, pitch):
    h, w = data.shape[:2]
    # Doubled pixel centres in scanner coordinates mapped into source texels.
    xy = np.array(
        [[P / 2, 0, (0.5 - W) * P / 2], [0, -P / 2, (H - 0.5) * P / 2], [0, 0, 1]]
    )
    tex = np.array(
        [[1 / pitch, 0, (w - 1) / 2], [0, -1 / pitch, (h - 1) / 2], [0, 0, 1]]
    )
    mat = tex @ np.linalg.inv(m) @ xy
    z = cv.warpAffine(
        data, mat[:2], (2 * W, 2 * H), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )
    return cv.resize(z.astype("f"), (W, H), interpolation=cv.INTER_AREA) / 255


def export(folder):
    g = read(folder / "geometry.json")
    ref = read(folder / "reference.json")
    checks = read(folder / "checks.json")
    assert checks["passed"] and checks["reference_mm"] == ref["reference_mm"]
    info = read(folder / "parameters.json")
    for k, digest in {**info["sha256"], **info["original_sha256"]}.items():
        assert surface.digest(folder / k) == digest
    dst = folder / "features"
    dst.mkdir(exist_ok=True)
    records = {}
    metrics = {}

    def save(name, data, kind="area_fraction"):
        u = np.rint(np.clip(data, 0, 1) * 65535).astype(np.uint16)
        f = str(dst / (name + ".png"))
        assert cv.imwrite(f, u, [cv.IMWRITE_PNG_COMPRESSION, 3])
        assert np.array_equal(u, cv.imread(f, -1))
        rec = records[name] = dict(
            type=kind, channels=1 if data.ndim == 2 else 3, frame=state
        )
        if kind == "area_fraction":
            rec["area_mm2"] = float(u.sum(dtype=float) * P**2 / 65535)

    coating = np.asarray(Image.open(folder / "coating.png"))
    # Replay the fields prior to the shader's colour mixing. Inclusions also
    # affect the RGB fleck texture, but must be absent in the speckle labels.
    fields = {}
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(g["seed"]).spawn(2)
    ]
    counts = [int(r.poisson(n)) for r, n in zip(streams, info["expected_counts"])]
    assert counts == [info["specks"], info["inclusions"]]
    rebuilt = surface.paint(*streams, *counts, separate=fields)
    assert np.array_equal(coating, np.stack(rebuilt, -1))
    for state in ["before", "after"]:
        S, B, _ = frames(g, state)
        rgb = np.asarray(Image.open(folder / (state + ".png")).convert("RGB"))
        assert rgb.shape == (H, W, 3)
        med = np.median(rgb[350:1810:4, 250:500:4], axis=(0, 1))
        metrics[state + "_rgb"] = med.tolist()
        plate = coverage(
            np.asarray(g["plate_cut"]["outline_xy_mm"]),
            matrix(g["placements"][state]["matrix_xy_mm"]),
        )

        def cov(key):
            return coverage(np.array(g[key]) / 1000, S)

        steel = cov("scribe")
        f = cov("full_footprint") if state == "after" else steel
        y, l, r = aperture(g, state == "after", True)
        top = coverage(np.c_[np.r_[r, l[::-1]], np.r_[y, y[::-1]]], S)
        assert np.min(top - f) > -1e-5
        assert (
            abs(top.sum(dtype=float) * P**2 - checks[state]["outer_opening_mm2"])
            < 0.001
        )
        save("topcoat_opening_" + state, top)
        save("primer_" + state, top - f)
        for key, data in fields.items():
            save(
                key + "_" + state,
                sample(data, B, 0.04) * (plate - top),
                "source_strength",
            )
        if state == "before":
            save("steel_before", steel)
            continue
        bounded = cov("footprint")
        assert min((bounded - steel).min(), (f - bounded).min()) > -1e-5
        save("footprint_after", f)
        save("excluded_ends", f - bounded)
        save("lateral_corrosion", bounded - steel)
        mask = plate - top
        for key, a in zip(
            ["edge_corrosion", "isolated_spots"],
            Image.open(folder / "sources.png").split(),
        ):
            save(
                key + "_after", sample(np.asarray(a), B, 0.04) * mask, "source_strength"
            )
        fade = np.asarray(Image.open(folder / "exposure.png"))[:, :, 2].astype(int)
        for sign, key in [(1, "light"), (-1, "dark")]:
            data = np.clip((fade - 128) * 2 * sign, 0, 255).astype("uint8")
            save(
                "discolouration_" + key + "_after",
                sample(data, B, 0.04) * mask,
                "source_strength",
            )
        rain = sample(np.asarray(Image.open(folder / "film.png")), S, 0.025)
        save(
            "runoff_after",
            (rain * (plate - f)[:, :, None])[:, :, ::-1],
            "RGB_mix_weights",
        )
    assert len(records) == 17
    for key, area in [
        ("steel_before", ref["area_mm2"]["scribe"]),
        ("excluded_ends", ref["excluded_ends_mm2"]),
        ("footprint_after", ref["area_mm2"]["full_footprint"]),
        ("lateral_corrosion", ref["net_corrosion_mm2"]),
    ]:
        assert abs(records[key]["area_mm2"] - area) < 0.001, (
            key,
            records[key]["area_mm2"],
            area,
        )
    mean = records["lateral_corrosion"]["area_mm2"] / (2 * ref["length_mm"])
    assert abs(mean - ref["reference_mm"]) < 0.00001
    target = [int(g["plan"]["target_" + k]) for k in "RGB"]
    difference = np.array(metrics["before_rgb"]) - target
    metrics["max_channel_error"] = float(abs(difference).max())
    assert max(abs(np.array(metrics["before_rgb"]) - metrics["after_rgb"])) < 20, (
        metrics
    )
    result = dict(
        seed=g["seed"],
        pitch_mm=P,
        size_px=[W, H],
        encoding="uint16 / 65535",
        appearance=metrics,
        reference_mm=ref["reference_mm"],
        projected_mean_mm=mean,
        maps=records,
    )
    runoff.write(dst / "index.json", result)
    return result
