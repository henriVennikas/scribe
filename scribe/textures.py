"""Create the material fields and separate nuisance masks."""

import numpy as np
from PIL import Image

from . import runoff, surface
from .wear import settings


def prepare(folder, g, ref):
    seed = g["seed"]
    wear = settings(ref["reference_mm"], seed)
    e, f = wear["edge_score"], wear["runoff_score"]
    rng = np.random.default_rng([seed, 25])
    # Hold the exposure-independent background parameters fixed across matched cases.
    angle = float(rng.choice([-1, 1]) * rng.uniform(14, 32))
    n = 0 if f == 0 else 1 + round(8 * f)
    marks = runoff.draw_sources(
        g,
        seed,
        angle,
        9 + 16 * f,
        0.28 + 1.16 * f,
        0.12 + 0.68 * f,
        0.8 - 0.56 * f,
        n - 1,
    )
    pigment = dict(extinction=[0.51, 1.08, 2.4], linear_rgb=[0.083, 0.022, 0.005])
    spec = dict(
        seed=seed,
        units="mm",
        angle_convention="from -Y towards +X",
        pitch_mm=runoff.PITCH,
        origin_lower_left_mm=[runoff.X0, runoff.Y0],
        pigment=pigment,
        sources=marks,
    )
    runoff.write(folder / "runoff.json", spec)
    film = runoff.make_map(g, marks, pigment)
    if film[:, [0, -1]].any():
        raise ValueError("Runoff texture clipped at lateral boundary")
    Image.fromarray(film).save(folder / "film.png", compress_level=2)
    wear.update(runoff_sources=len(marks), edge_factor=2.15 * e**1.55)
    runoff.write(folder / "wear.json", wear)
    preset = (
        2100,
        95,
        int(rng.integers(65, 300)),
        wear["edge_factor"],
        float(rng.uniform(0.06, 0.14)),
    )
    surface.generate(folder, seed, preset)
    return wear
