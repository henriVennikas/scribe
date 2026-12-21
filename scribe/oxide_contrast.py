"""Physical-coordinate colour detail for the oxide material."""

import hashlib


def contrast_parameters(seed):
    def draw(key, low, high):
        digest = hashlib.sha256(f"oxide-v4|{seed}|{key}".encode("ascii")).digest()
        return low + (high - low) * int.from_bytes(digest[:8], "big") / 2**64

    islands = []
    if draw("localized-dark", 0, 1) < 0.35:
        count = min(3, 1 + int(draw("count", 0, 3)))
        for index in range(count):
            # Stratify centres along the scribe so a single seed can have separated patches.
            islands.append(
                {
                    "along_fraction": (index + draw(f"along-{index}", 0.12, 0.88))
                    / count,
                    "across_mm": draw(f"across-{index}", -0.4, 0.4),
                    "radius_across_mm": draw(f"rx-{index}", 0.40, 1.05),
                    "radius_along_mm": draw(f"ry-{index}", 0.80, 2.70),
                }
            )
    shade = draw("dark-tone", 0.75, 1.35)
    return {
        "draw_namespace": "oxide-v4",
        "grain_lattice_mm": draw("fine-scale", 0.23, 0.37),
        "pigment_cell_lattice_mm": draw("pigment-cell-scale", 0.18, 0.30),
        "pigment_cell_gain": draw("pigment-cell-gain", 0.95, 1.25),
        "pigment_cell_phase": [draw(f"pigment-cell-{axis}", -24, 24) for axis in "xy"],
        "grain_transition_width": draw("fine-transition", 0.012, 0.026),
        "grain_dark_threshold": draw("fine-dark", 0.395, 0.445),
        "grain_light_threshold": draw("fine-light", 0.555, 0.605),
        "stain_transition_halfwidth": draw("broad-transition", 0.020, 0.034),
        "metal_transition_width": draw("metal-transition", 0.017, 0.033),
        "dark_islands": islands,
        "island_colour_linear_rgb": [shade * c for c in (0.0026, 0.0018, 0.0013)],
        "island_specular_ior_level": 0.015,
        "island_contour_lattice_mm": draw("edge-scale", 0.33, 0.57),
        "island_contour_phase": [draw(f"edge-{axis}", -24, 24) for axis in "xyz"],
    }


def grain_factor(surf, grain, params):
    """Combine irregular oxide grain with occasional high contrast between adjacent pigment cells."""
    lo, hi = params["grain_dark_threshold"], params["grain_light_threshold"]
    half = params["grain_transition_width"] / 2
    levels = [
        (0, 0.30),
        (lo - half, 0.36),
        (lo + half, 0.48),
        (hi - half, 0.52),
        (hi + half, 0.65),
        (1, 0.72),
    ]
    tone = surf.ramp(grain, -770, [(p, (v,) * 3) for p, v in levels])

    # Sample one random pigment value per cell. Warping the coordinates by the
    # oxide grain distorts their boundaries. No material is applied to the edge itself.
    scale = 1000 / params["pigment_cell_lattice_mm"]
    coords = surf.nodes.new("ShaderNodeVectorMath")
    coords.operation = "MULTIPLY_ADD"
    coords.location = (-1100, -1100)
    surf.link(surf.xyz, coords.inputs[0])
    coords.inputs[1].default_value = (scale, scale, 0)
    coords.inputs[2].default_value = (*params["pigment_cell_phase"], 0)
    warp = surf.nodes.new("ShaderNodeVectorMath")
    warp.operation = "MULTIPLY_ADD"
    warp.location = (-900, -1100)
    surf.link(grain, warp.inputs[0])
    warp.inputs[1].default_value = (0.75, -0.54, 0)
    surf.link(coords.outputs["Vector"], warp.inputs[2])
    cells = surf.nodes.new("ShaderNodeTexVoronoi")
    cells.label = "Fine pigment cells"
    cells.location = (-680, -1100)
    cells.voronoi_dimensions = "2D"
    cells.feature = "F1"
    cells.inputs["Scale"].default_value = 1
    cells.inputs["Randomness"].default_value = 1
    surf.link(warp.outputs["Vector"], cells.inputs["Vector"])
    channel = surf.nodes.new("ShaderNodeSeparateColor")
    channel.location = (-440, -1100)
    surf.link(cells.outputs["Color"], channel.inputs[0])
    # The colour ramp returns half the oxide grain factor. The cell factor
    # averages one across equiprobable pigments, hence the factor of two here.
    gain = params["pigment_cell_gain"]
    pigment = surf.nodes.new("ShaderNodeMath")
    pigment.operation = "MULTIPLY_ADD"
    pigment.location = (-250, -1100)
    surf.link(channel.outputs[0], pigment.inputs[0])
    pigment.inputs[1].default_value = 2 * gain
    pigment.inputs[2].default_value = 2 - gain
    factor = surf.nodes.new("ShaderNodeMath")
    factor.operation = "MULTIPLY"
    factor.label = "Grain pigment multiplier"
    factor.location = (-285, -750)
    surf.link(tone, factor.inputs[0])
    surf.link(pigment.outputs[0], factor.inputs[1])
    return factor.outputs[0]


def apply_dark_islands(surf, brown, params, limits_um):
    if not params["dark_islands"]:
        return brown

    # Evaluate each irregular island in scribe coordinates using physical semiaxes.
    distance = None
    for i, island in enumerate(params["dark_islands"]):
        rx, ry = island["radius_across_mm"], island["radius_along_mm"]
        cy = (
            limits_um[0] + island["along_fraction"] * (limits_um[1] - limits_um[0])
        ) / 1000
        position = surf.nodes.new("ShaderNodeVectorMath")
        position.operation = "MULTIPLY_ADD"
        position.label = "Local island coordinates"
        position.location = (-1040, 1500 + 220 * i)
        surf.link(surf.xyz, position.inputs[0])
        position.inputs[1].default_value = (1000 / rx, 1000 / ry, 0)
        position.inputs[2].default_value = (-island["across_mm"] / rx, -cy / ry, 0)
        radius = surf.nodes.new("ShaderNodeVectorMath")
        radius.operation = "LENGTH"
        radius.location = (-840, 1500 + 220 * i)
        surf.link(position.outputs["Vector"], radius.inputs[0])
        nearest = radius.outputs["Value"]
        if distance is not None:
            union = surf.nodes.new("ShaderNodeMath")
            union.operation = "MINIMUM"
            union.location = (-600, 1500 + 220 * i)
            surf.link(distance, union.inputs[0])
            surf.link(nearest, union.inputs[1])
            nearest = union.outputs[0]
        distance = nearest

    edge_noise = surf.noise(
        "Irregular dark oxide contour",
        1220,
        (params["island_contour_lattice_mm"],) * 3,
        1.5,
        params["island_contour_phase"],
    )
    radius = surf.nodes.new("ShaderNodeMath")
    radius.operation = "MULTIPLY_ADD"
    radius.location = (-480, 1260)
    surf.link(edge_noise, radius.inputs[0])
    radius.inputs[1].default_value = 1.2
    radius.inputs[2].default_value = 0.4
    interior = surf.nodes.new("ShaderNodeMath")
    interior.operation = "SUBTRACT"
    interior.location = (-260, 1400)
    surf.link(radius.outputs[0], interior.inputs[0])
    surf.link(distance, interior.inputs[1])
    mask = surf.ramp(interior.outputs[0], 1640, [(0, (0,) * 3), (0.075, (1,) * 3)])

    mix = surf.nodes.new("ShaderNodeMixRGB")
    mix.label = "Localized dark oxide"
    mix.location = (-40, 940)
    surf.link(mask, mix.inputs[0])
    surf.link(brown, mix.inputs[1])
    mix.inputs[2].default_value = (*params["island_colour_linear_rgb"], 1)

    specular = surf.nodes.new("ShaderNodeMath")
    specular.operation = "MULTIPLY_ADD"
    specular.label = "Dark oxide surface reflection"
    specular.location = (30, 1240)
    surf.link(mask, specular.inputs[0])
    specular.inputs[1].default_value = params["island_specular_ior_level"] - 0.18
    specular.inputs[2].default_value = 0.18
    surf.link(specular.outputs[0], surf.shader.inputs["Specular IOR Level"])
    return mix.outputs[0]
