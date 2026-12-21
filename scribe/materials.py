"""Blender shader nodes for the primer, oxide, metal and weathering."""

import hashlib

import bpy
import numpy as np

from . import oxide_contrast

MM = 0.001


def appearance_parameters(seed, *, version=5):
    """Stable keyed draws keep material choices independent of geometry generation."""
    # Share v2 phases, grain, and pigment draws for matched comparisons with v3.
    namespace = "oxide-v2" if version >= 2 else "oxide-v1"

    def draw(key, low, high):
        key_bytes = f"{namespace}|{seed}|{key}".encode("ascii")
        value = int.from_bytes(hashlib.sha256(key_bytes).digest()[:8], "big") / 2**64
        return low + (high - low) * value

    phases = {
        role: [draw(f"{role}|{axis}", -24, 24) for axis in "xyz"]
        for role in ("oxide", "stain", "grain", "metal_outer", "metal_track")
    }
    params = {
        "model": f"oxide-v{version}",
        "appearance_seed": seed,
        "keyed_draw": "SHA-256 in an appearance-specific namespace",
        "noise_offsets_lattice_units": phases,
        "stain_length_mm": draw("patch", 4, 10),
        "dark_transition_center": draw("dark", 0.43, 0.59),
        "oxide_warmth": draw("hue", -0.30, 0.30),
        "oxide_brightness": draw("tone", 0.77, 1.05),
        "outer_metal_transition_start": draw("flecks", 0.615, 0.713),
        "track_metal_transition_start": draw("track", 0.62, 0.70),
        "metal_transition_width": 0.055,
    }
    if version >= 2:
        # Design frequencies for the synthetic population. Lengths are Blender
        # noise lattice scales in scribe coordinates, not fitted correlation lengths.
        profile = ["near-uniform", "broad", "mottled"][
            min(int(draw("profile", 0, 3)), 2)
        ]
        previous_profile = profile
        if version >= 3:
            params["draw_namespace"] = namespace
            if profile != "mottled":
                profile = (
                    "near-uniform"
                    if draw("quiet-plate", 0, 1) < 0.12
                    else "intermediate"
                )
        # Along-scribe scale (mm), palette contrast, dark-stain mix and metal mask cap.
        ranges = {
            "near-uniform": [(22, 48), (0.03, 0.10), (0.02, 0.09), (0.04, 0.18)],
            "broad": [(9, 22), (0.40, 0.70), (0.40, 0.74), (0.15, 0.65)],
            "intermediate": [(4.5, 9), (0.60, 0.80), (0.52, 0.76), (0.22, 0.66)],
            "mottled": [(1.4, 3.8), (0.78, 1.0), (0.65, 0.98), (0.35, 0.98)],
        }
        length, contrast, stain, metal = ranges[profile]
        bump = {
            "near-uniform": (0.008, 0.019),
            "broad": (0.017, 0.040),
            "mottled": (0.028, 0.057),
        }[previous_profile]
        stain_length_ratio = (1.5, 2.2) if profile == "intermediate" else (2.1, 3.6)
        along = draw("oxide-length", *length)
        params.update(
            tonal_profile=profile,
            oxide_scale_along_mm=along,
            oxide_scale_across_mm=along * draw("oxide-across-ratio", 0.52, 0.94),
            oxide_color_contrast=draw("oxide-contrast", *contrast),
            oxide_noise_detail=draw("oxide-detail", 0.45, 1.35)
            if profile != "mottled"
            else 3.2,
            oxide_anchor_rgb_linear=[0.15, 0.047, 0.014],
            stain_length_mm=along * draw("stain-length-ratio", *stain_length_ratio),
            stain_mix_strength=draw("stain-amplitude", *stain),
            metal_mask_cap=draw("metal-amplitude", *metal),
            grain_bump_distance_mm=draw("grain-height", *bump),
            oxide_grain_scale_mm=draw("colour-grain-scale", 0.28, 0.45),
            oxide_grain_gain=draw("colour-grain-gain", 1.0, 1.5),
        )
    if version >= 4:
        params["local_contrast"] = oxide_contrast.contrast_parameters(seed)
        params["oxide_grain_scale_mm"] = params["local_contrast"]["grain_lattice_mm"]
        params["metal_transition_width"] = params["local_contrast"][
            "metal_transition_width"
        ]
        del params[
            "oxide_grain_gain"
        ]  # The new pigment ramp supplies the grain multiplier.
    return params


class Surface:
    def __init__(self, name):
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.nodes = self.material.node_tree.nodes
        self.link = self.material.node_tree.links.new
        self.shader = self.nodes.get("Principled BSDF")
        self.shader.location = (350, 200)
        self.nodes.get("Material Output").location = (660, 200)
        coords = self.nodes.new("ShaderNodeTexCoord")
        coords.location = (-1260, 180)
        self.xyz = coords.outputs["Object"]

    def noise(self, label, row, scales_mm, detail, phase=None):
        scale = self.nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = tuple(1000 / v for v in scales_mm)
        scale.location = (-1030, row)
        self.link(self.xyz, scale.inputs[0])
        noise = self.nodes.new("ShaderNodeTexNoise")
        noise.location = (-800, row)
        noise.label = label
        coords = scale.outputs["Vector"]
        if phase is not None:
            offset = self.nodes.new("ShaderNodeVectorMath")
            offset.operation = "ADD"
            offset.label = "Seeded pattern offset"
            offset.location = (-990, row - 130)
            self.link(coords, offset.inputs[0])
            offset.inputs[1].default_value = phase
            coords = offset.outputs["Vector"]
        self.link(coords, noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = 1
        noise.inputs["Detail"].default_value = detail
        return noise.outputs["Fac"]

    def ramp(self, source, row, stops):
        node = self.nodes.new("ShaderNodeValToRGB")
        node.location = (-510, row)
        self.link(source, node.inputs["Fac"])
        elements = node.color_ramp.elements
        for i, (position, rgb) in enumerate(stops):
            element = elements[i] if i < 2 else elements.new(position)
            element.position = position
            element.color = (*rgb, 1)
        return node.outputs["Color"]

    def bump(self, height, amount_mm):
        node = self.nodes.new("ShaderNodeBump")
        node.location = (-110, -520)
        self.link(height, node.inputs["Height"])
        node.inputs["Distance"].default_value = amount_mm * MM
        node.inputs["Strength"].default_value = 0.5
        self.link(node.outputs["Normal"], self.shader.inputs["Normal"])


def oxide(source, appearance):
    name = "Partly oxidized tool track"
    surf = Surface(name)
    phases = appearance["noise_offsets_lattice_units"]
    across = appearance["oxide_scale_across_mm"]
    along = appearance["oxide_scale_along_mm"]
    detail = appearance["oxide_noise_detail"]
    patches = surf.noise(
        "Oxide colours", 600, (across, along, across), detail, phases.get("oxide")
    )
    stops = [
        (0.2, (0.009, 0.004, 0.002)),
        (0.39, (0.04, 0.01, 0.003)),
        (0.48, (0.1, 0.023, 0.005)),
        (0.57, (0.21, 0.068, 0.012)),
        (0.69, (0.1, 0.044, 0.019)),
        (0.8, (0.032, 0.021, 0.015)),
    ]
    anchor = appearance["oxide_anchor_rgb_linear"]
    contrast = appearance["oxide_color_contrast"]
    stops = [
        (pos, tuple((a + contrast * (c - a) for a, c in zip(anchor, rgb))))
        for pos, rgb in stops
    ]
    warmth = appearance["oxide_warmth"]
    brightness = appearance["oxide_brightness"]
    tint = (1 - 0.2 * warmth, 1 + warmth, 1 + 0.4 * warmth)
    stops = [
        (pos, tuple((c * t * brightness for c, t in zip(rgb, tint))))
        for pos, rgb in stops
    ]
    brown = surf.ramp(patches, 600, stops)
    length = appearance["stain_length_mm"]
    width = across * 1.8
    stain = surf.noise(
        "Broad dark oxide", 1040, (width, length, width), 1.6, phases["stain"]
    )
    threshold = appearance["dark_transition_center"]
    strength = appearance.get("stain_mix_strength", 1)
    half = appearance["local_contrast"]["stain_transition_halfwidth"]
    stain_mask = surf.ramp(
        stain,
        1040,
        [(threshold - half, (strength,) * 3), (threshold + half, (0, 0, 0))],
    )
    stain_mix = surf.nodes.new("ShaderNodeMixRGB")
    stain_mix.label = "Dark oxide over warm oxide"
    stain_mix.location = (-190, 730)
    surf.link(stain_mask, stain_mix.inputs[0])
    surf.link(brown, stain_mix.inputs[1])
    stain_mix.inputs[2].default_value = (0.013, 0.007, 0.004, 1)
    brown = stain_mix.outputs[0]
    grain_scale = appearance["oxide_grain_scale_mm"]
    grain = surf.noise(
        "Fine oxide tone", -770, (grain_scale,) * 3, 1.3, phases["grain"]
    )
    local = appearance["local_contrast"]
    factor = oxide_contrast.grain_factor(surf, grain, local)
    brown = oxide_contrast.apply_dark_islands(surf, brown, local, source["limits_y"])
    granular = surf.nodes.new("ShaderNodeVectorMath")
    granular.operation = "SCALE"
    granular.location = (-155, 470)
    surf.link(brown, granular.inputs[0])
    surf.link(factor, granular.inputs["Scale"])
    brown = granular.outputs["Vector"]
    scale = (0.24, 2.4, 0.4)
    region = "track"
    flecks = surf.noise("Residual metal", 150, scale, 3, phases.get(f"metal_{region}"))
    low, high = (0.38, 0.55)
    low = appearance[f"{region}_metal_transition_start"]
    high = low + appearance["metal_transition_width"]
    cap = appearance["metal_mask_cap"]
    mask = surf.ramp(flecks, 155, [(low, (0, 0, 0)), (high, (cap,) * 3)])
    mix = surf.nodes.new("ShaderNodeMixRGB")
    mix.location = (20, 500)
    surf.link(mask, mix.inputs[0])
    surf.link(brown, mix.inputs[1])
    mix.inputs[2].default_value = (0.14, 0.15, 0.15, 1)
    base_color = mix.outputs[0]
    surf.link(base_color, surf.shader.inputs["Base Color"])
    surf.link(mask, surf.shader.inputs["Metallic"])
    rough = surf.nodes.new("ShaderNodeMath")
    rough.location = (20, 210)
    rough.operation = "MULTIPLY_ADD"
    surf.link(mask, rough.inputs[0])
    rough.inputs[1].default_value = -0.45
    rough.inputs[2].default_value = 0.85
    surf.link(rough.outputs[0], surf.shader.inputs["Roughness"])
    surf.shader.inputs["Specular IOR Level"].default_value = 0.18
    bump_distance = appearance["grain_bump_distance_mm"]
    surf.bump(
        surf.noise("Fine grain", -460, (0.13, 0.13, 0.13), 3, phases.get("grain")),
        bump_distance,
    )
    return surf.material


def mat(layer, colour):
    s = Surface(layer)
    if layer == "Exposed primer":
        a = s.noise("Primer granules", 200, (0.040, 0.043, 0.05), 2.6, (7, 3, 5))
        b = s.noise("Adhesion patches", -160, (0.32, 0.68, 0.2), 2.4)
        combine = s.nodes.new("ShaderNodeMixRGB")
        combine.inputs[0].default_value = 0.30
        s.link(a, combine.inputs[1])
        s.link(b, combine.inputs[2])
        col = s.ramp(
            combine.outputs[0],
            250,
            [
                (0.29, (0.002, 0.002, 0.003)),
                (0.47, (0.017, 0.015, 0.014)),
                (0.57, (0.044, 0.041, 0.039)),
                (0.7, (0.15, 0.135, 0.12)),
            ],
        )
        s.shader.inputs["Roughness"].default_value = 0.79
        s.shader.inputs["Specular IOR Level"].default_value = 0.06
        s.bump(a, 0.030)
    elif layer == "Tool track":
        marks = s.noise("Axial scores", 210, (0.053, 1.3, 0.4), 2.1, (4, 2, 7))
        col = s.ramp(
            marks,
            160,
            [
                (0.32, (0.006, 0.008, 0.010)),
                (0.47, (0.028, 0.034, 0.045)),
                (0.56, (0.093, 0.101, 0.11)),
                (0.70, (0.29, 0.26, 0.23)),
            ],
        )
        s.shader.inputs["Metallic"].default_value = 0.93
        s.shader.inputs["Roughness"].default_value = 0.55
        grain = s.noise("Steel grain", -350, (0.035, 0.056, 0.073), 2.6)
        relief = s.nodes.new("ShaderNodeMixRGB")
        relief.inputs[0].default_value = 0.45
        s.link(marks, relief.inputs[1])
        s.link(grain, relief.inputs[2])
        s.bump(relief.outputs[0], 0.022)
    else:
        s.shader.inputs["Roughness"].default_value = 0.92
        s.shader.inputs["Specular IOR Level"].default_value = 0.105
        s.shader.inputs["Base Color"].default_value = (*colour, 1)
        return s.material
    s.link(col, s.shader.inputs["Base Color"])
    return s.material


def add_oxide(g):
    appearance = appearance_parameters(g["seed"])
    detail = appearance["local_contrast"]
    detail["pigment_cell_lattice_mm"] = 0.040
    detail["pigment_cell_gain"] = 1.35
    appearance["oxide_grain_scale_mm"] = 0.057
    appearance["oxide_brightness"] *= 0.63
    appearance["oxide_scale_along_mm"] *= 0.43
    appearance["oxide_scale_across_mm"] *= 0.38
    return oxide(g, appearance)


def attach_film(material, texture, params):
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new

    def node(t, x, y, label):
        obj = nodes.new("ShaderNode" + t)
        obj.label = label
        obj.location = (x, y)
        return obj

    # Plate strip and surrounding paint have the same object-frame metre coordinates.
    coord = node("TexCoord", -1200, 1100, "Local plate")
    uv = node("VectorMath", -960, 1100, "Plate mm to film UV")
    uv.operation = "MULTIPLY_ADD"
    sx, sy = [v * params["pitch_mm"] for v in texture.size]
    x, y = params["origin_lower_left_mm"]
    uv.inputs[1].default_value = (1000 / sx, 1000 / sy, 0)
    uv.inputs[2].default_value = (-x / sx, -y / sy, 0)
    link(coord.outputs["Object"], uv.inputs[0])
    film = node("TexImage", -710, 1100, "Runoff weights · linear RGB")
    film.image = texture
    film.extension = "CLIP"
    film.interpolation = "Linear"
    link(uv.outputs[0], film.inputs["Vector"])
    shader = nodes.get("Principled BSDF")
    base = shader.inputs["Base Color"]
    origin = base.links[0].from_socket if base.is_linked else None
    # C = base + (pigment - base) * (1 - exp(-tau * extinction))
    diff = node("VectorMath", -370, 960, "Pigment minus underlying colour")
    diff.operation = "SUBTRACT"
    diff.inputs[0].default_value = params["pigment"]["linear_rgb"]
    mix = node("VectorMath", -80, 940, "Translucent deposit")
    mix.operation = "MULTIPLY_ADD"
    for channel in (diff.inputs[1], mix.inputs[2]):
        if origin is None:
            channel.default_value = base.default_value[:3]
        else:
            link(origin, channel)
    link(diff.outputs[0], mix.inputs[0])
    link(film.outputs[0], mix.inputs[1])
    link(mix.outputs[0], base)


def finish(out, after):
    paint = bpy.data.objects["Layered scribe"].data.materials[0]
    nodes = paint.node_tree.nodes
    link = paint.node_tree.links.new
    shader = nodes["Principled BSDF"]
    base = shader.inputs["Base Color"]
    colour = np.array(base.default_value[:3])

    def node(t, name, x, y):
        a = nodes.new("ShaderNode" + t)
        a.label = name
        a.location = (x, y)
        return a

    coord = node("TexCoord", "Plate-local coordinates", -3180, -60)
    uv = node("VectorMath", "100 × 150 mm face", -2970, -60)
    uv.operation = "MULTIPLY_ADD"
    uv.inputs[1].default_value = (10, 1000 / 150, 0)
    uv.inputs[2].default_value = (0.5, 0.5, 0)
    link(coord.outputs["Object"], uv.inputs[0])

    def field(name, y):
        image = bpy.data.images.load(str(out / (name + ".png")))
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        tex = node("TexImage", name, -2720, y)
        tex.image = image
        tex.extension = "EXTEND"
        link(uv.outputs[0], tex.inputs["Vector"])
        channels = node("SeparateColor", name, -2390, y)
        link(tex.outputs[0], channels.inputs[0])
        return channels.outputs

    def mix(label, f, a, b, x, y):
        m = node("MixRGB", label, x, y)
        link(f, m.inputs[0])
        for arg, target in [(a, m.inputs[1]), (b, m.inputs[2])]:
            if isinstance(arg, bpy.types.NodeSocket):
                link(arg, target)
            else:
                target.default_value = (*arg, 1)
        return m.outputs[0]

    def ramp(label, f, values, x, y):
        n = node("ValToRGB", label, x, y)
        link(f, n.inputs[0])
        c = n.color_ramp.elements
        c.remove(c[1])
        for i, (p, v) in enumerate(values):
            e = c.new(p) if i else c[0]
            e.position = p
            e.color = (*v, 1)
        return n.outputs[0]

    pre = field("coating", -30)
    c = colour
    if after:
        post = field("exposure", -430)
        warm = (
            colour * 0.87 + np.array([0.173, 0.094, 0.035])
            if colour.mean() > 0.2
            else colour * 1.04 + np.array([0.0032, 0.0027, 0.0022])
        )
        c = ramp(
            "Uneven paint colour",
            post[2],
            [(0, colour * 0.56), (128 / 255, colour), (1, warm)],
            -2150,
            -450,
        )
    c = mix("Dark flecks", pre[0], c, colour * 0.025, -1780, -40)
    c = mix("Pale flecks", pre[1], c, (0.42, 0.39, 0.33), -1560, -40)
    bump = node("Bump", "Inclusion relief", -550, -825)
    bump.inputs["Strength"].default_value = 0.79
    bump.inputs["Distance"].default_value = 0.000062
    link(pre[2], bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])
    if after:
        # Ochre staining on pale enamel, subdued oxide on darker enamel.
        if colour.mean() > 0.2:
            palette = [
                (0, (0.046, 0.009, 0.002)),
                (0.27, (0.23, 0.081, 0.007)),
                (0.53, (0.49, 0.215, 0.022)),
                (1, (0.68, 0.46, 0.085)),
            ]
        else:
            palette = [
                (0, (0.004, 0.002, 0.001)),
                (0.36, (0.022, 0.008, 0.003)),
                (0.68, (0.084, 0.034, 0.008)),
                (1, (0.21, 0.135, 0.052)),
            ]
        rust = ramp("Edge and isolated deposits", post[1], palette, -1810, -405)
        c = mix("Peripheral and isolated spots", post[0], c, rust, -1280, -100)
        # Preserve the old runoff node chain and feed the new coating into both base terms.
        bylabel = {n.label: n for n in nodes}
        link(c, bylabel["Pigment minus underlying colour"].inputs[1])
        link(c, bylabel["Translucent deposit"].inputs[2])
    else:
        link(c, base)
