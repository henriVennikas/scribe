"""Composite transmission and bump fields for the topcoat."""

import json
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "assets"
orig = json.loads((ROOT / "paint.json").read_text())


def adapt(m, after):
    tree = m.node_tree
    link = tree.links.new
    nodes = tree.nodes
    by = {n.label: n for n in nodes}

    def add(code, title, x, y):
        a = nodes.new("ShaderNode" + code)
        a.label = title
        a.location = (x, y)
        return a

    def configure(shader, id):
        for key in ("IOR", "Roughness", "Transmission Weight", "Specular IOR Level"):
            shader.inputs[key].default_value = orig[id]["inputs"][key]

    bs = nodes["Principled BSDF"]
    configure(bs, "Principled BSDF")
    base = np.array(bs.inputs["Base Color"].default_value[:3])
    dark = by["Dark flecks"]
    dark.inputs[2].default_value = (*(base * 0.025), 1)
    if after:
        ramp = by["Uneven paint colour"].color_ramp.elements
        for e, v in zip(
            ramp,
            [
                base * 0.56,
                base,
                base * 0.87 + np.array([0.173, 0.094, 0.035])
                if base.mean() > 0.2
                else base * 1.04 + np.array([0.0032, 0.0027, 0.0022]),
            ],
        ):
            e.color = (*v, 1)
    else:
        dark.inputs[1].default_value = (*base, 1)
    im = bpy.data.images.load(str(ROOT / "composite.png"))
    im.colorspace_settings.name = "Non-Color"
    im.pack()
    tex = add("TexImage", "RAL6031 composite | W 19", -1780, 1580)
    tex.image = im
    tex.extension = "EXTEND"
    tex.interpolation = "Linear"
    link(by["100 × 150 mm face"].outputs[0], tex.inputs["Vector"])
    field = tex.outputs["Color"]
    inv = add("Math", "Original relief | 0.25 minus composite", -1330, 1580)
    inv.operation = "SUBTRACT"
    inv.use_clamp = True
    inv.inputs[0].default_value = orig["Math.005"]["inputs"]["Value"]
    link(field, inv.inputs[1])
    out = nodes["Material Output"]
    out.location = (940, 300)
    disp = add("Displacement", "Bump only | adapted from mm to m", 510, -530)
    disp.space = "OBJECT"
    m.displacement_method = "BUMP"
    disp.inputs["Scale"].default_value = orig["Displacement"]["inputs"]["Scale"] * 0.001
    disp.inputs["Midlevel"].default_value = orig["Displacement"]["inputs"]["Midlevel"]
    link(inv.outputs[0], disp.inputs["Height"])
    link(by["Plate-local coordinates"].outputs["Normal"], disp.inputs["Normal"])
    link(disp.outputs[0], out.inputs["Displacement"])
    link(field, bs.inputs["Transmission Weight"])
