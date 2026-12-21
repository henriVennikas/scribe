"""Entry point for Blender's embedded Python. Use python -m scribe to launch."""

import hashlib
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT))
from scribe.frames import aperture, frames, transform
from scribe.materials import add_oxide, attach_film, finish, mat
from scribe.paint import adapt


def configure(folder, device):
    bpy.ops.wm.open_mainfile(filepath=str(ASSETS / "scanner.blend"), use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    s = bpy.context.scene
    assert s.render.engine == "CYCLES"
    devices = []
    if device == "CPU":
        s.cycles.device = "CPU"
        s.cycles.denoising_use_gpu = False
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        devices = prefs.get_devices_for_type(device)
        for d in devices:
            d.use = d.type == device
        if not any(d.use for d in devices):
            raise RuntimeError(f"No {device} device available. Try --device CPU.")
        s.cycles.device = "GPU"
    evidence = dict(
        backend=device,
        scene_device=s.cycles.device,
        blender=bpy.app.version_string,
        devices=[dict(type=d.type, name=d.name, enabled=bool(d.use)) for d in devices],
    )
    (folder / "render_device.json").write_text(json.dumps(evidence, indent=2))


def save_and_render(out, state):
    s = bpy.context.scene
    s.cycles.use_adaptive_sampling = False
    s.cycles.samples = 16
    s.cycles.use_denoising = True
    s.render.resolution_x, s.render.resolution_y = (1440, 2160)
    s.camera.data.ortho_scale = 0.164
    s.camera.location.x = s.camera.location.y = 0
    s.camera.rotation_euler.z = 0
    s.render.filepath = "//" + state + ".png"
    bpy.ops.wm.save_as_mainfile(filepath=str(out / (state + ".blend")), compress=True)
    bpy.ops.render.render(write_still=True)


def solid(g, state, name, low, high, mat, track=None):
    steel = track is not None
    y, l, r = aperture(g, state == "after", name == "Layered scribe")
    to_world, _, _ = frames(g, state)
    outline = transform(
        g["plate_cut"]["outline_xy_mm"],
        np.linalg.inv(np.vstack((g["stencil_pose"]["matrix_xy_mm"], [0, 0, 1]))),
    )
    assert y.max() < outline[:26, 1].min() and y.min() > outline[26:, 1].max()
    # Intersect the actual sloping sides of the cut blank at every station.
    xl = np.interp(y, outline[[26, 25], 1], outline[[26, 25], 0])
    xr = np.interp(y, outline[[51, 0], 1], outline[[51, 0], 0])
    verts = []
    faces = []
    slots = []
    cache = {}

    def v(x, y, z=high):
        key = (x, y, z)
        if key not in cache:
            cache[key] = len(verts)
            verts.append((x * 0.001, y * 0.001, z * 1e-6))
        return cache[key]

    def face(ids, slot=0):
        ids = list(dict.fromkeys(ids))
        if len(ids) > 2:
            faces.append(ids)
            slots.append(slot)

    rows = []
    for i, (u, a, b, h) in enumerate(zip(y, l, r, xl)):
        row = [v(h, u), v(a, u), v(b, u), v(xr[i], u)]
        if steel:
            row += (
                [
                    v(a + (b - a) * t, u, high - z)
                    for t, z in ((0.12, 12), (0.5, 10), (0.88, 12))
                ]
                if a != b
                else [row[1]] * 3
            )
        rows.append(row)
    for p, q in zip(rows, rows[1:]):
        face([p[0], p[1], q[1], q[0]])
        face([p[2], p[3], q[3], q[2]])
        if steel:
            for a, b in [(1, 4), (4, 5), (5, 6), (6, 2)]:
                face([p[a], p[b], q[b], q[a]], 1)
    # A fan beyond each end works for both flat-ended cuts and pointed fronts.
    for sign, row, arc in [(1, rows[-1], outline[:26]), (-1, rows[0], outline[26:])]:
        u = y[-1] if sign > 0 else y[0]
        centre = v(0, (arc[:, 1].mean() + u) / 2)
        chord = [row[i] for i in ([0, 1, 4, 5, 6, 2, 3] if steel else [0, 1, 2, 3])]
        ends = (chord if sign > 0 else chord[::-1]) + [v(*xy) for xy in arc]
        for a, b in zip(ends, ends[1:] + ends[:1]):
            face([centre, a, b])
    n = len(verts)
    verts.extend([(x, y, low * 1e-6) for x, y, z in verts[:n]])
    boundary = set()
    for f in faces[:]:
        face([i + n for i in reversed(f)])
        for a, b in zip(f, f[1:] + f[:1]):
            if (b, a) in boundary:
                boundary.remove((b, a))
            else:
                assert (a, b) not in boundary
                boundary.add((a, b))
    for a, b in sorted(boundary):
        face([b, a, a + n, b + n])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    if steel:
        mesh.materials.append(track)
    mesh.polygons.foreach_set("material_index", np.array(slots, np.int32))
    mesh.update()
    assert not mesh.validate(verbose=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (*(0.001 * to_world[:2, 2]), 0)
    obj.rotation_euler.z = np.arctan2(to_world[1, 0], to_world[0, 0])
    for side, i in [("left", 1), ("right", 2)]:
        obj[side] = [row[i] for row in rows]
    obj["thickness_um"] = high - low
    return obj


def coating(m, g, state):
    adapt(m, state == "after")
    tree = m.node_tree
    link = tree.links.new
    by = {n.label: n for n in tree.nodes}
    bs = tree.nodes["Principled BSDF"]
    bs.inputs["Specular IOR Level"].default_value = 0.024
    out = tree.nodes["Material Output"]
    vol = tree.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (0, 0, 0, 1)
    vol.inputs["Density"].default_value = 2000
    link(vol.outputs[0], out.inputs["Volume"])
    # Object coordinates are local to the scribe. Map to the nominal blank
    # before sampling paint fields, so weathering stays at the actual edges.
    src = by["Plate-local coordinates"].outputs["Object"]
    xy = tree.nodes.new("ShaderNodeCombineXYZ")
    for i, row in enumerate(frames(g, state)[2][:2]):
        dot = tree.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        link(src, dot.inputs[0])
        dot.inputs[1].default_value = (*row[:2], 0)
        bias = tree.nodes.new("ShaderNodeMath")
        bias.operation = "ADD"
        link(dot.outputs["Value"], bias.inputs[0])
        bias.inputs[1].default_value = row[2] * 0.001
        link(bias.outputs[0], xy.inputs[i])
    uv = by["100 × 150 mm face"]
    link(xy.outputs[0], uv.inputs[0])
    tex = by["RAL6031 composite | W 19"]
    tex.extension = "MIRROR"
    off = tree.nodes.new("ShaderNodeVectorMath")
    off.operation = "ADD"
    link(uv.outputs[0], off.inputs[0])
    off.inputs[1].default_value = (*g["field_offset"], 0)
    link(off.outputs[0], tex.inputs["Vector"])
    mix = tree.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    link(tex.outputs[0], mix.inputs[0])
    mix.inputs[1].default_value = g["paint_strength"]
    mix.inputs[2].default_value = 0.03125568 * (1 - g["paint_strength"])
    link(mix.outputs[0], bs.inputs["Transmission Weight"])
    link(mix.outputs[0], by["Original relief | 0.25 minus composite"].inputs[1])


def verify(g, state, folder):
    bpy.ops.wm.open_mainfile(
        filepath=str(folder / (state + ".blend")), use_scripts=False
    )
    m = frames(g, state)[0]
    check = {}
    for name in ["Carbon steel", "Primer", "Topcoat"]:
        o = bpy.data.objects[name]
        mesh = o.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        assert (
            all(e.is_manifold and e.is_contiguous for e in bm.edges)
            and bm.calc_volume(signed=True) > 0
        )
        bm.free()
        T = np.asarray(o.matrix_world)
        assert np.allclose(T[:2, :2], m[:2, :2], atol=1e-6) and np.allclose(
            T[:2, 3] * 1000, m[:2, 2], atol=1e-6
        )
        a = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", a)
        a = a.reshape(-1, 3).astype(float) * 1000
        assert abs(np.ptp(a[:, 2]) * 1000 - o["thickness_um"]) < 0.001
        l, r = [a[list(o[k])] for k in ["left", "right"]]
        y = l[:, 1]
        w = r[:, 0] - l[:, 0]
        assert np.all(w >= 0) and np.all(np.diff(y) >= 0)
        full = (w[1:] + w[:-1]) @ np.diff(y) / 2
        if name == "Topcoat":
            check["outer_opening_mm2"] = float(full)
            continue
        lo, hi = np.array(g["limits_y"]) / 1000
        a = np.maximum(lo, y[:-1])
        b = np.minimum(hi, y[1:])
        j = b > a
        f = ((a[j] + b[j]) / 2 - y[:-1][j]) / np.diff(y)[j]
        area = (w[:-1][j] + np.diff(w)[j] * f) @ (b[j] - a[j])
        ref = json.loads((folder / "reference.json").read_text())["area_mm2"]
        assert abs(area - ref["footprint" if state == "after" else "scribe"]) < 0.0005
        assert (
            abs(full - ref["full_footprint" if state == "after" else "scribe"]) < 0.0005
        )
        check.update(area_mm2=float(area), excluded_mm2=float(full - area))
    packed = {
        i.name: hashlib.sha256(i.packed_file.data).hexdigest()
        for i in bpy.data.images
        if i.packed_file
    }
    for k in ["coating.png", "composite.png"] + (
        ["exposure.png", "film.png"] if state == "after" else []
    ):
        path = (ASSETS if k == "composite.png" else folder) / k
        assert packed[k] == hashlib.sha256(path.read_bytes()).hexdigest()
    check["packed"] = packed
    return check


def render(folder, device):
    g = json.loads((folder / "geometry.json").read_text())
    checks = {}
    for state in ["before", "after"]:
        start = time.monotonic()
        after = state == "after"
        configure(folder, device)
        m = mat("Matte topcoat", g["paint_linear"])
        primer = mat("Exposed primer", None)
        tool = mat("Tool track", None)
        if after:
            tool = add_oxide(g)
            film = bpy.data.images.load(str(folder / "film.png"))
            film.colorspace_settings.name = "Non-Color"
            film.pack()
            for layer_material in [m, primer]:
                attach_film(
                    layer_material,
                    film,
                    json.loads((folder / "runoff.json").read_text()),
                )
        s = bpy.context.scene
        s.cycles.max_bounces = 8
        s.cycles.seed = g["seed"] * 2 + int(after)
        steel = bpy.data.materials.new("Steel")
        steel.use_nodes = True
        bs = steel.node_tree.nodes["Principled BSDF"]
        bs.inputs["Base Color"].default_value = (0.18, 0.19, 0.20, 1)
        bs.inputs["Metallic"].default_value = 0.94
        stop = 500.1 + g["primer_um"]
        solid(g, state, "Carbon steel", 0, 500, steel, tool)
        solid(g, state, "Primer", 500.1, stop, primer)
        layer = solid(
            g, state, "Layered scribe", stop + 0.1, stop + 0.1 + g["topcoat_um"], m
        )
        finish(folder, after)
        layer.name = "Topcoat"
        coating(m, g, state)
        save_and_render(folder, state)
        checks[state] = verify(g, state, folder)
        checks[state]["seconds"] = time.monotonic() - start
    ref = json.loads((folder / "reference.json").read_text())
    mean = (checks["after"]["area_mm2"] - checks["before"]["area_mm2"]) / (
        2 * ref["length_mm"]
    )
    assert abs(mean - ref["reference_mm"]) < 1e-6
    checks.update(mesh_mean_mm=mean, reference_mm=ref["reference_mm"], passed=True)
    (folder / "checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    folder, device = sys.argv[sys.argv.index("--") + 1 :]
    render(Path(folder).resolve(), device)
