"""Plate cutting and repeat scanner placement in millimetres, with independent seeds."""

import math
import random

SIZE_BOUND_UM = 500
ANGLE_BOUND_DEG = 0.20
BLOCK_BOUND_MM = 0.40
PLACEMENT_BOUND_DEG = 0.25
STENCIL_OFFSET_BOUND_MM = 1.5
STENCIL_ROTATION_BOUND_DEG = 1.0
END_OFFSET_BOUND_UM = 2000
END_GRID_UM = 100
NOMINAL_RADIUS_MM = 1.2
CORNER_STEPS = 12


def symmetric_draw(rng, bound):
    return rng.triangular(-bound, bound, 0.0)


def sample_stencil_pose(seed, nominal_limits_um):
    """Place the stencil's zero station in the plate frame and select the two stroke ends."""
    rng = random.Random(f"stencil-placement-v1:{seed}")
    offset = symmetric_draw(rng, STENCIL_OFFSET_BOUND_MM)
    angle = symmetric_draw(rng, STENCIL_ROTATION_BOUND_DEG)
    stations = [
        station
        + END_GRID_UM * round(symmetric_draw(rng, END_OFFSET_BOUND_UM) / END_GRID_UM)
        for station in nominal_limits_um
    ]
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    return {
        "seed": seed,
        "lateral_offset_mm": offset,
        "rotation_deg": angle,
        "matrix_xy_mm": [[c, -s, offset], [s, c, 0.0]],
        "axis_stations_um": stations,
        "axis_endpoints_plate_mm": [
            [offset - s * y / 1000, c * y / 1000] for y in stations
        ],
        "sampling": {
            "distribution": "independent symmetric triangular draws, mode zero",
            "lateral_offset_bound_mm": STENCIL_OFFSET_BOUND_MM,
            "rotation_bound_deg": STENCIL_ROTATION_BOUND_DEG,
            "axial_endpoint_offset_bound_um": END_OFFSET_BOUND_UM,
            "endpoint_grid_um": END_GRID_UM,
        },
    }


def rounded_outline(nominal_w, nominal_h, affine):
    """Apply the cut to the same rounded blank used by the scanner rig."""
    r = NOMINAL_RADIUS_MM
    cx, cy = nominal_w / 2 - r, nominal_h / 2 - r
    outline = []
    for x, y, start_angle in [
        (cx, cy, 0),
        (-cx, cy, 90),
        (-cx, -cy, 180),
        (cx, -cy, 270),
    ]:
        for i in range(CORNER_STEPS + 1):
            angle = math.radians(start_angle + 90 * i / CORNER_STEPS)
            u, v = x + r * math.cos(angle), y + r * math.sin(angle)
            outline.append([affine[0][0] * u + affine[0][1] * v, affine[1][1] * v])
    return outline


def apply_plate_cut(geometry, seed):
    """Populate the single, immutable specimen outline before any scanner placement."""
    rng = random.Random(f"plate-cut-v1:{seed}")
    nominal = list(
        geometry.get("plate_cut", {}).get("nominal_size_um", geometry["plate_size_um"])
    )
    width_um = nominal[0] + round(symmetric_draw(rng, SIZE_BOUND_UM))
    height_um = nominal[1] + round(symmetric_draw(rng, SIZE_BOUND_UM))
    width, height = width_um / 1000, height_um / 1000
    error = symmetric_draw(rng, ANGLE_BOUND_DEG)
    # Left/right side leans towards -x at the top for a positive lower-left angle error.
    lean = -height * math.tan(math.radians(error))
    affine = [
        [width_um / nominal[0], lean * 1000 / nominal[1]],
        [0, height_um / nominal[1]],
    ]
    corners = [
        [-width / 2 - lean / 2, -height / 2],
        [width / 2 - lean / 2, -height / 2],
        [width / 2 + lean / 2, height / 2],
        [-width / 2 + lean / 2, height / 2],
    ]
    outline = rounded_outline(nominal[0] / 1000, nominal[1] / 1000, affine)

    geometry["plate_cut"] = {
        "model": "centred affine cut of nominal rounded plate",
        "seed": seed,
        "nominal_size_um": nominal,
        "width_mm": width,
        "height_mm": height,
        "squareness_error_deg": error,
        "lower_left_angle_deg": 90 + error,
        "affine_xy": affine,
        "virtual_corners_mm": corners,
        "outline_xy_mm": outline,
        "nominal_corner_radius_mm": NOMINAL_RADIUS_MM,
        "segments_per_corner": CORNER_STEPS,
    }
    geometry["plate_size_um"] = [width_um, height_um, nominal[2]]
    update_scribe_clearances(geometry)
    geometry["plate_cut"]["sampling"] = {
        "distribution": "independent symmetric triangular, mode zero",
        "dimension_deviation_limit_um": SIZE_BOUND_UM,
        "dimension_grid_um": 1,
        "squareness_error_limit_deg": ANGLE_BOUND_DEG,
    }


def update_scribe_clearances(geometry):
    width_um, height_um, _ = geometry["plate_size_um"]
    cut = geometry.get("plate_cut")
    outline = (
        cut["outline_xy_mm"]
        if cut is not None
        else rounded_outline(width_um / 1000, height_um / 1000, [[1, 0], [0, 1]])
    )
    scribe = [(x / 1000, y / 1000) for x, y in geometry["scribe"]]
    start_y, end_y = geometry["limits_y"]
    pose = geometry.get("stencil_pose")
    if pose is not None:
        (a, b, tx), (c, d, ty) = pose["matrix_xy_mm"]
        scribe = [(a * x + b * y + tx, c * x + d * y + ty) for x, y in scribe]
        start_y, end_y = [1000 * point[1] for point in pose["axis_endpoints_plate_mm"]]
    # Signed distance to the supporting lines of a convex outline is positive inside.
    clearance = min(
        ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / math.hypot(bx - ax, by - ay)
        for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1])
        for x, y in scribe
    )
    if clearance <= 0:
        raise ValueError("The opening intersects or extends beyond the plate perimeter")
    if cut is not None:
        cut["min_scribe_to_perimeter_mm"] = clearance
    if pose is not None:
        pose["min_scribe_to_perimeter_mm"] = clearance
    geometry["end_clearances_um"] = [height_um / 2 + start_y, height_um / 2 - end_y]


def scanner_pose(geometry, acquisition=0):
    """Rigid map from plate coordinates to scanner coordinates, with distances in mm."""
    if type(acquisition) is not int or acquisition < 0:
        raise ValueError("The acquisition index must be a nonnegative integer")
    cut = geometry.get("plate_cut")
    if cut is None and acquisition == 0:
        return {
            "model": "legacy centred scanner placement",
            "acquisition": acquisition,
            "rotation_deg": 0.0,
            "translation_mm": [0.0, 0.0],
            "block_offset_mm": [0.0, 0.0],
            "matrix_xy_mm": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        }
    if cut is None:
        seed = geometry["seed"]
        nominal = geometry["plate_size_um"]
        ax, ay = -nominal[0] / 2000, -nominal[1] / 2000
    else:
        seed = cut["seed"]
        nominal = cut["nominal_size_um"]
        ax, ay = cut["virtual_corners_mm"][0]
    rng = random.Random(f"plate-pose-v1:{seed}:{acquisition}")
    dx, dy = (symmetric_draw(rng, BLOCK_BOUND_MM) for _ in range(2))
    angle = symmetric_draw(rng, PLACEMENT_BOUND_DEG)
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    # The extrapolated lower and left edges define a virtual corner, including
    # when the actual plate corner is rounded. The blocks locate that datum.
    target = [-nominal[0] / 2000 + dx, -nominal[1] / 2000 + dy]
    tx, ty = target[0] - (c * ax - s * ay), target[1] - (s * ax + c * ay)
    return {
        "model": "block-guided placement about the virtual lower-left corner",
        "seed": seed,
        "acquisition": acquisition,
        "block_offset_mm": [dx, dy],
        "plate_anchor_mm": [ax, ay],
        "scanner_anchor_mm": target,
        "rotation_deg": angle,
        "translation_mm": [tx, ty],
        "matrix_xy_mm": [[c, -s, tx], [s, c, ty]],
        "sampling": {
            "distribution": "independent symmetric triangular, mode zero",
            "block_offset_limit_mm": BLOCK_BOUND_MM,
            "rotation_limit_deg": PLACEMENT_BOUND_DEG,
        },
    }
