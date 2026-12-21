"""Generate one specimen or a set of paired scribe renders from a CSV plan."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .geometry import make, palette, reference

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "seed split bracket mean_um family colour target_R target_G target_B".split()


def rows(paths):
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"{path} requires header {','.join(FIELDS)}")
            for row in reader:
                seed = int(row["seed"])
                if (
                    str(seed) != row["seed"]
                    or not 0 <= seed <= 1073741823
                    or seed in seen
                    or not 0 <= int(row["mean_um"]) <= 5000
                    or any(not 0 <= int(row["target_" + k]) <= 255 for k in "RGB")
                    or row["family"] not in ("anchor", "broad")
                    or (row["family"] == "anchor" and row["colour"] not in palette)
                    or None in row
                    or None in row.values()
                ):
                    raise ValueError(
                        f"Invalid or duplicate row in {path} line {reader.line_num}"
                    )
                seen.add(seed)
                yield row


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(folder):
    return {
        p.relative_to(folder).as_posix(): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "complete.json" and not p.name.startswith(".")
    }


def generate(row, output, *, blender=None, device="CPU", resume=False):
    """Publish a seed directory only after all requested checks pass."""
    if not __debug__:
        raise RuntimeError("Run without -O so that geometric checks are active.")
    output.mkdir(parents=True, exist_ok=True)
    dest = output / row["seed"]
    mode = device if blender else "geometry"
    if dest.exists():
        if resume and (dest / "complete.json").is_file():
            marker = json.loads((dest / "complete.json").read_text())
            if (
                marker["row"] == row
                and marker["mode"] == mode
                and marker["files"] == files(dest)
            ):
                return "already verified"
        raise FileExistsError(
            f"Refusing to overwrite {dest}. Choose another output directory."
        )
    with tempfile.TemporaryDirectory(dir=output, prefix=".work-") as work:
        folder = Path(work) / row["seed"]
        folder.mkdir()
        (folder / "geometry.json").write_text(
            json.dumps(make(row), separators=(",", ":"), allow_nan=False)
        )
        g = json.loads((folder / "geometry.json").read_text())
        ref = reference(g)
        (folder / "reference.json").write_text(
            json.dumps(ref, indent=2, allow_nan=False) + "\n"
        )
        if blender:
            from . import maps, textures

            textures.prepare(folder, g, ref)
            subprocess.run(
                [
                    str(blender),
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(ROOT / "scribe/render.py"),
                    "--",
                    str(folder.resolve()),
                    device,
                ],
                check=True,
            )
            index = maps.export(folder)
            if (
                row["family"] == "anchor"
                and index["appearance"]["max_channel_error"] > 45
            ):
                raise ValueError(f"Anchor calibration failed for {row['seed']}")
        marker = dict(row=row, mode=mode, files=files(folder))
        (folder / "complete.json").write_text(json.dumps(marker, indent=2) + "\n")
        folder.rename(dest)
    return f"{ref['reference_mm']:.3f} mm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="Single published seed, e.g. 342742")
    source.add_argument(
        "--batch", type=int, choices=range(1, 11), help="Published batch number"
    )
    source.add_argument(
        "--plan", type=Path, help="Custom CSV in the same format as the supplied plans"
    )
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--limit", type=int, help="Process only the first N rows")
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Skip Blender and texture generation",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip verified output of the same mode and plan",
    )
    parser.add_argument(
        "--blender", default=os.getenv("BLENDER", "blender"), help="Blender executable"
    )
    parser.add_argument(
        "--device",
        choices=["CPU", "METAL", "CUDA", "OPTIX", "HIP", "ONEAPI"],
        default="CPU",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    plans = ROOT / "plans"
    paths = (
        [args.plan]
        if args.plan
        else [plans / f"plan_{args.batch:02}.csv"]
        if args.batch
        else sorted(plans.glob("plan_??.csv"))
    )
    items = [
        r for r in rows(paths) if args.seed is None or int(r["seed"]) == args.seed
    ][: args.limit]
    if not items:
        parser.error("No matching rows. Use --plan to supply new seeds.")
    blender = None if args.geometry_only else shutil.which(args.blender)
    if not args.geometry_only and not blender:
        parser.error("Blender not found. Set --blender or use --geometry-only.")
    for i, row in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {row['seed']}", flush=True)
        print(
            generate(
                row,
                args.output,
                blender=blender,
                device=args.device,
                resume=args.resume,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
