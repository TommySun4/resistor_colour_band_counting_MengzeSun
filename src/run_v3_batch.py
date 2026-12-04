"""Run the local V3 entry point on the images declared in a GT manifest."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(args):
    project = args.project.resolve()
    base = args.images_dir.resolve() if args.images_dir else project / "data/images"
    output = args.output.resolve()
    source = [project / "src" / name for name in ("v3_main.py", "v3_pipeline.py")]
    models = [project / "models" / name for name in ("resistor_best.pt", "colour_band_best.pt")]
    with args.image_list.open(encoding="utf-8-sig", newline="") as handle:
        names = [row["image_id"].strip() for row in csv.DictReader(handle)]
    if not names or len(set(names)) != len(names):
        raise ValueError("image_list needs unique image IDs")
    inputs = []
    for name in names:
        image = (base / name).resolve()
        if not name or Path(name).is_absolute() or not image.is_relative_to(base):
            raise ValueError(f"Expected an image path relative to {base}: {name!r}")
        inputs.append(image)
    hashes = {str(p): sha256(p) for p in [*source, *models, *inputs]}
    output.mkdir(parents=True, exist_ok=False)
    options = ["--mode", "adaptive", "--rotation", "auto", "--no-overlap-fix",
               "--device", args.device, "--resistor-conf", "0.25", "--resistor-iou", "0.45",
               "--resistor-size", "960", "--band-conf", "0.10", "--band-iou", "0.45",
               "--band-size", "960", "--padding", "0.08", "--switch-margin", "0.70"]
    commands, rows = [], []
    for number, (name, image) in enumerate(zip(names, inputs), 1):
        run_dir = output / f"image_{number:04d}"
        command = [sys.executable, "-m", "src.v3_main", "--image", str(image),
                   "--output", str(run_dir), "--resistor-model", str(models[0]),
                   "--band-model", str(models[1]), *options]
        commands.append(command)
        subprocess.run(command, cwd=project, check=True)
        result = run_dir / "results.json"
        if not result.is_file():
            raise ValueError(f"V3 did not produce {result}")
        rows.append((name, str(result.relative_to(output))))
    (output / "run_provenance.json").write_text(json.dumps({
        "project": str(project), "commands": commands, "input_sha256": hashes,
    }, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "results_json"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    parser.add_argument("--device", default="cpu")
    try:
        run(parser.parse_args())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Batch error: {exc}\n")


if __name__ == "__main__":
    main()
