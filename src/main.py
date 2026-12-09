
from pathlib import Path
from collections import Counter
import json
import csv
import re
import argparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO



# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(
    description="Main resistor colour-band detection pipeline"
)

parser.add_argument(
    "--image",
    type=Path,
    default=ROOT / "data" / "images" / "test.jpg",
    help="Input image path"
)

parser.add_argument(
    "--output",
    type=Path,
    default=ROOT / "outputs" / "optimization",
    help="Output directory"
)
parser.add_argument(
    "--resistor-model",
    type=Path,
    default=ROOT / "models" / "resistor_best.pt",
    help="Path to resistor detection weights"
)

parser.add_argument(
    "--band-model",
    type=Path,
    default=ROOT / "models" / "colour_band_best.pt",
    help="Path to colour-band detection weights"
)
args = parser.parse_args()

def resolve_path(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

IMAGE_PATH = resolve_path(args.image)
OUTPUT = resolve_path(args.output)
DEBUG = OUTPUT / "debug_crops"

RESISTOR_WEIGHT = resolve_path(args.resistor_model)
BAND_WEIGHT = resolve_path(args.band_model)

OUTPUT.mkdir(parents=True, exist_ok=True)
DEBUG.mkdir(parents=True, exist_ok=True)

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Keep the original Main parameters unchanged
RESISTOR_CONF = 0.35
RESISTOR_IOU = 0.40

BAND_CONF = 0.10
BAND_IOU = 0.30

FINAL_BAND_SIZE = 640

RESOLUTION_TESTS = [640, 960]
RESISTOR_CONF_TESTS = [0.25, 0.35, 0.45]
RESISTOR_IOU_TESTS = [0.30, 0.45]

print("Device:", DEVICE)
print("Input:", IMAGE_PATH)
print("Output:", OUTPUT)




# ============================================
# 2. LOAD MODELS
# ============================================

for path in [RESISTOR_WEIGHT, BAND_WEIGHT]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model: {path}")

resistor_model = YOLO(str(RESISTOR_WEIGHT))
band_model = YOLO(str(BAND_WEIGHT))

print("Resistor classes:", resistor_model.names)
print("Band classes:", band_model.names)

if resistor_model.task != "detect":
    raise ValueError("Resistor model must be YOLO detect")

if band_model.task != "detect":
    raise ValueError("Band model must be YOLO detect")


# ============================================
# 3. UTILITIES
# ============================================

def save_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def normalise_colour(name):
    name = name.lower().strip()
    aliases = {
        "violet": "purple",
        "gray": "grey",
        "go l d": "gold"
    }
    return aliases.get(name, name)


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


def remove_duplicates(items, threshold=0.75):
    """
    Experimental duplicate removal.
    Keep higher-confidence boxes.
    Does not guarantee correct removal of overlapping objects.
    """
    sorted_items = sorted(
        items,
        key=lambda x: x["confidence"],
        reverse=True
    )

    kept = []

    for item in sorted_items:
        duplicate = False

        for previous in kept:
            if box_iou(
                item["bbox"],
                previous["bbox"]
            ) >= threshold:
                duplicate = True
                break

        if not duplicate:
            kept.append(item)

    return kept


def parse_predictions(result, colour_mode=False):
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        label = str(result.names[class_id])

        if colour_mode:
            label = normalise_colour(label)

        detections.append({
            "bbox": [
                int(round(v))
                for v in box.xyxy[0].tolist()
            ],
            "label": label,
            "confidence": float(box.conf[0].item())
        })

    return detections


# ============================================
# 4. HSV COLOUR VERIFICATION
# ============================================

def hsv_colour_check(crop, predicted):
    """
    Independent heuristic check of the central band patch.
    Does not overwrite YOLO's prediction.

    Gold/yellow and metallic colours are treated as
    ambiguous because HSV alone is not reliable.
    """
    if crop is None or crop.size == 0:
        return "unknown", "uncertain"

    h, w = crop.shape[:2]

    # Use a central area to reduce background influence.
    x1, x2 = int(w * 0.25), max(int(w * 0.75), 1)
    y1, y2 = int(h * 0.25), max(int(h * 0.75), 1)

    center = crop[y1:y2, x1:x2]

    if center.size == 0:
        return "unknown", "uncertain"

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3).astype(np.float32)

    hue = float(np.median(pixels[:, 0]))
    sat = float(np.median(pixels[:, 1]))
    val = float(np.median(pixels[:, 2]))

    if val < 55:
        detected = "black"
    elif sat < 45:
        if val > 200:
            detected = "white"
        else:
            detected = "grey"
    elif hue < 5 or hue >= 175:
        detected = "red"
    elif hue < 13 and val < 145:
        detected = "brown"
    elif hue < 22:
        detected = "orange"
    elif hue < 35:
        detected = "yellow"
    elif hue < 85:
        detected = "green"
    elif hue < 135:
        detected = "blue"
    elif hue < 175:
        detected = "purple"
    else:
        detected = "unknown"

    # Gold and silver need dedicated calibration.
    if predicted in {"gold", "silver"}:
        return detected, "uncertain"

    if detected == "unknown":
        status = "uncertain"
    elif detected == predicted:
        status = "match"
    else:
        status = "mismatch"

    return detected, status


# ============================================
# 5. BAND ORDERING USING PCA
# ============================================

def order_bands_pca(bands, crop_shape):
    """
    Estimate the main direction from detected band centres.
    If too few bands exist, use the crop's longer axis.

    The order is spatial, not necessarily the resistor's
    electrical reading direction.
    """
    if not bands:
        return [], "unknown"

    points = np.array([
        [
            (b["bbox"][0] + b["bbox"][2]) / 2,
            (b["bbox"][1] + b["bbox"][3]) / 2
        ]
        for b in bands
    ], dtype=np.float64)

    height, width = crop_shape[:2]

    if len(points) >= 2:
        centered = points - points.mean(axis=0)
        _, singular, vt = np.linalg.svd(
            centered,
            full_matrices=False
        )

        if singular[0] > 1e-6:
            direction = vt[0]
        else:
            direction = np.array([1.0, 0.0])
    else:
        direction = np.array(
            [1.0, 0.0] if width >= height
            else [0.0, 1.0]
        )

    # Consistent direction: left-to-right or top-to-bottom
    main_axis = int(np.argmax(np.abs(direction)))

    if direction[main_axis] < 0:
        direction = -direction

    projections = points @ direction
    order = np.argsort(projections)

    ordered = [bands[int(i)] for i in order]

    orientation = (
        "horizontal"
        if abs(direction[0]) >= abs(direction[1])
        else "vertical"
    )

    return ordered, orientation


# ============================================
# 6. RESISTANCE DECODER
# ============================================

DIGITS = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "purple": 7,
    "grey": 8,
    "white": 9
}

MULTIPLIER = {
    **{k: 10 ** v for k, v in DIGITS.items()},
    "gold": 0.1,
    "silver": 0.01
}

TOLERANCE = {
    "brown": 1.0,
    "red": 2.0,
    "green": 0.5,
    "blue": 0.25,
    "purple": 0.1,
    "grey": 0.05,
    "gold": 5.0,
    "silver": 10.0
}


def decode_one_direction(colours):
    n = len(colours)

    if n not in (4, 5):
        return None

    digit_colours = colours[:n - 2]
    multiplier = colours[-2]
    tolerance = colours[-1]

    if any(c not in DIGITS for c in digit_colours):
        return None

    if multiplier not in MULTIPLIER:
        return None

    if tolerance not in TOLERANCE:
        return None

    digits = "".join(
        str(DIGITS[c]) for c in digit_colours
    )

    resistance = int(digits) * MULTIPLIER[multiplier]

    return {
        "ohms": resistance,
        "tolerance_percent": TOLERANCE[tolerance],
        "band_count": n
    }


def decode_resistance(colours):
    """
    Try both possible reading directions.
    Return a result only if there is one unambiguous
    interpretation (or both give the same resistance).
    """
    forward = decode_one_direction(colours)
    backward = decode_one_direction(colours[::-1])

    if forward and not backward:
        return forward, colours, "forward"

    if backward and not forward:
        return backward, colours[::-1], "reverse"

    if forward and backward:
        if (
            forward["ohms"] == backward["ohms"]
            and forward["tolerance_percent"]
            == backward["tolerance_percent"]
        ):
            return forward, colours, "equivalent"

        return None, None, "ambiguous"

    return None, None, "invalid"


def parse_resistor_value(label):
    """
    Examples:
    330ohm, 330Ω, 1k, 1kohm, 1kΩ
    """
    text = label.lower().replace(" ", "")
    text = text.replace("ω", "ohm").replace("Ω", "ohm")
    text = text.replace("ohms", "ohm")

    match = re.search(
        r"(\d+(?:\.\d+)?)(k|m)?(?:ohm)?",
        text
    )

    if not match:
        return None

    number = float(match.group(1))
    unit = match.group(2)

    factor = {
        None: 1,
        "k": 1000,
        "m": 1_000_000
    }[unit]

    return number * factor


def compare_values(predicted_label, decoded):
    if decoded is None:
        return "uncertain"

    predicted = parse_resistor_value(predicted_label)

    if predicted is None:
        return "uncertain"

    actual = decoded["ohms"]

    return (
        "match"
        if np.isclose(predicted, actual, rtol=1e-5)
        else "mismatch"
    )


# ============================================
# 7. LOAD INPUT IMAGE
# ============================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

height, width = image.shape[:2]

annotated = image.copy()


# ============================================
# 8. RESISTOR PARAMETER EXPERIMENTS
# ============================================

comparison_rows = []

print("\n===== RESISTOR PARAMETER COMPARISON =====")

for conf in RESISTOR_CONF_TESTS:
    for iou in RESISTOR_IOU_TESTS:

        result = resistor_model.predict(
            image,
            imgsz=960,
            conf=conf,
            iou=iou,
            device=DEVICE,
            verbose=False
        )[0]

        raw = parse_predictions(result)
        filtered = remove_duplicates(raw)

        comparison_rows.append({
            "confidence": conf,
            "nms_iou": iou,
            "raw_detections": len(raw),
            "after_deduplication": len(filtered)
        })

        print(
            f"conf={conf}, iou={iou} "
            f"raw={len(raw)} filtered={len(filtered)}"
        )

save_csv(
    OUTPUT / "resistor_comparison.csv",
    comparison_rows,
    [
        "confidence", "nms_iou",
        "raw_detections", "after_deduplication"
    ]
)


# ============================================
# 9. FINAL RESISTOR DETECTION
# ============================================

result = resistor_model.predict(
    image,
    conf=RESISTOR_CONF,
    iou=RESISTOR_IOU,
    imgsz=960,
    device=DEVICE,
    verbose=False
)[0]

resistors = remove_duplicates(
    parse_predictions(result)
)

# Stable IDs: left-to-right, then top-to-bottom
resistors.sort(
    key=lambda r: (
        (r["bbox"][1] + r["bbox"][3]) / 2,
        (r["bbox"][0] + r["bbox"][2]) / 2
    )
)

all_results = []
band_comparison = []


# ============================================
# 10. PROCESS EACH RESISTOR
# ============================================

for resistor_id, resistor in enumerate(resistors, 1):

    x1, y1, x2, y2 = resistor["bbox"]

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        continue

    # Expand box slightly
    pad_x = int((x2-x1) * 0.06)
    pad_y = int((y2-y1) * 0.06)

    cx1 = max(0, x1-pad_x)
    cy1 = max(0, y1-pad_y)
    cx2 = min(width, x2+pad_x)
    cy2 = min(height, y2+pad_y)

    crop = image[cy1:cy2, cx1:cx2].copy()

    if crop.size == 0:
        continue

    cv2.imwrite(
        str(DEBUG / f"R{resistor_id}_input.jpg"),
        crop
    )

    print(f"\n===== RESISTOR {resistor_id} =====")
    print("YOLO value:", resistor["label"])

    resolution_results = {}

    # Compare two band resolutions
    for size in RESOLUTION_TESTS:
        br = band_model.predict(
            crop,
            imgsz=size,
            conf=BAND_CONF,
            iou=BAND_IOU,
            device=DEVICE,
            verbose=False
        )[0]

        detected = parse_predictions(
            br,
            colour_mode=True
        )

        resolution_results[size] = detected

        counts = Counter(
            b["label"] for b in detected
        )

        band_comparison.append({
            "resistor_id": resistor_id,
            "resolution": size,
            "total_bands": len(detected),
            "colour_counts": json.dumps(
                dict(counts),
                ensure_ascii=False
            )
        })

        cv2.imwrite(
            str(DEBUG / f"R{resistor_id}_{size}.jpg"),
            br.plot()
        )

        print(size, "bands:", len(detected))
        print("Colours:", dict(counts))

    # Use configured resolution for final output
    bands = resolution_results[FINAL_BAND_SIZE]

    # Remove near-identical band detections
    bands = remove_duplicates(
        bands,
        threshold=0.75
    )

    # Sort along resistor axis
    ordered_bands, orientation = order_bands_pca(
        bands,
        crop.shape
    )

    colours = [
        b["label"]
        for b in ordered_bands
    ]

    # HSV colour verification
    hsv_checks = []

    for b in ordered_bands:
        bx1, by1, bx2, by2 = b["bbox"]

        patch = crop[
            max(0, by1):min(crop.shape[0], by2),
            max(0, bx1):min(crop.shape[1], bx2)
        ]

        hsv_colour, status = hsv_colour_check(
            patch,
            b["label"]
        )

        b["hsv_colour"] = hsv_colour
        b["hsv_status"] = status

        hsv_checks.append(status)

    # Decode resistor colour code
    decoded, reading_order, decode_status = (
        decode_resistance(colours)
    )

    consistency = compare_values(
        resistor["label"],
        decoded
    )

    colour_counts = Counter(colours)

    # Draw resistor box
    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 200, 0),
        2
    )

    label = (
        f"R{resistor_id} "
        f"{resistor['label']} "
        f"({len(ordered_bands)} bands)"
    )

    cv2.putText(
        annotated,
        label,
        (x1, max(18, y1-8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 170, 0),
        1,
        cv2.LINE_AA
    )

    # Draw individual bands
    for b in ordered_bands:
        bx1, by1, bx2, by2 = b["bbox"]

        gx1 = cx1 + bx1
        gy1 = cy1 + by1
        gx2 = cx1 + bx2
        gy2 = cy1 + by2

        # Orange for HSV mismatch, magenta otherwise
        colour = (
            (0, 140, 255)
            if b["hsv_status"] == "mismatch"
            else (255, 0, 255)
        )

        cv2.rectangle(
            annotated,
            (gx1, gy1),
            (gx2, gy2),
            colour,
            1
        )

        cv2.putText(
            annotated,
            b["label"],
            (gx1, max(12, gy1-3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            colour,
            1
        )

    item = {
        "resistor_id": resistor_id,
        "predicted_value": resistor["label"],
        "resistor_confidence": resistor["confidence"],
        "bbox": resistor["bbox"],
        "band_count": len(ordered_bands),
        "colours_spatial_order": colours,
        "colour_counts": dict(colour_counts),
        "orientation": orientation,
        "bands": ordered_bands,
        "hsv_checks": hsv_checks,
        "decoded_resistance": decoded,
        "reading_order": reading_order,
        "decode_status": decode_status,
        "value_consistency": consistency
    }

    all_results.append(item)

    print("Ordered colours:", colours)
    print("Orientation:", orientation)
    print("HSV checks:", hsv_checks)
    print("Decoded:", decoded)
    print("Value consistency:", consistency)


# ============================================
# 11. EXPORT COMPARISON
# ============================================

save_csv(
    OUTPUT / "band_comparison.csv",
    band_comparison,
    [
        "resistor_id", "resolution",
        "total_bands", "colour_counts"
    ]
)


# ============================================
# 12. FINAL SUMMARY
# ============================================

total_bands = sum(
    item["band_count"]
    for item in all_results
)

value_counts = Counter(
    item["predicted_value"]
    for item in all_results
)

colour_totals = Counter()

for item in all_results:
    colour_totals.update(item["colour_counts"])

summary = {
    "image": IMAGE_PATH.name,
    "total_resistors": len(all_results),
    "total_bands": total_bands,
    "resistor_value_counts": dict(value_counts),
    "colour_totals": dict(colour_totals),
    "resistors": all_results
}

with open(
    OUTPUT / "results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

csv_rows = []

for item in all_results:
    decoded = item["decoded_resistance"]

    csv_rows.append({
        "id": item["resistor_id"],
        "yolo_value": item["predicted_value"],
        "band_count": item["band_count"],
        "colours": ",".join(
            item["colours_spatial_order"]
        ),
        "decoded_ohms": (
            decoded["ohms"] if decoded else ""
        ),
        "tolerance_percent": (
            decoded["tolerance_percent"]
            if decoded else ""
        ),
        "decode_status": item["decode_status"],
        "consistency": item["value_consistency"],
        "hsv_mismatches": item["hsv_checks"].count(
            "mismatch"
        )
    })

save_csv(
    OUTPUT / "per_resistor.csv",
    csv_rows,
    [
        "id", "yolo_value", "band_count",
        "colours", "decoded_ohms",
        "tolerance_percent", "decode_status",
        "consistency", "hsv_mismatches"
    ]
)

cv2.imwrite(
    str(OUTPUT / "final_detection.jpg"),
    annotated
)

print("\n========== FINAL SUMMARY ==========")
print("Resistors:", len(all_results))
print("Total bands:", total_bands)
print("Resistor values:", dict(value_counts))
print("Colour counts:", dict(colour_totals))
print("Output:", OUTPUT)
