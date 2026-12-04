"""Evaluate final V3 results.json files against independent CSV annotations."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read_csv(path, fields):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(fields) <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected columns {', '.join(fields)}")
        rows = list(reader)
        if any(None in row or any(row[field] is None for field in fields) for row in rows):
            raise ValueError(f"{path}: malformed row")
        return [{field: row[field].strip() for field in fields} for row in rows]


def unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if not all(key) or key in result:
            raise ValueError(f"Blank or duplicate ID: {key}")
        result[key] = row
    return result


def box(values):
    x1, y1, x2, y2 = map(float, values)
    if not (all(map(math.isfinite, (x1, y1, x2, y2))) and 0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError(f"Invalid full-image xyxy box: {values}")
    return x1, y1, x2, y2


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def match(truth, pred, threshold):
    """Maximum-cardinality, class-blind matching with IoU-ordered adjacency."""
    candidates = {}
    for g, target in enumerate(truth):
        edges = [(iou(target["box"], item["box"]), p) for p, item in enumerate(pred)]
        candidates[g] = [p for overlap, p in sorted(edges, key=lambda e: (-e[0], e[1]))
                         if overlap >= threshold]
    owners = {}

    def assign(g, visited):
        for p in candidates[g]:
            if p in visited:
                continue
            visited.add(p)
            if p not in owners or assign(owners[p], visited):
                owners[p] = g
                return True
        return False

    for g in sorted(candidates, key=lambda g: (len(candidates[g]), g)):
        assign(g, set())
    return {g: p for p, g in owners.items()}


def resistance(value):
    label = str(value).strip().lower().removesuffix("ω").strip()
    suffix = label.endswith("k")
    try:
        number = float(label[:-1] if suffix else label) * (1000 if suffix else 1)
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def colour(label):
    label = label.strip().lower()
    if not label:
        raise ValueError("Colour cannot be blank")
    return {"gray": "grey", "violet": "purple"}.get(label, label)


def load_predictions(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    resistors = []
    seen = set()
    for row in data["resistors"]:
        key = str(row["id"])
        if not key or key in seen:
            raise ValueError(f"{path}: duplicate resistor ID {key}")
        seen.add(key)
        bands = [{"id": str(i), "box": box(b["bbox"]), "label": colour(b["colour"]),
                  "score": confidence(b["confidence"])}
                 for i, b in enumerate(row["bands"], 1)]
        if row["band_count"] != len(bands):
            raise ValueError(f"{path}: inconsistent band count for resistor {key}")
        decoded = row["decoded"]["decoded"] or {}
        resistors.append({"id": key, "box": box(row["bbox"]), "bands": bands,
                          "label": resistance(row["value_class"]),
                          "score": confidence(row["value_confidence"]),
                          "decoded": resistance(decoded.get("ohms"))})
    if data["total_resistors"] != len(resistors) or data["total_bands"] != sum(
            len(r["bands"]) for r in resistors):
        raise ValueError(f"{path}: inconsistent image totals")
    return resistors, data.get("timing_ms", {}).get("total")


def confidence(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"Invalid confidence: {value}")
    return value


def detection(groups, class_aware):
    """101-point interpolated AP on the supplied final, thresholded predictions."""
    classes = {obj["label"] if class_aware else "resistor"
               for _, truth, _ in groups for obj in truth}
    pred_classes = {obj["label"] if class_aware else "resistor"
                    for _, _, pred in groups for obj in pred}
    thresholds = [i / 100 for i in range(50, 100, 5)]
    per_class = []
    for label in sorted(classes | pred_classes, key=str):
        truth_by_image = {
            image: [obj for obj in truth if not class_aware or obj["label"] == label]
            for image, truth, _ in groups
        }
        ranked = sorted(((image, obj) for image, _, pred in groups for obj in pred
                         if not class_aware or obj["label"] == label),
                        key=lambda item: -item[1]["score"])
        n_truth = sum(map(len, truth_by_image.values()))
        aps = []
        for threshold in thresholds:
            used = defaultdict(set)
            tp = 0
            curve = []
            for rank, (image, obj) in enumerate(ranked, 1):
                available = [(iou(obj["box"], target["box"]), i)
                             for i, target in enumerate(truth_by_image[image])
                             if i not in used[image]]
                overlap, index = max(available, default=(0, -1))
                if overlap >= threshold:
                    used[image].add(index)
                    tp += 1
                if n_truth:
                    curve.append((tp / n_truth, tp / rank))
            if threshold == 0.5:
                tp50 = tp
            if n_truth:
                aps.append(mean(max((p for r, p in curve if r >= level / 100), default=0)
                                for level in range(101)))
        per_class.append({"class": label, "gt": n_truth, "pred": len(ranked), "tp50": tp50,
                          "AP50": aps[0] if aps else None,
                          "AP50_95": mean(aps) if aps else None})
    tp = sum(row["tp50"] for row in per_class)
    gt = sum(row["gt"] for row in per_class)
    pred = sum(row["pred"] for row in per_class)
    scored = [row for row in per_class if row["gt"]]
    return {"images": len(groups), "precision50_micro": ratio(tp, pred),
            "recall50_micro": ratio(tp, gt),
            "mAP50": mean(row["AP50"] for row in scored) if scored else None,
            "mAP50_95": mean(row["AP50_95"] for row in scored) if scored else None,
            "per_class": per_class}


def ratio(n, d):
    return {"numerator": n, "denominator": d, "value": n / d if d else None}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(gt_dir, manifest, output, resistor_iou, band_iou, optional_detection):
    coords = ["x1", "y1", "x2", "y2"]
    flags = ["resistor_boxes_complete", "bands_complete", "resistance_complete"]
    images = unique(read_csv(gt_dir / "images.csv", ["image_id", "resistor_count", *flags]), ["image_id"])
    resistor_rows = unique(read_csv(gt_dir / "resistors.csv", ["image_id", "resistor_id", *coords, "ohms"]),
                           ["image_id", "resistor_id"])
    band_rows = unique(read_csv(gt_dir / "bands.csv", ["image_id", "resistor_id", "band_id", *coords, "colour"]),
                       ["image_id", "resistor_id", "band_id"])
    paths = unique(read_csv(manifest, ["image_id", "results_json"]), ["image_id"])
    if not images or images.keys() != paths.keys():
        raise ValueError("Use the same non-empty image ID set in images.csv and predictions.csv")
    resolved = [(manifest.parent / row["results_json"]).resolve() for row in paths.values()]
    if len(set(resolved)) != len(resolved) or any(not row["results_json"] for row in paths.values()):
        raise ValueError("Each image needs its own results.json path")

    ground_truth = defaultdict(list)
    parents = {}
    for key, row in resistor_rows.items():
        if key[:1] not in images:
            raise ValueError(f"Unknown GT image: {key}")
        ohms = resistance(row["ohms"])
        if row["ohms"] and ohms is None:
            raise ValueError(f"Invalid GT resistance: {key}")
        obj = {"id": key[1], "box": box(row[c] for c in coords), "label": ohms, "bands": []}
        parents[key] = obj
        ground_truth[key[0]].append(obj)
    for key, row in band_rows.items():
        if key[:2] not in parents:
            raise ValueError(f"Unknown band parent: {key}")
        parents[key[:2]]["bands"].append({"id": key[2], "box": box(row[c] for c in coords),
                                        "label": colour(row["colour"])})

    counts = Counter()
    image_details, resistor_details, band_details = [], [], []
    resistor_detection, band_detection = [], []
    for (image,), row in sorted(images.items()):
        if any(row[f] not in {"0", "1"} for f in flags):
            raise ValueError(f"{image}: completeness flags must be 0 or 1")
        has_boxes, has_bands, has_values = [row[f] == "1" for f in flags]
        n_truth = int(row["resistor_count"])
        truth = ground_truth[image]
        if (n_truth < 0 or (has_boxes and len(truth) != n_truth)
                or (not has_boxes and (truth or has_bands or has_values))
                or (has_bands and any(not obj["bands"] for obj in truth))
                or (not has_bands and any(obj["bands"] for obj in truth))
                or (has_values and any(obj["label"] is None for obj in truth))):
            raise ValueError(f"{image}: incomplete or inconsistent GT annotation")
        pred_path = manifest.parent / paths[image,]["results_json"]
        pred, elapsed = load_predictions(pred_path)
        error = abs(n_truth - len(pred))
        counts.update(images=1, count_exact=int(error == 0), count_error=error)
        pairs = match(truth, pred, resistor_iou) if has_boxes else {}
        image_details.append(dict(image_id=image, gt_resistors=n_truth, pred_resistors=len(pred),
                                  abs_error=error, matched_resistors=len(pairs) if has_boxes else None,
                                  pipeline_ms=elapsed))
        if has_boxes:
            counts.update(gt_boxes=len(truth), matched_boxes=len(pairs))
            resistor_detection.append((image, truth, pred))
        if has_bands:
            flat_truth = [band for obj in truth for band in obj["bands"]]
            flat_pred = [band for obj in pred for band in obj["bands"]]
            band_detection.append((image, flat_truth, flat_pred))
            counts.update(gt_bands=len(flat_truth), pred_bands=len(flat_pred))
        for g, target in enumerate(truth):
            item = pred[pairs[g]] if g in pairs else None
            actual = target["label"]
            model = item["label"] if item else None
            decoded = item["decoded"] if item else None
            if has_values:
                counts.update(value_gt=1, value_matched=int(item is not None),
                              model_correct=int(model == actual), decode_correct=int(decoded == actual),
                              decode_present=int(decoded is not None))
            gt_band = target["bands"]
            pred_band = item["bands"] if item else []
            band_error = None
            if has_bands:
                error = abs(len(gt_band) - len(pred_band))
                counts.update(band_gt_resistors=1, band_error_all=error)
                if item:
                    band_error = error
                    counts.update(band_matched_resistors=1, band_error=error)
                band_pairs = match(gt_band, pred_band, band_iou)
                for j, band in enumerate(gt_band):
                    other = pred_band[band_pairs[j]] if j in band_pairs else None
                    if other:
                        counts.update(band_pairs=1, colour_correct=int(band["label"] == other["label"]))
                    band_details.append(dict(image_id=image, gt_resistor=target["id"],
                                             pred_resistor=item["id"] if item else None, gt_band=band["id"],
                                             pred_band=other["id"] if other else None, gt_colour=band["label"],
                                             pred_colour=other["label"] if other else None,
                                             iou=iou(band["box"], other["box"]) if other else None))
                for j, other in enumerate(pred_band):
                    if j not in band_pairs.values():
                        band_details.append(dict(image_id=image, gt_resistor=target["id"],
                                                 pred_resistor=item["id"], pred_band=other["id"],
                                                 pred_colour=other["label"]))
            resistor_details.append(dict(image_id=image, gt_id=target["id"], pred_id=item["id"] if item else None,
                                         iou=iou(target["box"], item["box"]) if item else None,
                                         gt_bands=len(gt_band) if has_bands else None,
                                         pred_bands=len(pred_band) if has_bands and item else None,
                                         matched_band_abs_error=band_error,
                                         gt_ohms=actual if has_values else None,
                                         model_ohms=model, decoded_ohms=decoded))
        if has_boxes:
            for p, item in enumerate(pred):
                if p not in pairs.values():
                    resistor_details.append(dict(image_id=image, pred_id=item["id"],
                                                 pred_bands=len(item["bands"]) if has_bands else None,
                                                 model_ohms=item["label"], decoded_ohms=item["decoded"]))
                    if has_bands:
                        for band in item["bands"]:
                            band_details.append(dict(image_id=image, pred_resistor=item["id"],
                                                     pred_band=band["id"], pred_colour=band["label"]))

    metrics = {
        "resistor_count_exact_accuracy": ("count_exact", "images"),
        "resistor_count_MAE": ("count_error", "images"),
        "resistor_match_coverage": ("matched_boxes", "gt_boxes"),
        "band_count_MAE_matched_resistors": ("band_error", "band_matched_resistors"),
        "band_count_MAE_missing_resistor_as_zero": ("band_error_all", "band_gt_resistors"),
        "colour_accuracy_matched_bands": ("colour_correct", "band_pairs"),
        "band_match_coverage_GT": ("band_pairs", "gt_bands"),
        "band_match_fraction_predictions": ("band_pairs", "pred_bands"),
        "correctly_localized_and_coloured_GT": ("colour_correct", "gt_bands"),
        "model1_resistance_accuracy_matched": ("model_correct", "value_matched"),
        "model1_resistance_accuracy_all_GT": ("model_correct", "value_gt"),
        "decoder_resistance_accuracy_matched": ("decode_correct", "value_matched"),
        "decoder_resistance_accuracy_all_GT": ("decode_correct", "value_gt"),
        "decoder_value_coverage_matched": ("decode_present", "value_matched"),
    }
    summary = {"resistor_association_iou": resistor_iou, "band_association_iou": band_iou,
               "metrics": {key: ratio(counts[n], counts[d]) for key, (n, d) in metrics.items()}}
    if optional_detection:
        summary["detection_final_outputs"] = {
            "resistors_class_agnostic": detection(resistor_detection, False),
            "bands_colour_aware": detection(band_detection, True),
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "per_image.csv", "image_id gt_resistors pred_resistors abs_error matched_resistors pipeline_ms",
              image_details)
    write_csv(output / "per_resistor.csv",
              "image_id gt_id pred_id iou gt_bands pred_bands matched_band_abs_error gt_ohms model_ohms decoded_ohms",
              resistor_details)
    write_csv(output / "per_band.csv",
              "image_id gt_resistor pred_resistor gt_band pred_band gt_colour pred_colour iou", band_details)
    write_csv(output / "metrics.csv", "metric numerator denominator value",
              [dict(metric=key, **values) for key, values in summary["metrics"].items()])
    print(json.dumps(summary["metrics"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resistor-iou", type=float, default=0.30)
    parser.add_argument("--band-iou", type=float, default=0.50)
    parser.add_argument("--detection", action="store_true")
    args = parser.parse_args()
    if not all(0 < value <= 1 for value in (args.resistor_iou, args.band_iou)):
        parser.error("IoU thresholds must be in (0, 1]")
    try:
        evaluate(args.gt, args.predictions, args.output, args.resistor_iou, args.band_iou, args.detection)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"Evaluation error: {exc}\n")


if __name__ == "__main__":
    main()
