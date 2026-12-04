"""Class-aware geometry utilities for deduplicating YOLO detections.

These are conservative, inference-time postprocessing heuristics. They do not
create ground truth, fix wrong classes, or guarantee correct counts.
"""
from __future__ import annotations
from math import hypot
import numpy as np


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def overlap_stats(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    aa, ab = area(a), area(b)
    union = aa + ab - inter
    return (inter / union if union else 0.,
            inter / min(aa, ab) if min(aa, ab) else 0.,
            min(aa, ab) / max(aa, ab) if max(aa, ab) else 0.)


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def dedup_resistor_boxes(detections, iou_threshold=0.72, containment_threshold=0.90):
    """Suppress same-resistor duplicates, including moderately different boxes.

    For containment, require similar scale AND close centres so that intersecting
    physical resistors are less likely to be merged. Regardless of class, keep
    highest confidence hypothesis for virtually same spatial detection.
    """
    kept = []
    for d in sorted(detections, key=lambda x: float(x['confidence']), reverse=True):
        b = d['bbox']
        duplicate = False
        for old in kept:
            k = old['bbox']
            iou, contain, ratio = overlap_stats(b, k)
            dx, dy = centre(b), centre(k)
            dist = hypot(dx[0] - dy[0], dx[1] - dy[1])
            # Compare to smaller box scale; prevent merging spatially separate objects.
            scale = max(1., min(hypot(b[2] - b[0], b[3] - b[1]),
                                 hypot(k[2] - k[0], k[3] - k[1])))
            if (iou >= iou_threshold and dist <= 0.28 * scale) or (
                contain >= containment_threshold and ratio >= 0.40 and dist <= 0.28 * scale
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


def primary_band_axis(detections, resistor_box=None):
    """Infer band-reading axis from a line of centres, else from resistor box."""
    if len(detections) >= 3:
        pts = np.asarray([centre(d['bbox']) for d in detections], dtype=float)
        centered = pts - pts.mean(axis=0)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        if len(singular) > 1 and singular[0] > 1.65 * singular[1]:
            return vt[0]
    if resistor_box is not None:
        w = resistor_box[2] - resistor_box[0]
        h = resistor_box[3] - resistor_box[1]
        return np.asarray([1., 0.] if w >= h else [0., 1.])
    return np.asarray([1., 0.])


def dedup_band_boxes(detections, resistor_box=None, iou_threshold=0.62):
    """Remove nearly identical predictions on the SAME band, preserve neighbours.

    Only suppress when the two predicted bands overlap strongly and have nearby
    centres along the resistor's length. Different colours may be duplicates.
    """
    axis = primary_band_axis(detections, resistor_box)
    axis = axis / max(1e-9, float(np.linalg.norm(axis)))
    kept = []
    for d in sorted(detections, key=lambda x: float(x['confidence']), reverse=True):
        b = d['bbox']
        p = np.asarray(centre(b), dtype=float)
        duplicate = False
        for old in kept:
            k = old['bbox']
            iou, containment, ratio = overlap_stats(b, k)
            q = np.asarray(centre(k), dtype=float)
            # band thickness along the longitudinal axis
            pb = abs(axis[0]) * (b[2] - b[0]) + abs(axis[1]) * (b[3] - b[1])
            pk = abs(axis[0]) * (k[2] - k[0]) + abs(axis[1]) * (k[3] - k[1])
            axial_gap = abs(float((p - q) @ axis))
            # Avoid discarding adjacent physical bands, especially when boxes touch.
            same_axial_place = axial_gap <= 0.35 * max(1., min(pb, pk))
            if same_axial_place and (
                iou >= iou_threshold or
                (containment >= 0.92 and ratio >= 0.50)
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept
