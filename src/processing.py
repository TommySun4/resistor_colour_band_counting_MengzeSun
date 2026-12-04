"""Classical image-processing helpers for colour verification and band order."""
from collections import Counter
import cv2
import numpy as np
from .color_classifier import classify_bgr

def order_bands(bands):
    """Order detections along estimated band-centre line (PCA), retaining both direction hypotheses."""
    if len(bands) < 2:
        return list(bands)
    pts = np.asarray([[(b['bbox'][0] + b['bbox'][2]) / 2,
                       (b['bbox'][1] + b['bbox'][3]) / 2] for b in bands], dtype=float)
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    # Canonical orientation, not electrical reading direction
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    return [bands[i] for i in np.argsort(centered @ axis)]

def verify_colour_bgr(crop, band_bbox, predicted):
    """Non-destructive OpenCV audit: compare centre patch HSV to model label."""
    h, w = crop.shape[:2]
    x1, y1, x2, y2 = band_bbox
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {'cv_colour': 'unknown', 'agrees': None}
    dx, dy = max(1, int((x2-x1)*0.2)), max(1, int((y2-y1)*0.2))
    patch = crop[y1+dy:max(y1+dy+1,y2-dy), x1+dx:max(x1+dx+1,x2-dx)]
    if patch.size == 0:
        return {'cv_colour': 'unknown', 'agrees': None}
    cv_colour = classify_bgr(patch.reshape(-1, 3))
    aliases = {'violet': 'purple', 'gray': 'grey'}
    a = aliases.get(predicted.lower(), predicted.lower())
    b = aliases.get(cv_colour, cv_colour)
    # Gold/grey/silver are ambiguous by colour alone; don't force an override
    return {'cv_colour': cv_colour, 'agrees': a == b if b != 'unknown' else None}

def count_colours(bands):
    return dict(Counter(b['colour'] for b in bands))
