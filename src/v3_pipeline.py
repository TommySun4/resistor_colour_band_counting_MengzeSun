"""V3: preserve V1 as baseline, add conservative and opt-in candidate recovery.

No inference-time trick can guarantee improved accuracy without annotated test data.
CV audits never silently rewrite network labels; resistance decoding is independent.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import math
import time

import cv2
import numpy as np

from .model_adapters import YoloDetector
from .overlap_fix import dedup_resistor_boxes, dedup_band_boxes
from .resistance_decoder import decode_both_directions, parse_value
from .v2_pipeline import estimate_axis, rotate_expand, unrotate_box, lab_hsv_audit

VALID_COLOURS = {
    'black', 'brown', 'red', 'orange', 'yellow', 'green', 'blue',
    'purple', 'grey', 'white', 'gold', 'silver',
}


def normalise_colour(value):
    name = str(value).lower().strip().replace(' ', '')
    return {'gray': 'grey', 'violet': 'purple', 'golden': 'gold'}.get(name, name)


def bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    den = area_a + area_b - inter
    return float(inter / den) if den > 0 else 0.


def bbox_center(b):
    return ((b[0]+b[2])/2., (b[1]+b[3])/2.)


def conservative_dedup(detections, iou_threshold=.93, centre_fraction=.12):
    """Remove only virtually identical boxes (same object, sometimes different classes).

    A high IoU threshold preserves nearby and intersecting real resistors.
    """
    chosen = []
    for det in sorted(detections, key=lambda z: z['confidence'], reverse=True):
        duplicate = False
        p = bbox_center(det['bbox'])
        for kept in chosen:
            q = bbox_center(kept['bbox'])
            b = kept['bbox']
            diagonal = math.hypot(b[2]-b[0], b[3]-b[1])
            if bbox_iou(det['bbox'], b) >= iou_threshold and math.dist(p, q) < centre_fraction * max(1., diagonal):
                duplicate = True
                break
        if not duplicate:
            chosen.append(det)
    return chosen


def padded_crop(image, box, pad=.08):
    h, w = image.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in box]
    px = round((x2-x1)*pad)
    py = round((y2-y1)*pad)
    x1,y1 = max(0,x1-px),max(0,y1-py)
    x2,y2 = min(w,x2+px),min(h,y2+py)
    return (image[y1:y2,x1:x2].copy(), (x1,y1)) if x2>x1 and y2>y1 else (None, (0,0))


def plausible_rotation(crop, min_angle=12., max_angle=66.):
    angle, source = estimate_axis(crop)
    # V2 rotated even on a weak fallback. V3 only tries a real PCA proposal.
    return (source == 'pca_candidate_pixels' and min_angle <= abs(angle) <= max_angle), angle, source


def point_in_box(point, box, margin=0.):
    x, y = point
    x1,y1,x2,y2 = box
    wx,wy = (x2-x1)*margin, (y2-y1)*margin
    return x1-wx <= x <= x2+wx and y1-wy <= y <= y2+wy


def band_quality(bands):
    """Candidate-selection heuristic, not accuracy or confidence calibration.

    Prefer a complete 4/5-band observation but do not blindly prefer more boxes.
    """
    n = len(bands)
    if n == 0:
        return -2.0
    mean_conf = sum(b['confidence'] for b in bands) / n
    count_bonus = 1.15 if n in (4,5) else -0.12 * abs(n-4)
    excessive_penalty = .48 * max(0, n-6)
    # Penalize a strong tendency to stack many boxes on top of one another.
    close_pairs = 0
    for i in range(n):
        for j in range(i+1, n):
            if bbox_iou(bands[i]['bbox'], bands[j]['bbox']) > .55:
                close_pairs += 1
    return round(1.4 * mean_conf + count_bonus - excessive_penalty - .8*close_pairs, 4)


def order_bands(bands):
    """Spatial order by PCA on band centres; electrical direction remains uncertain."""
    if len(bands) <= 1:
        return list(bands)
    pts = np.array([bbox_center(b['bbox']) for b in bands], dtype=np.float64)
    centred = pts - pts.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        return sorted(bands, key=lambda d: bbox_center(d['bbox'])[0])
    axis = vt[0]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    indexes = np.argsort(centred @ axis)
    return [bands[int(i)] for i in indexes]


def assign_global_bands(resistors, bands, margin=0.):
    """Allocate each global band to just one resistor by normalized centre distance.

    Global predictions are candidates only; imperfect resistor boxes remain a limitation.
    """
    owned = {i: [] for i in range(len(resistors))}
    for band in bands:
        c = bbox_center(band['bbox'])
        alternatives = []
        for i, r in enumerate(resistors):
            box = r['bbox']
            if not point_in_box(c, box, margin=margin):
                continue
            cx,cy = bbox_center(box)
            width = max(1., box[2]-box[0])
            height = max(1., box[3]-box[1])
            d = ((c[0]-cx)/width)**2 + ((c[1]-cy)/height)**2
            alternatives.append((d, i))
        if alternatives:
            best_i = min(alternatives)[1]
            owned[best_i].append(band)
    return owned


def to_original_band(det, offset, image_shape, inverse=None):
    """Map a crop/rotated-crop detection back to the full-resolution image."""
    if inverse is None:
        x1,y1,x2,y2 = det['bbox']
        box = [x1+offset[0], y1+offset[1], x2+offset[0], y2+offset[1]]
    else:
        box = unrotate_box(det['bbox'], inverse, offset, image_shape)
    return {**det, 'bbox': box}


def compare_value(class_name, decode):
    model_ohms = parse_value(class_name)
    reading = decode['decoded']
    if model_ohms is None or reading is None:
        return 'uncertain'
    return 'match' if math.isclose(float(reading['ohms']), model_ohms, rel_tol=.001, abs_tol=.01) else 'mismatch'


@dataclass
class V3Options:
    resistor_conf: float = .25
    resistor_iou: float = .45
    resistor_size: int = 960
    band_conf: float = .30
    band_iou: float = .45
    band_size: int = 960
    padding: float = .08
    mode: str = 'adaptive'  # baseline / adaptive / compare
    rotation: str = 'auto'  # off / auto
    include_global: bool = True
    dedup_resistors: bool = True
    strict_assignment: bool = True
    overlap_fix: bool = True
    resistor_agnostic_nms: bool = True
    switch_margin: float = .70  # require clear heuristic improvement
    debug_dir: str | None = None


class V3Pipeline:
    def __init__(self, resistor_weights=None, band_weights=None, device='cpu', options=None,
                 resistor_detector=None, band_detector=None):
        self.options = options or V3Options()
        self.resistors = resistor_detector or YoloDetector(resistor_weights, device,
                                     agnostic_nms=self.options.resistor_agnostic_nms)
        self.bands = band_detector or YoloDetector(band_weights, device)
        self.debug_dir = Path(self.options.debug_dir) if self.options.debug_dir else None
        if self.debug_dir:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.timing_rows = []

    def detect(self, detector, image, conf, imgsz, iou):
        t0=time.perf_counter()
        pred=detector.detect(image, conf=conf, imgsz=imgsz, iou=iou)
        elapsed=(time.perf_counter()-t0)*1000.
        return pred,elapsed

    def clean_bands(self, raw, original_box=None, box_margin=0., dedup=True):
        selected=[]
        for d in raw:
            label=normalise_colour(d['class_name'])
            if label not in VALID_COLOURS:
                continue
            if original_box is not None and not point_in_box(bbox_center(d['bbox']),original_box,margin=box_margin):
                continue
            x1,y1,x2,y2=d['bbox']
            if x2<=x1 or y2<=y1:
                continue
            selected.append({'bbox': [int(x) for x in d['bbox']],
                             'class_name': label, 'confidence': float(d['confidence'])})
        return (dedup_band_boxes(selected) if self.options.overlap_fix else conservative_dedup(selected, .92)) if dedup else selected

    def draw_debug(self, image, bands, path, title=''):
        if not self.debug_dir:
            return
        canvas=image.copy()
        for d in bands:
            x1,y1,x2,y2 = [int(v) for v in d['bbox']]
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(255,0,255),1)
            cv2.putText(canvas,f"{d.get('class_name','?')} {d['confidence']:.2f}",
                        (x1,max(13,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,0,255),1)
        if title:
            cv2.putText(canvas,title,(6,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,115,0),1)
        cv2.imwrite(str(path),canvas)

    def run(self, image, compare_sizes=False):
        opts=self.options
        self.timing_rows=[]
        begin=time.perf_counter()
        raw_resistors,resistor_ms=self.detect(self.resistors,image,opts.resistor_conf,opts.resistor_size,opts.resistor_iou)
        resistor_list = (dedup_resistor_boxes(raw_resistors) if opts.overlap_fix else conservative_dedup(raw_resistors)) if opts.dedup_resistors else list(raw_resistors)
        if self.debug_dir:
            self.draw_debug(image, raw_resistors, self.debug_dir/'resistors_before_overlap.jpg', 'Resistor detections: before')
            self.draw_debug(image, resistor_list, self.debug_dir/'resistors_after_overlap.jpg', 'Resistor detections: after')
        resistor_list = sorted(resistor_list,key=lambda r: (bbox_center(r['bbox'])[1],bbox_center(r['bbox'])[0]))
        width=image.shape[1]; height=image.shape[0]
        raw_global=[]; global_by_resistor={}
        if opts.include_global and opts.mode != 'baseline':
            glob,ms=self.detect(self.bands,image,opts.band_conf,opts.band_size,opts.band_iou)
            raw_global=self.clean_bands(glob)
            global_by_resistor=assign_global_bands(resistor_list,raw_global)
            self.timing_rows.append({'step':'global_bands','time_ms':round(ms,2)})
            if self.debug_dir:
                self.draw_debug(image,raw_global,self.debug_dir/'global_colour_bands.jpg','Global detections')
        result=[]; comparisons=[]; diagnostics=[]
        for idx, resistor in enumerate(resistor_list,1):
            core=resistor['bbox']
            crop,offset=padded_crop(image,core,opts.padding)
            if crop is None:
                continue
            if self.debug_dir:
                cv2.imwrite(str(self.debug_dir/f'R{idx:02d}_raw.jpg'),crop)
            candidates=[]
            # The previous working V1 path is ALWAYS evaluated first.
            def run_candidate(name, work, size, inverse=None):
                raw,ms=self.detect(self.bands,work,opts.band_conf,size,opts.band_iou)
                local=self.clean_bands(raw, dedup=opts.mode!='baseline')
                if self.debug_dir:
                    self.draw_debug(work,local,self.debug_dir/f'R{idx:02d}_{name}.jpg',name)
                mapped=[to_original_band(b,offset,image.shape,inverse) for b in local]
                if opts.strict_assignment:
                    # Same association as V1: only accept centres in the original core.
                    mapped=self.clean_bands(mapped,original_box=core,dedup=opts.mode!='baseline')
                score=band_quality(mapped)
                candidates.append({'name':name,'bands':mapped,'score':score,'ms':ms,'raw_count':len(raw)})
                diagnostics.append({'resistor_id':idx,'candidate':name,'size':size,'raw_bands':len(raw),
                                    'assigned_bands':len(mapped),'score':score,'time_ms':round(ms,2)})
            run_candidate('crop_original',crop,opts.band_size)
            if compare_sizes:
                for size in (640,960,1280):
                    if size != opts.band_size:
                        run_candidate(f'crop_{size}',crop,size)
            # Rotation is only a candidate. Never overwrite the unrotated crop.
            if opts.mode != 'baseline' and opts.rotation=='auto':
                accept,angle,source=plausible_rotation(crop)
                if accept:
                    aligned,_,inverse=rotate_expand(crop,angle)
                    if self.debug_dir:
                        cv2.imwrite(str(self.debug_dir/f'R{idx:02d}_rotated_{angle:+.1f}.jpg'),aligned)
                    run_candidate('crop_rotated',aligned,opts.band_size,inverse=inverse)
            if opts.mode != 'baseline' and opts.include_global:
                owned=global_by_resistor.get(idx-1,[])
                score=band_quality(owned)
                candidates.append({'name':'global','bands':owned,'score':score,'ms':0.,'raw_count':len(owned)})
                diagnostics.append({'resistor_id':idx,'candidate':'global','size':opts.band_size,
                                    'raw_bands':len(owned),'assigned_bands':len(owned),'score':score,'time_ms':0.})
            chosen=candidates[0]
            if opts.mode=='adaptive':
                # Only try auto-variants if there is a substantial scoring advantage;
                # this deliberately prefers the V1 path on ties and small differences.
                challenger=max(candidates[1:],key=lambda c:c['score'],default=None)
                if (challenger and len(challenger['bands']) >= 2
                        and challenger['score'] >= chosen['score']+opts.switch_margin):
                    chosen=challenger
            bands_before_overlap = chosen['bands']
            bands_cleaned = (dedup_band_boxes(bands_before_overlap, resistor_box=core)
                             if opts.overlap_fix else bands_before_overlap)
            if self.debug_dir:
                self.draw_debug(image,bands_before_overlap,self.debug_dir/f'R{idx:02d}_bands_before_overlap.jpg', 'Before overlap fix')
                self.draw_debug(image,bands_cleaned,self.debug_dir/f'R{idx:02d}_bands_after_overlap.jpg', 'After overlap fix')
            bands=order_bands(bands_cleaned)
            out_bands=[]
            for b in bands:
                x1,y1,x2,y2=b['bbox']
                x1,y1,x2,y2=max(0,x1),max(0,y1),min(width,x2),min(height,y2)
                patch=image[y1:y2,x1:x2]
                audit=lab_hsv_audit(patch,b['class_name'])
                out_bands.append({'colour':b['class_name'],'confidence':round(b['confidence'],4),
                                  'bbox':[x1,y1,x2,y2],'colour_audit':audit})
            decoded=decode_both_directions([b['colour'] for b in out_bands],resistor['class_name'])
            record={'id':len(result)+1,'bbox':core,'value_class':resistor['class_name'],
                    'value_confidence':round(resistor['confidence'],4),
                    'band_count':len(out_bands),'bands':out_bands,
                    'colour_counts':dict(Counter(b['colour'] for b in out_bands)),
                    'decoded':decoded,'value_agrees':None if compare_value(resistor['class_name'],decoded)=='uncertain'
                        else compare_value(resistor['class_name'],decoded)=='match',
                    'value_consistency':compare_value(resistor['class_name'],decoded),
                    'selected_method':chosen['name'],
                    'baseline_band_count':len(candidates[0]['bands']),
                    'overlap_bands_before':len(bands_before_overlap),
                    'overlap_bands_after':len(bands_cleaned),
                    'candidate_scores':{c['name']:c['score'] for c in candidates},
                    'warnings':([] if chosen['name']=='crop_original' else
                                ['Alternative selected by heuristic score; verify against ground truth'])}
            result.append(record)
            for d in diagnostics:
                if d['resistor_id']==idx:
                    d['selected']=d['candidate']==chosen['name']
            comparisons.append({'resistor_id':idx,'value_class':resistor['class_name'],
                                'selected':chosen['name'],'baseline_bands':len(candidates[0]['bands']),
                                'final_bands':len(out_bands),'score':chosen['score']})
        colours=Counter();values=Counter()
        for item in result:
            colours.update(item['colour_counts']);values[item['value_class']]+=1
        summary={'total_resistors':len(result),'total_bands':sum(r['band_count'] for r in result),
                 'value_counts':dict(values),'colour_counts':dict(colours),'resistors':result,
                 'timing_ms':{'resistors':round(resistor_ms,2),'total':round((time.perf_counter()-begin)*1000,2)},
                 'algorithm':'v3.1','mode':opts.mode,
                 'overlap_diagnostics':{'resistor_boxes_raw':len(raw_resistors),
                                        'resistor_boxes_kept':len(resistor_list),
                                        'overlap_fix_enabled':opts.overlap_fix,
                                        'resistor_class_agnostic_nms':opts.resistor_agnostic_nms},'note':'No accuracy is claimed without manually annotated ground truth'}
        return summary,comparisons,diagnostics
