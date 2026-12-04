"""V2 inference: YOLO detection + inspectable classical vision refinements.

All CV colour checks are audits; they never silently rewrite YOLO class labels.
This module does not claim segmentation or calculate accuracy without ground truth.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import math
import time
import cv2
import numpy as np

from .model_adapters import YoloDetector
from .resistance_decoder import decode_both_directions, parse_value


def norm_colour(s):
    s = str(s).lower().strip().replace(' ', '')
    return {'violet': 'purple', 'gray': 'grey', 'golden': 'gold'}.get(s, s)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    a1 = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    a2 = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(a1+a2-inter) if a1+a2-inter else 0.


def dedup(detections, overlap=0.78):
    """Cross-class dedup only at very high IoU. Distinct overlapping resistors remain."""
    kept = []
    for d in sorted(detections, key=lambda z:z['confidence'], reverse=True):
        if not any(iou(d['bbox'], k['bbox']) >= overlap for k in kept):
            kept.append(d)
    return kept


def crop_padded(image, bbox, pad=0.05):
    h, w = image.shape[:2]
    x1,y1,x2,y2 = bbox
    px,py = round((x2-x1)*pad),round((y2-y1)*pad)
    x1,y1 = max(0,x1-px),max(0,y1-py)
    x2,y2 = min(w,x2+px),min(h,y2+py)
    if x2 <= x1 or y2 <= y1:
        return None,(0,0)
    return image[y1:y2,x1:x2].copy(),(x1,y1)


def estimate_axis(crop):
    """Classical image processing: PCA on resistor-body candidate pixels.

    Use chroma/saturation in central crop, suppress overly white background and
    constrain to central component. Fallback is bounding-box aspect axis.
    Returns axial angle in degrees, measured from +x towards +y.
    """
    h,w = crop.shape[:2]
    fallback = 0. if w>=h else 90.
    if min(h,w)<12:
        return fallback,'bbox_fallback'
    lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    saturation = hsv[:,:,1]
    l = lab[:,:,0]
    mask = np.uint8(((saturation>35)&(l<245)))*255
    # Keep pixels near the centre, reducing far-away wires or neighbouring resistors
    yy,xx = np.indices((h,w))
    major_horizontal = w>=h
    if major_horizontal:
        mask[(yy < .18*h)|(yy > .82*h)] = 0
    else:
        mask[(xx < .18*w)|(xx > .82*w)] = 0
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    coords = np.column_stack(np.where(mask>0))[:,::-1].astype(np.float64)
    if len(coords)<30:
        return fallback,'bbox_fallback'
    centered = coords-coords.mean(axis=0)
    _,s,vt = np.linalg.svd(centered,full_matrices=False)
    if len(s)<2 or s[0]<1.8*s[1]:
        return fallback,'bbox_fallback'
    axis=vt[0]
    angle=math.degrees(math.atan2(axis[1],axis[0]))
    angle=((angle+90)%180)-90
    return angle,'pca_candidate_pixels'


def rotate_expand(img, angle):
    """Rotate to horizontal axis, expand canvas and return forward + inverse matrices."""
    h,w=img.shape[:2]
    center=(w/2,h/2)
    matrix=cv2.getRotationMatrix2D(center,angle,1.)
    cosine,sine=abs(matrix[0,0]),abs(matrix[0,1])
    nw=int(math.ceil(h*sine+w*cosine))
    nh=int(math.ceil(h*cosine+w*sine))
    matrix[0,2]+=(nw/2)-center[0]
    matrix[1,2]+=(nh/2)-center[1]
    rotated=cv2.warpAffine(img,matrix,(nw,nh),flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    inverse=cv2.invertAffineTransform(matrix)
    return rotated,matrix,inverse


def unrotate_box(box,inverse,offset,image_shape):
    """Map rectangle in rotated crop to an enclosing rectangle in original image."""
    x1,y1,x2,y2=box
    corners=np.array([[x1,y1,1],[x2,y1,1],[x2,y2,1],[x1,y2,1]],dtype=np.float64)
    points=corners@inverse.T
    points[:,0]+=offset[0]; points[:,1]+=offset[1]
    h,w=image_shape[:2]
    left,top=np.floor(points.min(axis=0)).astype(int)
    right,bottom=np.ceil(points.max(axis=0)).astype(int)
    return [int(np.clip(left,0,w)),int(np.clip(top,0,h)),
            int(np.clip(right,0,w)),int(np.clip(bottom,0,h))]


def lab_hsv_audit(patch,predicted):
    """Use both Lab and HSV; return evidence, no automatic colour substitution.

    Colour thresholds are intentionally conservative; camera calibration is needed.
    """
    if patch is None or patch.size==0:
        return {'cv_colour':'unknown','status':'uncertain'}
    h,w=patch.shape[:2]
    patch=patch[max(0,int(h*.2)):max(1,int(h*.8)),
                max(0,int(w*.2)):max(1,int(w*.8))]
    if patch.size==0:
        return {'cv_colour':'unknown','status':'uncertain'}
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(patch,cv2.COLOR_BGR2LAB)
    H,S,V=np.median(hsv.reshape(-1,3),axis=0)
    L,A,B=np.median(lab.reshape(-1,3),axis=0)
    pred=norm_colour(predicted)
    colour='unknown'
    if V<55: colour='black'
    elif S<38:
        colour='white' if L>210 else ('black' if L<65 else 'grey')
    elif H<6 or H>=175: colour='red'
    elif H<14: colour='brown' if V<155 else 'orange'
    elif H<23: colour='orange'
    elif H<36: colour='yellow'
    elif H<86: colour='green'
    elif H<135: colour='blue'
    elif H<175: colour='purple'
    if pred in {'gold','silver'}:
        status='uncertain'  # metallic bands cannot be calibrated by simple thresholds
    else:
        status='uncertain' if colour=='unknown' else ('match' if colour==pred else 'mismatch')
    return {'cv_colour':colour,'status':status,
            'median_hsv':[round(float(v),1) for v in (H,S,V)],
            'median_lab':[round(float(v),1) for v in (L,A,B)]}


def geometry_filter(bands,crop_shape):
    """Filter obvious non-band shapes after rotating resistor approximately horizontal.

    Conservative geometry checks: tolerate wide bands but reject background-scale boxes.
    """
    h,w=crop_shape[:2]
    kept=[]
    for d in bands:
        x1,y1,x2,y2=d['bbox']; bw=x2-x1; bh=y2-y1
        if bw<=1 or bh<=1: continue
        if bw>.52*w or bh>.94*h: continue
        cx=(x1+x2)/2.; cy=(y1+y2)/2.
        if not (.06*w<=cx<=.94*w): continue
        if not (.06*h<=cy<=.94*h): continue
        kept.append(d)
    return kept


def compare_value_class(label, decoded):
    direct=parse_value(label)
    if direct is None or decoded['decoded'] is None: return 'uncertain'
    computed=decoded['decoded']['ohms']
    return 'match' if math.isclose(direct,computed,rel_tol=.001,abs_tol=.01) else 'mismatch'


class V2Pipeline:
    def __init__(self,resistor_weights,band_weights,device='cpu',resistor_size=960,
                 resistor_conf=.35,resistor_iou=.4,band_conf=.10,band_iou=.35,
                 pad=.05,rotate=True,debug_dir=None):
        self.resistors=YoloDetector(resistor_weights,device)
        self.bands=YoloDetector(band_weights,device)
        self.device=device; self.resistor_size=resistor_size
        self.rc=resistor_conf;self.ri=resistor_iou;self.bc=band_conf;self.bi=band_iou
        self.pad=pad;self.rotate=rotate
        self.debug_dir=Path(debug_dir) if debug_dir else None
        if self.debug_dir:self.debug_dir.mkdir(parents=True,exist_ok=True)

    def timed_detect(self,model,image,**kwargs):
        start=time.perf_counter()
        prediction=model.detect(image,**kwargs)
        return prediction,round((time.perf_counter()-start)*1000,2)

    def resistor_sweep(self,image):
        rows=[]
        for conf in (.2,.35,.5):
            for iou_thr in (.3,.45,.6):
                ds,elapsed=self.timed_detect(self.resistors,image,conf=conf,
                                              iou=iou_thr,imgsz=self.resistor_size)
                filtered=dedup(ds)
                rows.append({'conf':conf,'iou':iou_thr,'raw':len(ds),
                             'deduped':len(filtered),'time_ms':elapsed})
        return rows

    def run(self,image,band_sizes=(640,960,1280),final_size=960):
        if final_size not in band_sizes:
            raise ValueError('final_size must be included in band_sizes')
        t0=time.perf_counter()
        resistors,t_res=self.timed_detect(self.resistors,image,conf=self.rc,
                       iou=self.ri,imgsz=self.resistor_size)
        resistors=dedup(resistors)
        resistors.sort(key=lambda x:((x['bbox'][1]+x['bbox'][3])/2,
                                     (x['bbox'][0]+x['bbox'][2])/2))
        records=[]; comparison=[]
        h,w=image.shape[:2]
        for idx,r in enumerate(resistors,1):
            crop,offset=crop_padded(image,r['bbox'],self.pad)
            if crop is None: continue
            angle,source=estimate_axis(crop)
            if self.rotate:
                # rotate by estimated axis angle: OpenCV positive angles rotate visually CCW
                # and cancel a positive downward image-axis tilt
                working,_,inverse=rotate_expand(crop,angle)
            else:
                working=crop
                inverse=np.array([[1,0,0],[0,1,0]],dtype=np.float64)
            if self.debug_dir:
                cv2.imwrite(str(self.debug_dir/f'R{idx:02d}_raw.jpg'),crop)
                cv2.imwrite(str(self.debug_dir/f'R{idx:02d}_aligned.jpg'),working)
            by_size={}
            for size in band_sizes:
                bs,elapsed=self.timed_detect(self.bands,working,conf=self.bc,
                                              iou=self.bi,imgsz=size)
                clean=dedup(geometry_filter(bs,working.shape),overlap=.72)
                by_size[size]=clean
                comparison.append({'resistor_id':idx,'size':size,'raw_bands':len(bs),
                                   'filtered_bands':len(clean),'time_ms':elapsed,
                                   'colour_counts':json.dumps(dict(Counter(norm_colour(b['class_name']) for b in clean)))})
                if self.debug_dir:
                    canvas=working.copy()
                    for b in clean:
                        a,c,d,e=b['bbox']; cv2.rectangle(canvas,(a,c),(d,e),(255,0,255),2)
                        cv2.putText(canvas,b['class_name'],(a,max(12,c-3)),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,0,255),1)
                    cv2.imwrite(str(self.debug_dir/f'R{idx:02d}_{size}.jpg'),canvas)
            selected=by_size[final_size]
            # after rotation, use x-axis to get spatial order; no inference of reading direction
            selected=sorted(selected,key=lambda b:(b['bbox'][0]+b['bbox'][2])/2)
            bands=[]
            for b in selected:
                bx1,by1,bx2,by2=b['bbox']
                patch=working[max(0,by1):min(working.shape[0],by2),
                              max(0,bx1):min(working.shape[1],bx2)]
                colour=norm_colour(b['class_name'])
                bands.append({'colour':colour,'confidence':round(b['confidence'],4),
                              'bbox':unrotate_box(b['bbox'],inverse,offset,image.shape),
                              'bbox_aligned':b['bbox'],
                              'colour_audit':lab_hsv_audit(patch,colour)})
            decoded=decode_both_directions([b['colour'] for b in bands],r['class_name'])
            records.append({'id':idx,'bbox':r['bbox'],'value_class':r['class_name'],
                            'value_confidence':round(r['confidence'],4),
                            'axis_angle_degrees':round(angle,2),'axis_source':source,
                            'rotated':self.rotate,'band_count':len(bands),'bands':bands,
                            'colour_counts':dict(Counter(b['colour'] for b in bands)),
                            'decoded':decoded,'value_agreement':compare_value_class(r['class_name'],decoded)})
        counts=Counter();values=Counter()
        for r in records:
            counts.update(r['colour_counts']);values[r['value_class']]+=1
        return {'total_resistors':len(records),'total_bands':sum(r['band_count'] for r in records),
                'value_counts':dict(values),'colour_counts':dict(counts),'resistors':records,
                'timing_ms':{'resistor_detection':t_res,'total':round((time.perf_counter()-t0)*1000,2)}},comparison
