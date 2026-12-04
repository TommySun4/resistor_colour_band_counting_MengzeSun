"""Run from root: python -m src.v3_main --image data/images/test.jpg"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import torch

from .v3_pipeline import V3Pipeline, V3Options
from .visualization import save_annotated, save_chart

ROOT=Path(__file__).resolve().parent.parent


def save_csv(path, rows, columns):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description='Conservative V3 two-model resistor pipeline')
    p.add_argument('--image',type=Path,default=ROOT/'data/images/test.jpg')
    p.add_argument('--resistor-model',type=Path,default=ROOT/'models/resistor_best.pt')
    p.add_argument('--band-model',type=Path,default=ROOT/'models/colour_band_best.pt')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/v3')
    p.add_argument('--device',default=None)
    p.add_argument('--mode',choices=['baseline','adaptive','compare'],default='adaptive')
    p.add_argument('--rotation',choices=['off','auto'],default='auto')
    p.add_argument('--no-global',action='store_true',help='Disable full-image colour-band candidate')
    p.add_argument('--no-dedup',action='store_true',help='Keep all resistor detections')
    p.add_argument('--no-overlap-fix', action='store_true', help='Disable V3.1 duplicate suppression')
    p.add_argument('--no-agnostic-nms', action='store_true', help='Disable class-agnostic NMS for resistor model')
    p.add_argument('--no-strict-assignment',action='store_true')
    p.add_argument('--compare-sizes',action='store_true',help='Test crop sizes 640 / 960 / 1280')
    p.add_argument('--compare-v1',action='store_true',help='Also run original V1 on the same image and save comparison')
    p.add_argument('--resistor-conf',type=float,default=.25)
    p.add_argument('--resistor-iou',type=float,default=.45)
    p.add_argument('--resistor-size',type=int,default=960)
    p.add_argument('--band-conf',type=float,default=.10)
    p.add_argument('--band-iou',type=float,default=.45)
    p.add_argument('--band-size',type=int,default=960)
    p.add_argument('--padding',type=float,default=.08)
    p.add_argument('--switch-margin',type=float,default=.70)
    args=p.parse_args()
    for path in (args.image,args.resistor_model,args.band_model):
        if not path.is_file():p.error(f'Missing file: {path}')
    image=cv2.imread(str(args.image))
    if image is None:p.error(f'Unable to decode image: {args.image}')
    args.output.mkdir(parents=True,exist_ok=True)
    device=args.device or ('cuda' if torch.cuda.is_available() else
                           ('mps' if torch.backends.mps.is_available() else 'cpu'))
    opts=V3Options(resistor_conf=args.resistor_conf,resistor_iou=args.resistor_iou,
                   resistor_size=args.resistor_size,band_conf=args.band_conf,
                   band_iou=args.band_iou,band_size=args.band_size,padding=args.padding,
                   mode=args.mode,rotation=args.rotation,
                   include_global=not args.no_global,dedup_resistors=not args.no_dedup,
                   strict_assignment=not args.no_strict_assignment,
                   switch_margin=args.switch_margin,overlap_fix=not args.no_overlap_fix,
                   resistor_agnostic_nms=not args.no_agnostic_nms,debug_dir=str(args.output/'debug_crops'))
    pipeline=V3Pipeline(args.resistor_model,args.band_model,device,opts)
    result,comparison,diagnostics=pipeline.run(image,compare_sizes=args.compare_sizes)
    save_annotated(image,result,args.output/'final_detection.jpg')
    save_chart(result['colour_counts'],args.output/'colour_counts.png')
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(args.output/'candidate_comparison.csv',diagnostics,
             ['resistor_id','candidate','size','raw_bands','assigned_bands','score','time_ms','selected'])
    save_csv(args.output/'method_selection.csv',comparison,
             ['resistor_id','value_class','selected','baseline_bands','final_bands','score'])
    rows=[]
    for r in result['resistors']:
        val=r['decoded']['decoded']
        rows.append({'id':r['id'],'value_class':r['value_class'],'value_confidence':r['value_confidence'],
                     'selected_method':r['selected_method'],'band_count':r['band_count'],
                     'colours':','.join(b['colour'] for b in r['bands']),
                     'decoded_ohms':val['ohms'] if val else '',
                     'tolerance_percent':val['tolerance_percent'] if val else '',
                     'decode_status':r['decoded']['status'],'value_consistency':r['value_consistency'],
                     'HSV_Lab_mismatch_count':sum(b['colour_audit']['status']=='mismatch' for b in r['bands'])})
    save_csv(args.output/'per_resistor.csv',rows,
             ['id','value_class','value_confidence','selected_method','band_count','colours',
              'decoded_ohms','tolerance_percent','decode_status','value_consistency','HSV_Lab_mismatch_count'])
    if args.compare_v1:
        from .pipeline import ResistorPipeline
        old=ResistorPipeline(args.resistor_model,args.band_model,device=device,
                             resistor_conf=args.resistor_conf,band_conf=args.band_conf,
                             imgsz=args.band_size,padding=args.padding)
        old_result=old.run(image)
        save_annotated(image,old_result,args.output/'v1_reference_detection.jpg')
        reference={
            'old_v1': {'resistors':old_result['total_resistors'], 'bands':old_result['total_bands']},
            'new_v3': {'resistors':result['total_resistors'], 'bands':result['total_bands']},
            'caution':'Detection counts are not accuracy; inspect images and ground truth.'
        }
        (args.output/'v1_vs_v3.json').write_text(
            json.dumps(reference,ensure_ascii=False,indent=2),encoding='utf-8'
        )
    print(json.dumps({'mode':args.mode,'resistors':result['total_resistors'],'bands':result['total_bands'],
                      'colour_counts':result['colour_counts'],'time_ms':result['timing_ms']},
                     ensure_ascii=False,indent=2))
    print('Saved to:',args.output.resolve())


if __name__=='__main__':
    main()
