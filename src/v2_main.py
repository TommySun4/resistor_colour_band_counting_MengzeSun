"""Run from project root: python -m src.v2_main --image data/images/test.jpg"""
import argparse
import csv
import json
from pathlib import Path
import time
import cv2
import torch
from .v2_pipeline import V2Pipeline
from .visualization import save_annotated,save_chart

ROOT=Path(__file__).resolve().parent.parent


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def transform(image,name):
    if name=='original':return image.copy()
    if name=='flip_horizontal':return cv2.flip(image,1)
    if name=='rotate_90':return cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE)
    if name=='bright':return cv2.convertScaleAbs(image,alpha=1.0,beta=30)
    if name=='dark':return cv2.convertScaleAbs(image,alpha=.75,beta=0)
    raise ValueError(name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,default=ROOT/'data/images/test.jpg')
    p.add_argument('--resistor-model',type=Path,default=ROOT/'models/resistor_best.pt')
    p.add_argument('--band-model',type=Path,default=ROOT/'models/colour_band_best.pt')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/v2')
    p.add_argument('--device',default=None)
    p.add_argument('--resistor-conf',type=float,default=.35)
    p.add_argument('--resistor-iou',type=float,default=.4)
    p.add_argument('--band-conf',type=float,default=.10)
    p.add_argument('--band-iou',type=float,default=.35)
    p.add_argument('--final-size',type=int,choices=[640,960,1280],default=960)
    p.add_argument('--no-rotation',action='store_true')
    p.add_argument('--robustness',action='store_true')
    p.add_argument('--ground-truth',type=Path,help='Optional counts JSON for count/value metrics')
    p.add_argument('--resistor-yaml',type=Path,help='Optional YOLO dataset YAML for resistor mAP')
    p.add_argument('--band-yaml',type=Path,help='Optional YOLO dataset YAML for band mAP')
    args=p.parse_args()
    args.device=args.device or ('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    for path in (args.resistor_model,args.band_model,args.image):
        if not path.is_file():p.error(f'Missing file: {path}')
    args.output.mkdir(parents=True,exist_ok=True)
    image=cv2.imread(str(args.image))
    if image is None:p.error('Image could not be decoded')
    pipe=V2Pipeline(args.resistor_model,args.band_model,args.device,
        resistor_conf=args.resistor_conf,resistor_iou=args.resistor_iou,
        band_conf=args.band_conf,band_iou=args.band_iou,
        rotate=not args.no_rotation,debug_dir=args.output/'debug_crops')
    print('Device:',args.device)
    sweep=pipe.resistor_sweep(image)
    write_csv(args.output/'resistor_parameter_sweep.csv',sweep,
              ['conf','iou','raw','deduped','time_ms'])
    result,comparison=pipe.run(image,final_size=args.final_size)
    write_csv(args.output/'band_resolution_comparison.csv',comparison,
              ['resistor_id','size','raw_bands','filtered_bands','time_ms','colour_counts'])
    save_annotated(image,result,args.output/'final_detection.jpg')
    save_chart(result['colour_counts'],args.output/'colour_counts.png')
    (args.output/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[]
    for r in result['resistors']:
        decoded=r['decoded']['decoded']
        rows.append({'id':r['id'],'value':r['value_class'],'value_confidence':r['value_confidence'],
                     'band_count':r['band_count'],'colours':','.join(b['colour'] for b in r['bands']),
                     'colour_mismatches':sum(b['colour_audit']['status']=='mismatch' for b in r['bands']),
                     'angle':r['axis_angle_degrees'],
                     'decoded_ohms':decoded['ohms'] if decoded else '',
                     'decode_status':r['decoded']['status'],'value_agreement':r['value_agreement']})
    write_csv(args.output/'per_resistor.csv',rows,list(rows[0]) if rows else
              ['id','value','value_confidence','band_count','colours','colour_mismatches','angle','decoded_ohms','decode_status','value_agreement'])
    if args.robustness:
        robustness=[]
        for case in ('original','flip_horizontal','rotate_90','bright','dark'):
            im=transform(image,case)
            # Do not overwrite original debug crop folder
            pipe.debug_dir=args.output/'robustness'/case
            pipe.debug_dir.mkdir(parents=True,exist_ok=True)
            t=time.perf_counter()
            r,_=pipe.run(im,band_sizes=(args.final_size,),final_size=args.final_size)
            save_annotated(im,r,pipe.debug_dir/'result.jpg')
            robustness.append({'transform':case,'resistors':r['total_resistors'],
                'bands':r['total_bands'],'time_ms':round((time.perf_counter()-t)*1000,2),
                'delta_resistors':r['total_resistors']-result['total_resistors'],
                'delta_bands':r['total_bands']-result['total_bands']})
        write_csv(args.output/'robustness.csv',robustness,list(robustness[0]))
        pipe.debug_dir=args.output/'debug_crops'
    if args.ground_truth:
        from .v2_metrics import count_metrics
        truth=json.loads(args.ground_truth.read_text(encoding='utf-8'))
        metrics=count_metrics(result,truth)
        (args.output/'ground_truth_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
        print('Ground truth metrics:',metrics)
    for title,model,yaml in (('resistor',pipe.resistors,args.resistor_yaml),('band',pipe.bands,args.band_yaml)):
        if yaml:
            # mAP requires a genuine annotated validation/test set; never infer it from counts.
            metrics=model.model.val(data=str(yaml),split='test',device=args.device,plots=True,
                                    project=str(args.output),name=f'{title}_test_metrics',exist_ok=True)
            measured={'mAP50':float(metrics.box.map50),'mAP50_95':float(metrics.box.map),
                      'precision':float(metrics.box.mp),'recall':float(metrics.box.mr)}
            (args.output/f'{title}_map.json').write_text(json.dumps(measured,indent=2),encoding='utf-8')
            print(title,measured)
    print(json.dumps({'resistors':result['total_resistors'],'bands':result['total_bands'],
          'colour_counts':result['colour_counts'],'timing_ms':result['timing_ms']},indent=2))
    print('Results:',args.output.resolve())

if __name__=='__main__':main()
