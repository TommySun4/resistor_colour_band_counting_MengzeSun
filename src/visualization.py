"""Draw model predictions and export a summary chart."""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save_annotated(image, result, output):
    canvas = image.copy()
    for r in result['resistors']:
        x1,y1,x2,y2 = r['bbox']
        cv2.rectangle(canvas, (x1,y1),(x2,y2),(0,200,0),2)
        label = f"R{r['id']} {r['value_class']} ({r['band_count']} bands)"
        cv2.putText(canvas,label,(x1,max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,180,0),2,cv2.LINE_AA)
        for band in r['bands']:
            a,b,c,d = band['bbox']
            cv2.rectangle(canvas,(a,b),(c,d),(255,0,255),2)
            cv2.putText(canvas,band['colour'],(a,max(14,b-3)),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,0,255),1,cv2.LINE_AA)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),canvas):
        raise RuntimeError(f'Could not save {output}')

def save_chart(counts, output):
    fig, ax = plt.subplots(figsize=(9, 4))
    names = sorted(counts)
    if names:
        ax.bar(names,[counts[n] for n in names]); ax.tick_params(axis='x',rotation=30)
    ax.set_ylabel('Detected colour bands'); ax.set_title('Colour band counts (model predictions)')
    fig.tight_layout(); Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160); plt.close(fig)
