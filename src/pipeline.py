"""Two-stage resistor detection -> crop -> colour bands -> decoding."""
from collections import Counter
from .model_adapters import YoloDetector
from .processing import order_bands, verify_colour_bgr, count_colours
from .resistance_decoder import decode_both_directions, parse_value

class ResistorPipeline:
    def __init__(self, resistor_weights, band_weights, device='cpu',
                 resistor_conf=0.25, band_conf=0.10, imgsz=960, padding=0.08):
        self.resistors = YoloDetector(resistor_weights, device)
        self.bands = YoloDetector(band_weights, device)
        self.resistor_conf = resistor_conf
        self.band_conf = band_conf
        self.imgsz = imgsz
        self.padding = padding

    def run(self, image):
        height, width = image.shape[:2]
        found = self.resistors.detect(image, conf=self.resistor_conf, imgsz=self.imgsz)
        result = []
        for item in found:
            x1,y1,x2,y2 = item['bbox']
            px, py = round((x2-x1)*self.padding), round((y2-y1)*self.padding)
            cx1,cy1,cx2,cy2 = max(0,x1-px),max(0,y1-py),min(width,x2+px),min(height,y2+py)
            crop = image[cy1:cy2,cx1:cx2]
            if not crop.size:
                continue
            predictions = self.bands.detect(crop, conf=self.band_conf, imgsz=self.imgsz)
            bands = []
            for band in predictions:
                bx1,by1,bx2,by2 = band['bbox']
                # Only assign bands whose centre lies within the unpadded resistor box.
                mx, my = cx1+(bx1+bx2)/2, cy1+(by1+by2)/2
                if not (x1 <= mx <= x2 and y1 <= my <= y2):
                    continue
                colour = band['class_name'].strip().lower()
                audit = verify_colour_bgr(crop, band['bbox'], colour)
                bands.append({'colour': colour, 'confidence': round(band['confidence'], 4),
                              'bbox': [cx1+bx1,cy1+by1,cx1+bx2,cy1+by2],
                              **audit})
            bands = order_bands(bands)
            colours = [b['colour'] for b in bands]
            decoded = decode_both_directions(colours, item['class_name'])
            direct_value = parse_value(item['class_name'])
            consistent = None
            if decoded['decoded'] is not None and direct_value is not None:
                consistent = abs(decoded['decoded']['ohms']-direct_value) <= max(0.01, direct_value*0.001)
            result.append({'id': len(result)+1, 'bbox': item['bbox'],
                           'value_class': item['class_name'], 'value_confidence': round(item['confidence'],4),
                           'band_count': len(bands), 'bands': bands, 'colour_counts': count_colours(bands),
                           'decoded': decoded, 'value_agrees': consistent})
        counts = Counter(); values = Counter()
        for r in result:
            counts.update(r['colour_counts']); values[r['value_class']] += 1
        return {'total_resistors': len(result), 'total_bands': sum(r['band_count'] for r in result),
                'value_counts': dict(values), 'colour_counts': dict(counts), 'resistors': result}
