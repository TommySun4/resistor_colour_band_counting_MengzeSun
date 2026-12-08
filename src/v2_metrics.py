"""Count and resistance metrics with explicit ground truth.

Counts JSON schema:
{"total_resistors": 2, "total_bands": 8,
 "resistors": [{"id":1,"value_ohms":330,"colour_counts":{"orange":2,"brown":1,"gold":1}},
                {"id":2,"value_ohms":1000,"colour_counts":{"brown":1,"black":1,"red":1,"gold":1}}]}

Per-resistor pairing is only meaningful with stable IDs/manual matching.
"""
from .resistance_decoder import parse_value
from .v2_pipeline import norm_colour

def count_metrics(pred,truth):
    result={}
    if 'total_resistors' in truth:
        result['resistor_count_absolute_error']=abs(pred['total_resistors']-truth['total_resistors'])
    if 'total_bands' in truth:
        result['band_count_absolute_error']=abs(pred['total_bands']-truth['total_bands'])
    if 'resistors' not in truth:
        return result
    gt={int(x['id']):x for x in truth['resistors']}
    valid_pairs=[(p,gt[p['id']]) for p in pred['resistors'] if p['id'] in gt]
    result['matched_ids']=len(valid_pairs)
    result['warning']='Per-resistor metrics assume IDs are manually aligned to ground truth; not detection mAP.'
    if not valid_pairs:return result
    errors=[]; colour_errors=[]; right=0;total=0
    for p,g in valid_pairs:
        if 'colour_counts' in g:
            gold={norm_colour(k):int(v) for k,v in g['colour_counts'].items()}
            actual=p['colour_counts']
            for c in set(gold)|set(actual):colour_errors.append(abs(gold.get(c,0)-actual.get(c,0)))
            errors.append(abs(p['band_count']-sum(gold.values())))
        if 'value_ohms' in g:
            val=parse_value(p['value_class'])
            if val is not None:
                total+=1;right+=abs(val-float(g['value_ohms']))<.01
    if errors:result['band_count_mae_per_matched_resistor']=sum(errors)/len(errors)
    if colour_errors:result['colour_count_mae_per_colour_resistor']=sum(colour_errors)/len(colour_errors)
    if total:result['resistor_value_class_accuracy']=right/total
    result['note']='Colour classification accuracy per matched band requires individual GT boxes/identities; use YOLO validation mAP or matched band annotations.'
    return result
