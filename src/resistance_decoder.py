"""Decode 4/5-band resistor codes without inventing ambiguous readings."""
from math import isclose
import re

DIGITS = dict(black=0, brown=1, red=2, orange=3, yellow=4, green=5, blue=6,
              violet=7, purple=7, grey=8, gray=8, white=9)
MULTIPLIER = {**{k: 10.0 ** v for k, v in DIGITS.items()}, 'gold': 0.1, 'silver': 0.01}
TOLERANCE = {'brown': 1, 'red': 2, 'orange': 3, 'yellow': 4, 'green': 0.5,
             'blue': 0.25, 'violet': 0.1, 'purple': 0.1, 'grey': 0.05,
             'gray': 0.05, 'gold': 5, 'silver': 10}

def decode_ordered(colors):
    """Return a decoded value if the given left-to-right order is valid."""
    c = [str(x).lower().strip() for x in colors]
    if len(c) not in (4, 5):
        return None
    n = 2 if len(c) == 4 else 3
    if any(x not in DIGITS for x in c[:n]) or c[n] not in MULTIPLIER or c[n + 1] not in TOLERANCE:
        return None
    digits = int(''.join(str(DIGITS[x]) for x in c[:n]))
    return {'ohms': digits * MULTIPLIER[c[n]], 'tolerance_percent': TOLERANCE[c[n+1]],
            'band_count': len(c), 'reading_order': c}

def parse_value(text):
    """Parse model class labels like 330ohm, 1k, 1kΩ, 4.7kohm. Return ohms or None."""
    s = str(text).strip().lower().replace('ω', 'ohm').replace('Ω', 'ohm').replace(' ', '')
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([kmg]?)(?:ohms?)?', s)
    if not m:
        return None
    return float(m.group(1)) * {'': 1, 'k': 1e3, 'm': 1e6, 'g': 1e9}[m.group(2)]

def decode_both_directions(colors, class_label=None):
    """Report hypotheses; prefer matching YOLO class when unambiguous, otherwise unknown."""
    forward = decode_ordered(colors)
    reverse = decode_ordered(list(reversed(colors)))
    candidates = []
    for c in (forward, reverse):
        if c and not any(c['reading_order'] == prev['reading_order'] for prev in candidates):
            candidates.append(c)
    if not candidates:
        return {'status': 'invalid_or_unsupported', 'decoded': None, 'candidates': []}
    if len(candidates) == 1:
        return {'status': 'decoded', 'decoded': candidates[0], 'candidates': candidates}
    ohms = parse_value(class_label) if class_label is not None else None
    if ohms is not None:
        matches = [c for c in candidates if isclose(c['ohms'], ohms, rel_tol=0.001, abs_tol=0.001)]
        if len(matches) == 1:
            return {'status': 'matched_model_class', 'decoded': matches[0], 'candidates': candidates}
    return {'status': 'ambiguous_direction', 'decoded': None, 'candidates': candidates}
