import cv2
import numpy as np

# HSV classification with special handling for low-saturation black/white/grey
# and gold/silver. These are heuristic thresholds, tune to your camera.
def classify_bgr(pixels):
    arr = np.asarray(pixels, dtype=np.uint8).reshape(-1, 1, 3)
    if len(arr) == 0:
        return 'unknown'
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = np.median(hsv, axis=0)
    if v < 58:
        return 'black'
    if s < 38:
        if v > 190:
            return 'white'
        if v > 115:
            return 'silver'  # ambiguous: grey vs silver under diffuse light
        return 'grey'
    if 9 <= h <= 29 and s < 125 and v > 85:
        return 'gold'  # can be confused with brown/yellow
    if h < 8 or h >= 174:
        return 'red'
    if h < 17:
        return 'brown' if v < 155 else 'orange'
    if h < 24:
        return 'orange'
    if h < 36:
        return 'yellow'
    if h < 85:
        return 'green'
    if h < 132:
        return 'blue'
    if h < 174:
        return 'violet'
    return 'unknown'
