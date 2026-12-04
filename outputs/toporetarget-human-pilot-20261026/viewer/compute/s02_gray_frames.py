"""Grey (packet-loss) exposures of one camera (development switch S02_GRAY_SKIP=1, default off).

After a lost packet the HEVC decoder outputs a flat grey picture until the next keyframe, slowly gaining detail as
partial updates arrive (normal-7 cam1 exposures 128-154: mean 127, std 5 -> 20; normal frames std ~60). Such
exposures carry no image evidence: SAM 2 must not take them into its memory, and the measurement / guard skip them.
Until 01 delivers a per-camera unusable-frame flag (reason packet_loss_until_keyframe), 02 detects them itself:

  grey = |mean - 128| <= mean_tol and std < max(std_floor, std_frac x median std of the camera)

  grey_flags(paths) -> np.ndarray bool per path (missing file = grey)
"""
import cv2
import numpy as np

CONFIG = dict(mean_tol=3., std_floor=8., std_frac=.4)


EYE_KEYS = ('left', 'right')        # 01 imageQuality camera names: left = eye 0, right = eye 1


def delivery_unusable(manifest, n):
    """(2, n) bool from the 01 delivery's imageQuality.unusableFrames (schema ego-01-image-quality-v1), or None when
    the delivery carries no imageQuality (then the grey detector is the fallback)."""
    q = (manifest or {}).get('imageQuality')
    if not isinstance(q, dict) or not isinstance(q.get('unusableFrames'), dict):
        return None
    out = np.zeros((2, n), bool)
    for e, key in enumerate(EYE_KEYS):
        for r in q['unusableFrames'].get(key) or []:
            if 0 <= int(r['index']) < n:
                out[e, int(r['index'])] = True
    return out


def unusable(manifest, paths_per_eye):
    """(flags (2, n), source): the 01 field first, else the grey detector on the images."""
    n = len(paths_per_eye[0])
    f = delivery_unusable(manifest, n)
    if f is not None:
        return f, '01 imageQuality'
    return np.stack([grey_flags(paths_per_eye[e]) for e in (0, 1)]), 'grey detector (no 01 imageQuality)'


def stats(path):
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None:
        return None
    return float(img.mean()), float(img.std())


def grey_flags(paths):
    st = [stats(p) for p in paths]
    sds = [s[1] for s in st if s is not None]
    thr = max(CONFIG['std_floor'], CONFIG['std_frac'] * float(np.median(sds))) if sds else CONFIG['std_floor']
    return np.array([s is None or (abs(s[0] - 128.) <= CONFIG['mean_tol'] and s[1] < thr) for s in st], bool)
