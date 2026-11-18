"""
Part 1: unpack COCO-style ground truth (ARCADE coronary angiography format)
Part 2: filter-based stenosis candidate detector (Hessian/Frangi vesselness
        + width-profile along the centerline), evaluated against Part 1.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.draw import polygon as draw_polygon

# ----------------------------------------------------------------------------
# PART 1 - ground truth loader
# ----------------------------------------------------------------------------
class CocoGT:
    """Indexes a COCO json: file_name -> list of annotations."""
    def __init__(self, json_path):
        d = json.load(open(json_path))
        self.cats = {c["id"]: c["name"] for c in d["categories"]}
        self.images = {im["id"]: im for im in d["images"]}
        self.by_file = {im["file_name"]: im["id"] for im in d["images"]}
        self.anns = defaultdict(list)
        for a in d["annotations"]:
            self.anns[a["image_id"]].append(a)

    def get(self, file_name, category_id=None):
        iid = self.by_file[file_name]
        out = self.anns.get(iid, [])
        return [a for a in out if category_id in (None, a["category_id"])]

    def mask(self, file_name, category_id=None):
        """Binary mask built from the polygon 'segmentation' field."""
        im = self.images[self.by_file[file_name]]
        m = np.zeros((im["height"], im["width"]), np.uint8)
        for a in self.get(file_name, category_id):
            for poly in a["segmentation"]:          # flat [x1,y1,x2,y2,...]
                p = np.asarray(poly).reshape(-1, 2)
                rr, cc = draw_polygon(p[:, 1], p[:, 0], m.shape)
                m[rr, cc] = 1
        return m

    def boxes(self, file_name, category_id=None):
        """bbox is [x, y, w, h] -> return [x1, y1, x2, y2]."""
        return [(a["bbox"][0], a["bbox"][1],
                 a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3])
                for a in self.get(file_name, category_id)]

STENOSIS = 26    # category id in train/val/test.json
                 # test_1.json holds artery-segment labels (1..25) instead

# ----------------------------------------------------------------------------
# PART 2 - filters
# ----------------------------------------------------------------------------
def vesselness(img, sigmas=(1.5, 2, 3, 4), beta=0.5, c=None):
    """
    Multiscale Frangi vesselness. Vessels are DARK ridges on bright background:
    convolve with Gaussian 2nd-derivative kernels (Hessian), then use the
    eigenvalues: one large positive (across the vessel), one ~0 (along it).
    Returns (vesselness, best_sigma_per_pixel).
    """
    img = img.astype(np.float32) / 255.0
    best = np.zeros_like(img); best_s = np.zeros_like(img)
    for s in sigmas:
        Hrr = ndi.gaussian_filter(img, s, order=(2, 0)) * s**2   # scale-normalised
        Hcc = ndi.gaussian_filter(img, s, order=(0, 2)) * s**2
        Hrc = ndi.gaussian_filter(img, s, order=(1, 1)) * s**2
        tmp = np.sqrt(((Hrr - Hcc) / 2) ** 2 + Hrc**2)
        l1 = (Hrr + Hcc) / 2 + tmp
        l2 = (Hrr + Hcc) / 2 - tmp
        swap = np.abs(l1) < np.abs(l2)               # |l1| >= |l2|
        l1, l2 = np.where(swap, l2, l1), np.where(swap, l1, l2)
        Rb = np.abs(l2) / (np.abs(l1) + 1e-8)        # blob-ness
        S = np.sqrt(l1**2 + l2**2)                   # structure strength
        cc = c if c else S.max() / 2 + 1e-8
        v = np.exp(-Rb**2 / (2 * beta**2)) * (1 - np.exp(-S**2 / (2 * cc**2)))
        v[l1 < 0] = 0                                # keep dark ridges only
        upd = v > best
        best[upd] = v[upd]; best_s[upd] = s
    return best / (best.max() + 1e-8), best_s

def vessel_mask(vness, thr=0.08, min_size=150):
    m = vness > thr
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= min_size)[0])
    return keep

def width_map(mask):
    """Local vessel diameter at each skeleton pixel (distance transform x2)."""
    dist = ndi.distance_transform_edt(mask)
    sk = skeletonize(mask)
    return sk, dist * 2 * sk

def stenosis_candidates(img, win=15, drop=0.55, min_w=3.0, thr=0.08):
    """
    Flag skeleton pixels where the width is much smaller than the *local
    reference* width (median of the widest part of a surrounding window).
    Convolution view: window = box filter / rank filter over the width map.
    """
    vn, _ = vesselness(img)
    m = vessel_mask(vn, thr)
    sk, w = width_map(m)
    wsm = ndi.uniform_filter(w, 3) * sk                          # smooth ridge widths
    # reference = high-percentile width in a neighbourhood (proximal vessel)
    ref = ndi.maximum_filter(wsm, size=2*win + 1)   # widest nearby lumen (sparse skeleton -> use max, not percentile)
    ratio = np.where(sk & (ref > min_w), wsm / (ref + 1e-8), 1.0)
    cand = sk & (ratio < drop) & (wsm > 0)
    cand = ndi.binary_dilation(cand, iterations=6)
    lab, n = ndi.label(cand)
    boxes = []
    for sl in ndi.find_objects(lab):
        y, x = sl
        boxes.append((x.start, y.start, x.stop, y.stop))
    return boxes, vn, m, sk, ratio

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = ix * iy
    U = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I
    return I / U if U else 0

def evaluate(gt, img_dir, names, **kw):
    tp = fp = fn = 0
    for f in names:
        img = cv2.imread(str(Path(img_dir) / f), 0)
        if img is None: continue
        pred = stenosis_candidates(img, **kw)[0]
        g = gt.boxes(f, STENOSIS)
        hit = set()
        for p in pred:
            # "hit" if the prediction centre falls in a GT box (lenient, as GT boxes are large)
            cx, cy = (p[0]+p[2])/2, (p[1]+p[3])/2
            j = next((k for k, b in enumerate(g) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]), None)
            if j is None: fp += 1
            else: hit.add(j); tp += 1
        fn += len(g) - len(hit)
    prec = tp / max(tp + fp, 1); rec = (len(g) and 0) or 0
    return tp, fp, fn