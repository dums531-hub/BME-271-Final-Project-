"""
Angiogram pipeline: sharpen -> segment (U-Net, or ground-truth polygons for testing)
-> per-segment stenosis estimate from the vessel width profile.

    # test on images using the polygons in a COCO json as the segmentation
    python angio_pipeline.py --mode gt --json val.json --img-dir arcade/syntax/val 1.png 2.png 3.png

    # real use: segmentation from your trained U-Net (needs train_unet.py next to this file)
    python angio_pipeline.py --mode model --ckpt best_unet.pt 1.png 2.png

IMPORTANT: if you use --mode model, train the U-Net on SHARPENED images too. In
train_unet.py add `from angio_pipeline import sharpen` and, in SegDS.__getitem__,
right after `img = cv2.imread(...)`, add `img = sharpen(img)`.

Stenosis method (research prototype, NOT clinically validated):
  1. skeletonize each segment mask -> ordered centerline
  2. at each centerline point, sample the image perpendicular to the vessel and
     measure the lumen width as the full width at half maximum of the dark dip
  3. reference diameter = straight line between the healthy-looking proximal and
     distal ends of the segment; %DS = 1 - (narrowest width / reference at that point)
Widths are in pixels; percent stenosis is a ratio so it needs no calibration.
"""
import argparse, csv, json, re
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, label, map_coordinates, median_filter
from skimage.morphology import skeletonize



SKIP = {"stenosis"}
MIN_PIXELS = 30
ORDER = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "9a", "10", "10a", "11", "12", "12a", "12b",
         "13", "14", "14a", "14b", "15", "16", "16a", "16b", "16c"]
# SYNTAX segment -> vessel (standard scheme; check against your dataset's documentation)
VESSEL = {"1": "RCA prox", "2": "RCA mid", "3": "RCA distal", "4": "PDA (RCA)", "5": "Left main",
          "6": "LAD prox", "7": "LAD mid", "8": "LAD apical", "9": "D1", "9a": "D1 branch",
          "10": "D2", "10a": "D2 branch", "11": "LCx prox", "12": "Intermediate", "12a": "OM1",
          "12b": "OM2", "13": "LCx distal", "14": "Left posterolat.", "14a": "Left posterolat. a",
          "14b": "Left posterolat. b", "15": "PDA (LCx)", "16": "RCA posterolat.",
          "16a": "RCA posterolat. a", "16b": "RCA posterolat. b", "16c": "RCA posterolat. c"}


# ------------------------------------------------------------------ sharpening
def sharpen(gray, clip=2.0, amount=1.0, sigma=2.0):
    """CLAHE (local contrast) followed by an unsharp mask. uint8 in, uint8 out."""
    g = np.clip(gray, 0, 255).astype(np.uint8)
    g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(g)
    blur = cv2.GaussianBlur(g, (0, 0), sigma)
    return cv2.addWeighted(g, 1 + amount, blur, -amount, 0)


# ------------------------------------------------------------------ segmentation
def json_key(path):
    """File name as it appears in the json (drops an upload prefix like '1795307109972_')."""
    return re.sub(r"^\d{10,}_", "", Path(path).name)


def load_coco(json_path):
    d = json.load(open(json_path))
    cats = {c["id"]: c["name"] for c in d["categories"] if c["name"] not in SKIP}
    anns = {}
    for a in d["annotations"]:
        if a["category_id"] in cats:
            anns.setdefault(a["image_id"], []).append((cats[a["category_id"]], a["segmentation"]))
    return {im["file_name"]: (im["height"], im["width"], anns.get(im["id"], [])) for im in d["images"]}


def gt_masks(coco, key):
    h, w, anns = coco[key]
    masks = {}
    for name, polys in anns:
        m = masks.setdefault(name, np.zeros((h, w), np.uint8))
        for p in polys:
            cv2.fillPoly(m, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    return masks


def load_model(ckpt):
    import torch
    from train_unet import UNet, device
    dev = device()
    ck = torch.load(ckpt, map_location=dev)
    model = UNet(len(ck["classes"]), pretrained=False).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    return model, ck["classes"], dev


def largest_cc(m):
    lab, n = label(m, structure=np.ones((3, 3)))
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return (lab == 1 + sizes.argmax()).astype(np.uint8)


def model_masks(bundle, sharp, shape):
    import torch
    from train_unet import SIZE
    model, names, dev = bundle
    x = torch.from_numpy(cv2.resize(sharp.astype(np.float32), (SIZE, SIZE)) / 255.0)[None, None].to(dev)
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0].cpu().numpy()
    h, w = shape
    out = {}
    for k, nm in enumerate(names):
        m = cv2.resize((prob[k] > .5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        if m.sum() >= MIN_PIXELS:
            out[nm] = largest_cc(m)  # drops stray specks
    return out


# ------------------------------------------------------------------ stenosis
def ordered_centerline(mask):
    """Longest path through the skeleton of the largest blob, as (y, x) points."""
    sk = skeletonize(mask > 0)
    lab, n = label(sk, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    ys, xs = np.nonzero(lab == 1 + sizes.argmax())
    pts = set(zip(ys.tolist(), xs.tolist()))

    def nbrs(p):
        return [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if (dy or dx) and (p[0] + dy, p[1] + dx) in pts]

    def bfs(start):
        prev, q = {start: None}, [start]
        for u in q:
            for v in nbrs(u):
                if v not in prev:
                    prev[v] = u; q.append(v)
        return q[-1], prev

    a, _ = bfs(next(iter(pts)))
    b, prev = bfs(a)
    path, u = [], b
    while u is not None:
        path.append(u); u = prev[u]
    return np.array(path[::-1], float)


def fwhm_width(prof, t, search=7.0, bg_from=14.0, min_contrast=8.0):
    """Width of the dark vessel dip in one perpendicular profile (None if unreliable)."""
    step = t[1] - t[0]
    prof = gaussian_filter1d(prof, 1.0 / step)
    edge = np.abs(t) >= bg_from
    bg = np.median(prof[edge])
    d = bg - prof
    win = np.nonzero(np.abs(t) <= search)[0]
    ipk = win[np.argmax(d[win])]
    peak = d[ipk]
    if peak < min_contrast:
        return None
    half = peak / 2
    i = ipk
    while i > 0 and d[i] >= half:
        i -= 1
    j = ipk
    while j < len(d) - 1 and d[j] >= half:
        j += 1
    if d[i] >= half or d[j] >= half:  # ran off the profile
        return None
    left = t[i] + (half - d[i]) / (d[i + 1] - d[i]) * step
    right = t[j] - (half - d[j]) / (d[j - 1] - d[j]) * step
    return right - left


def measure_segment(img, mask, R=22.0, min_len=40, trim=0.08, zone=0.25):
    path = ordered_centerline(mask)
    if path is None or len(path) < min_len:
        return {"status": "too short to assess"}
    y = gaussian_filter1d(path[:, 0], 3, mode="nearest")
    x = gaussian_filter1d(path[:, 1], 3, mode="nearest")
    dy, dx = np.gradient(y), np.gradient(x)
    n = np.hypot(dy, dx) + 1e-9
    ny, nx = -dx / n, dy / n
    t = np.arange(-R, R + 0.01, 0.5)
    Y = y[:, None] + ny[:, None] * t[None]
    X = x[:, None] + nx[:, None] * t[None]
    prof = map_coordinates(img.astype(np.float32), [Y, X], order=1, mode="nearest")
    w = np.array([np.nan if (v := fwhm_width(p, t)) is None else v for p in prof])
    ok = np.isfinite(w)
    if ok.mean() < 0.6:
        return {"status": "low contrast / unreliable"}
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(y), np.diff(x)))])
    w = np.interp(s, s[ok], w[ok])
    w = median_filter(w, size=7, mode="nearest")

    N = len(w)
    lo, hi = int(trim * N), int((1 - trim) * N)
    z = max(int(zone * N), 3)
    prox = np.percentile(w[lo:lo + z], 75)
    dist = np.percentile(w[hi - z:hi], 75)
    ref = np.interp(s, [s[lo + z // 2], s[hi - z // 2]], [prox, dist])
    k = lo + int(np.argmin(w[lo:hi]))
    mld, rd = w[k], ref[k]
    ds = float(np.clip(100 * (1 - mld / rd), 0, 100))
    return {"status": "ok", "length_px": float(s[-1]), "ref_px": float(rd), "mld_px": float(mld),
            "ds_pct": ds, "at": (float(y[k]), float(x[k]))}


def grade(ds):
    return "severe" if ds >= 70 else "moderate" if ds >= 50 else "mild" if ds >= 30 else "none/minimal"


# ------------------------------------------------------------------ run + report
def analyze(path, mode, coco=None, bundle=None, measure_on="raw"):
    gray = cv2.imread(str(path), 0)
    sharp = sharpen(gray)
    masks = gt_masks(coco, json_key(path)) if mode == "gt" else model_masks(bundle, sharp, gray.shape)
    meas = cv2.GaussianBlur(gray if measure_on == "raw" else sharp, (0, 0), 1.0)
    res = {nm: measure_segment(meas, m) for nm, m in masks.items() if m.sum() >= MIN_PIXELS}
    return gray, sharp, masks, res


def draw(ax, sharp, masks, res):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    ov = np.stack([sharp] * 3, -1).astype(np.float32) / 255
    for nm, m in masks.items():
        if m.sum() < MIN_PIXELS:
            continue
        c = np.array(cmap(ORDER.index(nm) % 20)[:3]) if nm in ORDER else np.array([1, 1, 0])
        ov[m > 0] = .6 * ov[m > 0] + .4 * c
    ax.imshow(ov)
    for nm, m in masks.items():
        ys, xs = np.nonzero(m)
        if len(xs):
            ax.text(xs.mean(), ys.mean(), nm, color="white", fontsize=7, ha="center", weight="bold",
                    bbox=dict(boxstyle="round,pad=.1", fc="black", alpha=.55, lw=0))
    for nm, r in res.items():
        if r.get("status") == "ok" and r["ds_pct"] >= 30:
            col = "red" if r["ds_pct"] >= 70 else "orange" if r["ds_pct"] >= 50 else "yellow"
            y, x = r["at"]
            ax.plot(x, y, "o", mfc="none", mec=col, ms=14, mew=2)
            ax.text(x + 10, y - 10, f"{r['ds_pct']:.0f}%", color=col, fontsize=9, weight="bold",
                    bbox=dict(boxstyle="round,pad=.1", fc="black", alpha=.7, lw=0))
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gt", "model"], default="model")
    ap.add_argument("--json"); ap.add_argument("--ckpt", default="best_unet.pt")
    ap.add_argument("--measure-on", choices=["raw", "sharpened"], default="raw")
    ap.add_argument("--img-dir", default=".")
    ap.add_argument("--out", default="pipeline_results")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()

    coco = load_coco(a.json) if a.mode == "gt" else None
    bundle = load_model(a.ckpt) if a.mode == "model" else None
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(a.images), 2, figsize=(10, 5 * len(a.images)), squeeze=False)
    rows = []
    for r, img in enumerate(a.images):
        p = Path(img) if Path(img).exists() else Path(a.img_dir) / img
        gray, sharp, masks, res = analyze(p, a.mode, coco, bundle, a.measure_on)
        axs[r, 0].imshow(gray, cmap="gray"); axs[r, 0].axis("off"); axs[r, 0].set_title(f"{json_key(p)} original")
        draw(axs[r, 1], sharp, masks, res); axs[r, 1].set_title("sharpened + segments + stenosis (>=30%)", fontsize=9)
        print(f"\n{json_key(p)}  segments present: {sorted(res, key=ORDER.index)}")
        print(f"  {'seg':>4} {'vessel':<18} {'len px':>6} {'ref px':>6} {'min px':>6} {'%DS':>5}  grade")
        for nm in sorted(res, key=ORDER.index):
            q = res[nm]
            if q["status"] != "ok":
                print(f"  {nm:>4} {VESSEL.get(nm, ''):<18} {q['status']}")
                rows.append([json_key(p), nm, VESSEL.get(nm, ""), q["status"], "", "", "", ""])
                continue
            print(f"  {nm:>4} {VESSEL.get(nm, ''):<18} {q['length_px']:6.0f} {q['ref_px']:6.1f} "
                  f"{q['mld_px']:6.1f} {q['ds_pct']:5.0f}  {grade(q['ds_pct'])}")
            rows.append([json_key(p), nm, VESSEL.get(nm, ""), "ok", f"{q['length_px']:.0f}",
                         f"{q['ref_px']:.1f}", f"{q['mld_px']:.1f}", f"{q['ds_pct']:.0f}"])
    plt.tight_layout(); plt.savefig(a.out + ".png", dpi=80)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "segment", "vessel", "status", "length_px", "ref_width_px", "min_width_px", "pct_stenosis"])
        w.writerows(rows)


if __name__ == "__main__":
    main()