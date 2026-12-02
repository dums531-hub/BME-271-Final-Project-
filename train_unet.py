"""
U-Net (ResNet34 encoder) that segments the 25 SYNTAX coronary segments from
COCO polygon annotations. "Which segments are present" falls out of the masks.

Images are sharpened (angio_pipeline.sharpen) at training AND prediction time.
Requires angio_pipeline.py in the same folder, plus: scikit-image, scipy.

Train:
    python train_unet.py train --train-json train.json --train-dir train/images \
                               --val-json val.json --val-dir val/images
Predict + overlay (e.g. on your 5 PNGs):
    python train_unet.py predict --ckpt best_unet.pt --out preds.png 1.png 2.png 3.png
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import cv2, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from angio_pipeline import sharpen 


SKIP = {"stenosis"}
SIZE = 512
MIN_PIXELS = 30  # a segment counts as "present" if >= this many pixels are predicted


# ---------------------------------------------------------------- data
def load_coco(json_path, names=None):
    d = json.load(open(json_path))
    cats = [c for c in d["categories"] if c["name"] not in SKIP]
    names = names or [c["name"] for c in cats]
    cid2idx = {c["id"]: names.index(c["name"]) for c in cats if c["name"] in names}
    anns = defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] in cid2idx:
            anns[a["image_id"]].append((cid2idx[a["category_id"]], a["segmentation"]))
    return [(im["file_name"], im["height"], im["width"], anns[im["id"]])
            for im in d["images"]], names


def rasterize(polys_by_class, h, w, n_classes):
    m = np.zeros((n_classes, h, w), np.uint8)
    for k, polys in polys_by_class:
        for p in polys:
            pts = np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)
            cv2.fillPoly(m[k], [pts], 1)
    return m


class SegDS(Dataset):
    def __init__(self, recs, img_dir, n_classes, train):
        self.recs, self.dir, self.n, self.train = recs, Path(img_dir), n_classes, train

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        fn, h, w, anns = self.recs[i]
        img = cv2.imread(str(self.dir / fn), 0)
        img = sharpen(img)
        mask = rasterize(anns, h, w, self.n)
        if self.train:  # no flips: they would swap left/right anatomy
            ang, sc = np.random.uniform(-10, 10), np.random.uniform(0.9, 1.1)
            tx, ty = np.random.uniform(-.05, .05, 2) * w
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            M[:, 2] += (tx, ty)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = np.stack([cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST) for m in mask])
            img = np.clip(img.astype(np.float32) * np.random.uniform(.85, 1.15)
                          + np.random.uniform(-15, 15), 0, 255)
        img = cv2.resize(img.astype(np.float32), (SIZE, SIZE)) / 255.0
        mask = np.stack([cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) for m in mask])
        return torch.from_numpy(img)[None], torch.from_numpy(mask).float()


# ---------------------------------------------------------------- model
class UNet(nn.Module):
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        r = models.resnet34(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)   # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64,/8 128,/16 256,/32 512

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d4, self.d3, self.d2, self.d1 = blk(512 + 256, 256), blk(256 + 128, 128), blk(128 + 64, 64), blk(64 + 64, 64)
        self.d0 = blk(64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = (x - torch.tensor([.485, .456, .406], device=x.device).view(1, 3, 1, 1)) / \
            torch.tensor([.229, .224, .225], device=x.device).view(1, 3, 1, 1)
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d4(torch.cat([up(s4), s3], 1))
        y = self.d3(torch.cat([up(y), s2], 1))
        y = self.d2(torch.cat([up(y), s1], 1))
        y = self.d1(torch.cat([up(y), s0], 1))
        return self.head(self.d0(up(y)))


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((2, 3)); den = p.sum((2, 3)) + y.sum((2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + dice.mean()


def device():
    return "cpu"


# ---------------------------------------------------------------- train
def train(a):
    dev = device()
    tr, names = load_coco(a.train_json)
    va, _ = load_coco(a.val_json, names)
    n = len(names)
    print(f"{n} segments | {len(tr)} train | {len(va)} val | device {dev}")
    tdl = DataLoader(SegDS(tr, a.train_dir, n, True), batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True)
    vdl = DataLoader(SegDS(va, a.val_dir, n, False), batch_size=a.bs, num_workers=4)

    model = UNet(n).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * len(tdl))
    best = 0
    for ep in range(a.epochs):
        model.train()
        for x, y in tdl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step(); sched.step()

        model.eval(); I = np.zeros(n); D = np.zeros(n); tp = fp = fn = 0
        with torch.no_grad():
            for x, y in vdl:
                p = (torch.sigmoid(model(x.to(dev))) > .5).float().cpu(); y = y.cpu()
                I += (p * y).sum((0, 2, 3)).numpy(); D += (p.sum((0, 2, 3)) + y.sum((0, 2, 3))).numpy()
                pp = p.flatten(2).sum(2) >= MIN_PIXELS; yy = y.flatten(2).sum(2) > 0   # image-level presence
                tp += (pp & yy).sum().item(); fp += (pp & ~yy).sum().item(); fn += (~pp & yy).sum().item()
        dice = (2 * I + 1e-6) / (D + 1e-6)
        pres_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"epoch {ep + 1:2d}  mean pixel Dice {dice.mean():.3f} | segment-presence F1 {pres_f1:.3f}")
        if dice.mean() > best:
            best = dice.mean()
            torch.save({"model": model.state_dict(), "classes": names}, "best_unet.pt")
    print("\nsegment  val Dice")
    for k, nm in enumerate(names):
        print(f"{nm:>7}  {dice[k]:.3f}")


# ---------------------------------------------------------------- predict
def predict(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = device()
    ck = torch.load(a.ckpt, map_location=dev)
    names = ck["classes"]
    model = UNet(len(names), pretrained=False).to(dev); model.load_state_dict(ck["model"]); model.eval()
    cmap = plt.get_cmap("tab20")
    fig, axs = plt.subplots(len(a.images), 2, figsize=(10, 5 * len(a.images)), squeeze=False)
    for r, path in enumerate(a.images):
        g = cv2.imread(path, 0); h, w = g.shape
        # model was trained on sharpened images, so sharpen here too (overlay below still uses g)
        x = torch.from_numpy(cv2.resize(sharpen(g).astype(np.float32), (SIZE, SIZE)) / 255.0)[None, None].to(dev)
        with torch.no_grad():
            prob = torch.sigmoid(model(x))[0].cpu().numpy()
        ov = np.stack([g] * 3, -1).astype(np.float32) / 255; present = []
        for k, nm in enumerate(names):
            m = cv2.resize((prob[k] > .5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            if m.sum() < MIN_PIXELS: continue
            present.append(nm)
            ov[m > 0] = .45 * ov[m > 0] + .55 * np.array(cmap(k % 20)[:3])
            ys, xs = np.nonzero(m)
            axs[r, 1].text(xs.mean(), ys.mean(), nm, color="white", fontsize=9, weight="bold", ha="center",
                           bbox=dict(boxstyle="round,pad=.15", fc="black", alpha=.6, lw=0))
        axs[r, 0].imshow(g, cmap="gray"); axs[r, 0].set_title(Path(path).name)
        axs[r, 1].imshow(ov); axs[r, 1].set_title(f"predicted: {present}", fontsize=8)
        for ax in axs[r]: ax.axis("off")
        print(Path(path).name, "->", present)
    plt.tight_layout(); plt.savefig(a.out, dpi=80)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train-json", required=True); t.add_argument("--train-dir", required=True)
    t.add_argument("--val-json", required=True); t.add_argument("--val-dir", required=True)
    t.add_argument("--epochs", type=int, default=60); t.add_argument("--bs", type=int, default=8)
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", default="best_unet.pt"); p.add_argument("--out", default="preds.png")
    p.add_argument("images", nargs="+")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)