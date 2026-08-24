"""
ZSL-21 -- does box adherence depend on box size?
Bryan Kinane, UCL

THE OBSERVATION
    In a 12-species sample from the Flux generator, boxes below roughly 5% of
    the frame produced no visible animal; boxes above 7% reliably did. The
    median real conditioning box is 3.6% of the frame. If the threshold is
    real, then over half the generated corpus is conditioned with boxes the
    generator cannot act on, and every one of those images carries a label
    asserting an animal that is not there.

    There is a mechanical reason to expect it. At 512 x 512 a 0.4% box spans
    roughly 32 x 32 pixels, which is 4 x 4 in latent space and 2 x 2 tokens
    after Flux's patch packing. Four tokens to render an animal in. At 3.6% it
    is about 36 tokens; at 22%, hundreds.

WHY IT MATTERS BEYOND FLUX
    v3 used the same box distribution, the same 512 resolution and the same
    8x VAE downsampling. If v3 shows the same threshold, this is a mechanism
    for the recall failure reported in Section 3.3: the synthetic corpus would
    be systematically empty of exactly the small, distant animals the detector
    is worst at, and a substantial share of its labels would point at nothing.

    That converts a hypothesis in the Discussion into a measured cause.

WHAT IT DOES
    For each corpus given, samples N images, reads the conditioning box area
    from the YOLO label, runs MegaDetector, and reports the proportion
    containing a detection binned by box area. Also reports IoU between the
    detection and the conditioning box, which separates "put an animal
    somewhere" from "put it where instructed".

    Real images are included as the ceiling: MegaDetector's own detection rate
    falls with animal size too, so a decline in the generated sets only means
    something relative to that.

Usage:
    python3 box_size_vs_detection.py
    N=2000 python3 box_size_vs_detection.py
"""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("ROOT", "/data/bryan-kinane"))
MD_WEIGHTS = Path(os.environ.get("MD_WEIGHTS", ROOT / "megadetector/weights/md_v5a.0.1.pt"))
N = int(os.environ.get("N", 1500))
SEED = int(os.environ.get("SEED", 42))
CONF = float(os.environ.get("CONF", 0.05))
OUT = Path(os.environ.get("OUT", ROOT / "outputs/box_size_vs_detection.json"))
FIG = Path(os.environ.get("FIG", "/home/jovyan/box_size_vs_detection.png"))

BINS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 1.01]
BIN_LABELS = ["<1%", "1-2%", "2-4%", "4-8%", "8-16%", ">16%"]

CORPORA = {}
for name, rel in [
    ("v3 synthetic",   "outputs/yolo_condition2_synth_512_v3gen"),
    ("Flux synthetic", "outputs/synthetic_flux_25k"),
    ("Real (matched)", "outputs/yolo_condition1_matched_512"),
]:
    d = ROOT / rel
    if (d / "images/train").exists():
        CORPORA[name] = d
    else:
        print(f"  skip {name}: {d} not found")
if os.environ.get("EXTRA"):
    for spec in os.environ["EXTRA"].split(","):
        nm, _, pth = spec.partition("=")
        CORPORA[nm.strip()] = Path(pth.strip())

if not CORPORA:
    sys.exit("no corpora found")
if not MD_WEIGHTS.exists():
    sys.exit(f"MegaDetector weights not found: {MD_WEIGHTS}")

random.seed(SEED)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / max(ua, 1e-9)


# Detector choice.
#
#   DETECTOR=yolo (default) uses a YOLO trained on the real corpus. This is
#   preferable to MegaDetector here for two reasons: it is the actual
#   downstream consumer of these images, so "can it find an animal" is the
#   operationally relevant question; and it avoids the objection that
#   MegaDetector, trained on real camera trap photographs, may under-detect on
#   generated imagery for reasons unrelated to animal presence.
#
#   DETECTOR=md uses MegaDetector v5a, for continuity with the 83.1% figure
#   already reported in Section 2.6.4.
DETECTOR = os.environ.get("DETECTOR", "yolo")
YOLO_WEIGHTS = Path(os.environ.get(
    "YOLO_WEIGHTS", ROOT / "outputs/yolo_runs/cond1_512/weights/best.pt"))

if DETECTOR == "yolo":
    if not YOLO_WEIGHTS.exists():
        sys.exit(f"YOLO weights not found: {YOLO_WEIGHTS}\n"
                 "Set YOLO_WEIGHTS, or DETECTOR=md to use MegaDetector.")
    print(f"detector: YOLO trained on real data, {YOLO_WEIGHTS}", flush=True)
    from ultralytics import YOLO
    _y = YOLO(str(YOLO_WEIGHTS))

    def detect(path):
        """Return [(conf, x1, y1, x2, y2), ...] in normalised coordinates."""
        r = _y.predict(str(path), imgsz=512, conf=CONF, verbose=False)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxyn[0].tolist()
            out.append((float(b.conf), x1, y1, x2, y2))
        return out
else:
    print(f"detector: MegaDetector v5a, {MD_WEIGHTS}", flush=True)
    from megadetector.detection.run_detector import load_detector
    _d = load_detector(str(MD_WEIGHTS))

    def detect(path):
        r = _d.generate_detections_one_image(
            Image.open(path).convert("RGB"), str(path))
        out = []
        for d in r.get("detections", []):
            if str(d.get("category")) != "1" or d.get("conf", 0) < CONF:
                continue
            x, y, w, h = d["bbox"]
            out.append((float(d["conf"]), x, y, x + w, y + h))
        return out

results = {}
for name, root in CORPORA.items():
    imgs = [p for p in sorted((root / "images/train").iterdir())
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    random.seed(SEED)
    imgs = random.sample(imgs, min(N, len(imgs)))
    print(f"\n{name}: {len(imgs)} images", flush=True)

    bins = defaultdict(lambda: {"n": 0, "hit": 0, "iou": []})
    skipped = 0
    for i, p in enumerate(imgs):
        lb = root / "labels/train" / (p.stem + ".txt")
        if not lb.exists() or lb.stat().st_size == 0:
            skipped += 1
            continue
        first = lb.read_text().strip().splitlines()[0].split()
        if len(first) < 5:
            skipped += 1
            continue
        xc, yc, w, h = map(float, first[1:5])
        area = w * h
        box = (xc - w/2, yc - h/2, xc + w/2, yc + h/2)
        bi = max(0, min(len(BINS)-2, np.digitize(area, BINS) - 1))

        try:
            dets = detect(p)
        except Exception:
            skipped += 1
            continue

        b = bins[bi]
        b["n"] += 1
        if dets:
            b["hit"] += 1
            best = max(dets, key=lambda d: d[0])
            b["iou"].append(iou(box, best[1:]))
        if (i+1) % 250 == 0:
            print(f"  {i+1}/{len(imgs)}", flush=True)

    results[name] = {
        BIN_LABELS[k]: {
            "n": v["n"],
            "detection_rate": v["hit"]/max(v["n"], 1),
            "mean_iou": float(np.mean(v["iou"])) if v["iou"] else 0.0,
        } for k, v in sorted(bins.items())
    }
    if skipped:
        print(f"  skipped {skipped} (no label or unreadable)")

OUT.write_text(json.dumps(results, indent=2))

print("\n" + "="*78)
print("PROPORTION WITH A MEGADETECTOR ANIMAL, BY CONDITIONING BOX AREA")
print("="*78)
print(f"{'corpus':<18}" + "".join(f"{b:>10}" for b in BIN_LABELS))
for name, r in results.items():
    row = "".join(f"{r[b]['detection_rate']:>10.1%}" if b in r else f"{'-':>10}"
                  for b in BIN_LABELS)
    print(f"{name:<18}{row}")
print(f"\n{'n per bin':<18}" + "".join(
    f"{next((r[b]['n'] for r in results.values() if b in r), 0):>10}"
    for b in BIN_LABELS))

print("\nMEAN IoU BETWEEN DETECTION AND CONDITIONING BOX")
print(f"{'corpus':<18}" + "".join(f"{b:>10}" for b in BIN_LABELS))
for name, r in results.items():
    print(f"{name:<18}" + "".join(
        f"{r[b]['mean_iou']:>10.3f}" if b in r else f"{'-':>10}" for b in BIN_LABELS))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = range(len(BIN_LABELS))
    for name, r in results.items():
        ax[0].plot(x, [r.get(b, {}).get("detection_rate", np.nan) for b in BIN_LABELS],
                   "o-", label=name, lw=2)
        ax[1].plot(x, [r.get(b, {}).get("mean_iou", np.nan) for b in BIN_LABELS],
                   "o-", label=name, lw=2)
    for a, t in ((ax[0], "Contains a detected animal"), (ax[1], "Mean IoU with conditioning box")):
        a.set_xticks(list(x)); a.set_xticklabels(BIN_LABELS)
        a.set_xlabel("conditioning box area, % of frame", fontsize=9)
        a.set_title(t, fontsize=10); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].axvspan(-0.4, 2.5, color="grey", alpha=.10, lw=0)
    ax[0].set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG, dpi=200, bbox_inches="tight")
    print(f"\nfigure -> {FIG}")
except Exception as e:
    print(f"(no figure: {e})")

print("""
  Read against the real row, which is the ceiling: MegaDetector misses small
  animals in real photographs too.

  A steep decline in the generated corpora that is NOT matched in the real row
  means the generator, not the detector, is failing on small boxes. Given the
  median conditioning box is 3.6% of the frame, that would put most of the
  synthetic corpus in the failing region -- with labels asserting animals that
  were never drawn.
""")
