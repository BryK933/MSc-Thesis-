"""
ZSL-21 -- Build Condition 3 (mixed real + synthetic).
Bryan Kinane, UCL

Takes half its positives from the Condition 1 real pool and half from the
Condition 2 synthetic pool, keeping TOTAL N identical to Conditions 1b and 2
so that the only variable across the three is the real/synthetic ratio:

    Condition 1b   102,086 real        +  19,048 backgrounds
    Condition 2    102,086 synthetic   +  19,048 backgrounds
    Condition 3     51,043 real
                  + 51,043 synthetic   +  19,048 backgrounds

Holding N constant tests whether mixing helps at a FIXED data budget, which is
the controlled question. The alternative framing -- adding synthetic images on
top of the full real set, so the mixed condition simply has more data -- tests
augmentation instead, and is what most of the literature reports gains from
(Beery et al. 2020; ODGEN). Set RATIO and TOTAL_N to run that variant:

    TOTAL_N=204172 RATIO=0.5 python3 build_condition3_mixed.py

but note it then confounds ratio with dataset size, so it answers a different
question and cannot be compared directly against Conditions 1b and 2.

Both source pools are read from the already-built condition directories, so
this inherits their labels exactly -- no relabelling, no re-derivation, and
the same background images by construction.

Usage:
    python3 /home/jovyan/build_condition3_mixed.py
    RATIO=0.25 python3 build_condition3_mixed.py     # 25% synthetic
"""

import os, random
from pathlib import Path
from collections import Counter

OUT_ROOT  = Path(os.environ.get("OUT_ROOT", "/data/bryan-kinane/outputs"))
REAL_DIR  = Path(os.environ.get("REAL_DIR",  OUT_ROOT / "yolo_condition1_matched"))
SYNTH_DIR = Path(os.environ.get("SYNTH_DIR", OUT_ROOT / "yolo_condition2_synth"))
RATIO     = float(os.environ.get("RATIO", 0.5))      # fraction of positives that are synthetic
SEED      = 42
random.seed(SEED)

OUT = OUT_ROOT / f"yolo_condition3_mixed{'' if RATIO == 0.5 else f'_{int(RATIO*100)}'}"


def read_pool(d):
    """Return (positives, backgrounds) as (image_path, label_text) pairs."""
    img_dir, lbl_dir = d / "images" / "train", d / "labels" / "train"
    index = {}
    for p in img_dir.iterdir():
        index.setdefault(p.stem, p)
    pos, bg = [], []
    for lbl in lbl_dir.glob("*.txt"):
        src = index.get(lbl.stem)
        if src is None:
            continue
        txt = lbl.read_text().strip()
        (pos if txt else bg).append((src, txt))
    return pos, bg


print(f"Reading real pool   ({REAL_DIR.name})...", flush=True)
real_pos, backgrounds = read_pool(REAL_DIR)
print(f"  {len(real_pos):,} positives | {len(backgrounds):,} backgrounds", flush=True)

print(f"Reading synthetic pool ({SYNTH_DIR.name})...", flush=True)
synth_pos, _ = read_pool(SYNTH_DIR)
print(f"  {len(synth_pos):,} positives", flush=True)

TOTAL_N = int(os.environ.get("TOTAL_N", min(len(real_pos), len(synth_pos))))
n_synth = int(round(TOTAL_N * RATIO))
n_real  = TOTAL_N - n_synth
assert n_real <= len(real_pos),  f"need {n_real:,} real, have {len(real_pos):,}"
assert n_synth <= len(synth_pos), f"need {n_synth:,} synthetic, have {len(synth_pos):,}"

items = ([("real", x) for x in random.sample(real_pos, n_real)] +
         [("synth", x) for x in random.sample(synth_pos, n_synth)] +
         [("bg", x) for x in backgrounds])
random.shuffle(items)

print(f"\nComposition: {n_real:,} real + {n_synth:,} synthetic "
      f"({RATIO:.0%} synthetic) + {len(backgrounds):,} backgrounds "
      f"= {len(items):,} images", flush=True)

img_dir = OUT / "images" / "train"; img_dir.mkdir(parents=True, exist_ok=True)
lbl_dir = OUT / "labels" / "train"; lbl_dir.mkdir(parents=True, exist_ok=True)

for i, (kind, (src, txt)) in enumerate(items):
    stem = f"train_{i:07d}"
    dst = img_dir / f"{stem}{src.suffix}"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)
    (lbl_dir / f"{stem}.txt").write_text(txt + "\n" if txt else "")

# validation identical to every other condition
val = "/data/bryan-kinane/outputs/yolo_condition1_full_v3/images/val"
(OUT / "data.yaml").write_text(
    f"path: {OUT}\ntrain: images/train\nval: {val}\nnc: 1\nnames: ['animal']\n")

counts = Counter(k for k, _ in items)
print(f"\nWritten: {OUT}")
print(f"  {dict(counts)}")
print(f"  images {len(list(img_dir.iterdir())):,} | labels {len(list(lbl_dir.iterdir())):,}")
print(f"""
Train with the identical configuration used for every other condition:

  yolo detect train model=yolov8s.yaml pretrained=False \\
    data={OUT}/data.yaml \\
    epochs=100 imgsz=640 batch=64 device=0 workers=8 seed=42 \\
    patience=100 save_period=10 \\
    project=/data/bryan-kinane/outputs/yolo_runs name=cond3_mixed_100ep exist_ok=True
""")
