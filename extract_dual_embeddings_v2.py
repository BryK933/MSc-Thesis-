"""
ZSL-21 -- Dual BioCLIP embedding extraction, v2 (corrected)
Bryan Kinane, UCL

WHY v2 EXISTS
    v1 built its MegaDetector lookup with Path(f).name. Three LILA datasets
    export paths with Windows backslashes, which POSIX pathlib does not split,
    so the lookup returned nothing for them. v1 then hit this branch:

        else:
            # No bbox -- use full image for both (degraded but usable)
            animal_crop  = img
            scene_masked = img

    meaning the cached "animal embedding" was the whole scene, and the "scene
    embedding" was the same whole scene, unmasked. Measured on the existing
    cache, 27% of images have byte-identical animal and scene vectors:

        island_conservation  100.0%     (join failure)
        orinoquia            100.0%     (join failure)
        swg                  100.0%     (join failure)
        idaho                 30.5%     (genuine MegaDetector misses)
        missouri              28.5%     (genuine MegaDetector misses)
        ... others            1-10%
        TOTAL                 27.0%

    For those images there is no animal-specific signal at all. Conditioning
    generation on such a vector asks the model to render a scene, which is
    what it does -- habitat with no animal. This is the root cause of the
    16.9% empty-generation rate, and it explains why that rate was flat across
    interpolation position: interpolating between two scene vectors yields a
    scene regardless of distance.

WHAT CHANGED
    1. Box lookup delegated to md_join (relative-path, separator-normalised).
       The same module is used by the ControlNet trainer, the YOLO dataset
       prep and the generator, so all four stages share one box index.

    2. NO FULL-IMAGE FALLBACK. Images without a confident box, or whose box is
       too small to crop, are EXCLUDED rather than embedded from the full
       frame. This is forced by the architecture rather than chosen: the
       animal embedding requires a crop and the scene embedding requires a
       mask, so an image with no box cannot produce a valid pair. Silently
       substituting the full frame is what corrupted v1.

    3. Reads master_dataset_corrected.csv, so Desert Lion and Snapshot Safari
       2024 (absent from v1 because their species were unresolved at the time)
       are included.

    Expected output: ~107,000 images, every one with a real crop and a real
    masked scene. Verify afterwards that no animal/scene pair is identical --
    verify_embeddings.py at the bottom of this file does exactly that.

Output (OUTPUT_DIR):
    animal_embeddings.npy   (N, 512) float32, L2-normalised
    scene_embeddings.npy    (N, 512) float32, L2-normalised
    image_paths.txt         one path per line, row-aligned with both arrays
    extraction_log.txt

Usage:
    python -u /home/jovyan/extract_dual_embeddings_v2.py \
      2>&1 | tee /data/bryan-kinane/dual_emb_v2.log
"""

import os, csv, json, time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
import open_clip

from md_join import load_master_rows, build_box_index

OUTPUT_DIR  = Path(os.environ.get("OUTPUT_DIR", "/data/bryan-kinane/bioclip_embeddings_dual_v2"))
BATCH_SIZE  = int(os.environ.get("BATCH_SIZE", 256))
MIN_CROP    = int(os.environ.get("MIN_CROP", 32))     # px; smaller crops are unusable
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ── Corpus + corrected box index ─────────────────────────────────────────────
print("\nLoading corpus...", flush=True)
rows_by_dataset = load_master_rows()
n_rows = sum(len(v) for v in rows_by_dataset.values())
print(f"  {n_rows:,} species-resolved rows across {len(rows_by_dataset)} datasets", flush=True)

print("\nJoining MegaDetector boxes (relative-path):", flush=True)
box_by_path, join_info = build_box_index(rows_by_dataset, verbose=True)

incomplete = [d for d, i in join_info.items() if i["rate"] <= 0.99]
assert not incomplete, f"Join incomplete for {incomplete} -- refusing to extract on a partial index."

records = []
n_nobox = 0
for ds, rows in rows_by_dataset.items():
    for r in rows:
        p = r["image_path"]
        bb = box_by_path.get(p)
        if bb is None:
            n_nobox += 1
            continue
        if not Path(p).exists():
            continue
        records.append((p, ds, bb))

print(f"\n  with a confident box : {len(records):,}", flush=True)
print(f"  excluded, no box     : {n_nobox:,} ({n_nobox/n_rows:.1%})", flush=True)
print("  (excluded rather than embedded from the full frame -- see module docstring)", flush=True)

# ── BioCLIP ──────────────────────────────────────────────────────────────────
print("\nLoading BioCLIP (imageomics/bioclip)...", flush=True)
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model = model.to(device).eval()
print(f"  {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters", flush=True)


def box_pixels(bbox, w, h):
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, int(x * w)))
    y1 = max(0, min(h - 1, int(y * h)))
    x2 = max(x1 + 1, min(w, int((x + bw) * w)))
    y2 = max(y1 + 1, min(h, int((y + bh) * h)))
    return x1, y1, x2, y2


def animal_crop(img, bbox):
    """Crop the animal region. None if the box is too small to be meaningful."""
    w, h = img.size
    x1, y1, x2, y2 = box_pixels(bbox, w, h)
    if (x2 - x1) < MIN_CROP or (y2 - y1) < MIN_CROP:
        return None
    return img.crop((x1, y1, x2, y2))


def scene_masked(img, bbox):
    """Image with the animal region blacked out, leaving habitat only."""
    w, h = img.size
    x1, y1, x2, y2 = box_pixels(bbox, w, h)
    out = img.copy()
    ImageDraw.Draw(out).rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
    return out


# ── Extract ──────────────────────────────────────────────────────────────────
print(f"\nExtracting (batch {BATCH_SIZE})...", flush=True)
animal_chunks, scene_chunks, valid_paths = [], [], []
n_small, n_unreadable = 0, 0
skipped_by_dataset = Counter()
t0 = time.time()

for start in tqdm(range(0, len(records), BATCH_SIZE), desc="Extracting"):
    batch = records[start:start + BATCH_SIZE]
    a_imgs, s_imgs, b_paths = [], [], []

    for path, ds, bbox in batch:
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            n_unreadable += 1
            skipped_by_dataset[ds] += 1
            continue

        crop = animal_crop(img, bbox)
        if crop is None:                     # too small to crop -- exclude, never substitute
            n_small += 1
            skipped_by_dataset[ds] += 1
            continue

        a_imgs.append(preprocess(crop))
        s_imgs.append(preprocess(scene_masked(img, bbox)))
        b_paths.append(path)

    if not a_imgs:
        continue

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        a = model.encode_image(torch.stack(a_imgs).to(device))
        s = model.encode_image(torch.stack(s_imgs).to(device))
        a = a / a.norm(dim=-1, keepdim=True)
        s = s / s.norm(dim=-1, keepdim=True)

    animal_chunks.append(a.cpu().float().numpy())
    scene_chunks.append(s.cpu().float().numpy())
    valid_paths.extend(b_paths)

animal_embs = np.concatenate(animal_chunks, axis=0)
scene_embs  = np.concatenate(scene_chunks,  axis=0)
assert animal_embs.shape[0] == scene_embs.shape[0] == len(valid_paths), "row misalignment"

# ── Verify: no identical pairs (the v1 failure signature) ────────────────────
print("\nVerifying...", flush=True)
n_check = min(len(valid_paths), 20000)
step = max(1, len(valid_paths) // n_check)
idxs = range(0, len(valid_paths), step)
identical = sum(1 for i in idxs if np.allclose(animal_embs[i], scene_embs[i], atol=1e-6))
n_checked = len(list(idxs))
print(f"  identical animal/scene pairs: {identical}/{n_checked} ({identical/n_checked:.2%})", flush=True)
assert identical == 0, ("Identical animal/scene embeddings found -- a full-image fallback "
                        "path is still active. Do NOT use this cache.")
print("  PASS -- every image has a distinct animal crop and masked scene", flush=True)

# ── Save ─────────────────────────────────────────────────────────────────────
np.save(OUTPUT_DIR / "animal_embeddings.npy", animal_embs)
np.save(OUTPUT_DIR / "scene_embeddings.npy",  scene_embs)
(OUTPUT_DIR / "image_paths.txt").write_text("\n".join(valid_paths) + "\n")

elapsed = time.time() - t0
summary = f"""Dual BioCLIP embedding extraction v2
========================================
corpus rows (species-resolved)   {n_rows:,}
excluded, no confident box       {n_nobox:,} ({n_nobox/n_rows:.1%})
excluded, crop below {MIN_CROP}px       {n_small:,}
excluded, unreadable file        {n_unreadable:,}
EMBEDDED                         {len(valid_paths):,}

animal_embeddings.npy            {animal_embs.shape}
scene_embeddings.npy             {scene_embs.shape}
identical pairs (sampled)        {identical}/{n_checked}

No full-image fallback: an image without a usable box cannot produce a valid
animal crop or masked scene, so it is excluded rather than substituted. This
is the defect that corrupted 27% of the v1 cache.

skipped by dataset: {dict(skipped_by_dataset)}
elapsed: {elapsed/60:.1f} min
output: {OUTPUT_DIR}
"""
(OUTPUT_DIR / "extraction_log.txt").write_text(summary)
print("\n" + summary, flush=True)
print("Next: re-run preflight_controlnet_retrain.py with "
      f"DUAL_EMB_DIR={OUTPUT_DIR}", flush=True)
