"""
ZSL-21 -- Build a thesis-ready figure from eval_controlnet_checkpoints.py's
output: a metrics-over-checkpoints chart, plus a qualitative image grid
showing the SAME real photos regenerated at every checkpoint side by side
(so you can see the actual visual progression, not just numbers).

v3 update: adds the conditioning-fidelity metrics (MegaDetector detection
rate, mean confidence, localized rate, mean IoU with the conditioning box)
to the metrics figure alongside FID/PRDC/embedding-consistency.

Requires eval_controlnet_checkpoints.py to have already been run in full --
this reads its outputs (checkpoint_comparison.csv and the generated_<tag>/
folders) rather than doing any new generation itself, so it's cheap/fast
and needs no GPU.

Usage:
    WORK_DIR=/data/bryan-kinane/outputs/controlnet_checkpoint_eval \
    N_GRID_SAMPLES=4 \
    python plot_checkpoint_results.py

Outputs (written under WORK_DIR):
    checkpoint_metrics.png   -- multi-panel line chart across every metric
    checkpoint_progression.png -- grid: one row per sampled real image,
                                 columns = [real, gen@ckpt1, gen@ckpt2, ...]
                                 in the same order as CHECKPOINTS was run
"""
import os
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

WORK_DIR = Path(os.environ.get("WORK_DIR", "/data/bryan-kinane/outputs/controlnet_checkpoint_eval"))
N_GRID_SAMPLES = int(os.environ.get("N_GRID_SAMPLES", 4))
THUMB = 220  # px per cell in the qualitative grid

# ---- Load the metrics CSV ----
csv_path = WORK_DIR / "checkpoint_comparison.csv"
rows = []
with open(csv_path, newline="") as f:
    for row in csv.DictReader(f):
        rows.append(row)

if not rows:
    raise SystemExit(f"No rows found in {csv_path} -- has eval_controlnet_checkpoints.py finished running?")

checkpoints = [r["checkpoint"] for r in rows]

# Only include metrics that are actually present in the CSV -- lets this
# script work whether or not the v3 MegaDetector conditioning-fidelity
# columns exist yet (e.g. if run against an older checkpoint_comparison.csv).
all_possible_metrics = [
    ("fid", "FID (lower = more realistic)"),
    ("precision", "Precision (fidelity)"),
    ("recall", "Recall (diversity/coverage)"),
    ("density", "Density"),
    ("coverage", "Coverage"),
    ("animal_embedding_cosine_sim", "Animal embedding cosine similarity"),
    ("scene_embedding_cosine_sim", "Scene embedding cosine similarity"),
    ("md_detection_rate", "MegaDetector: animal detected (rate)"),
    ("md_mean_confidence", "MegaDetector: mean detection confidence"),
    ("md_localized_rate", "MegaDetector: correctly localized (IoU>=thresh) rate"),
    ("md_mean_iou", "MegaDetector: mean IoU vs conditioning box"),
]
metrics = [(key, title) for key, title in all_possible_metrics if key in rows[0]]

n_cols = 4
n_rows = -(-len(metrics) // n_cols)  # ceil division
fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.2 * n_rows))
axes = axes.flatten()
for i, (key, title) in enumerate(metrics):
    values = [float(r[key]) for r in rows]
    axes[i].plot(checkpoints, values, marker="o", linewidth=2)
    axes[i].set_title(title, fontsize=11)
    axes[i].set_xlabel("Checkpoint")
    axes[i].grid(alpha=0.3)
for j in range(len(metrics), len(axes)):
    axes[j].axis("off")
fig.suptitle("ControlNet v4 -- checkpoint comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
metrics_out = WORK_DIR / "checkpoint_metrics.png"
plt.savefig(metrics_out, dpi=150, facecolor="white", bbox_inches="tight")
print(f"Saved metrics figure: {metrics_out}")
plt.close(fig)

# ---- Qualitative progression grid: same real images across every checkpoint ----
real_dir = WORK_DIR / "real"
n_grid_cols = 1 + len(checkpoints)  # real + one column per checkpoint
grid_w = THUMB * n_grid_cols
grid_h = THUMB * N_GRID_SAMPLES
grid = Image.new("RGB", (grid_w, grid_h), "white")

for row_i in range(N_GRID_SAMPLES):
    real_path = real_dir / f"{row_i:05d}.png"
    if not real_path.exists():
        print(f"  WARNING: {real_path} missing, skipping row {row_i}")
        continue
    real_img = Image.open(real_path).convert("RGB").resize((THUMB, THUMB))
    grid.paste(real_img, (0, row_i * THUMB))

    for col_i, tag in enumerate(checkpoints, start=1):
        gen_path = WORK_DIR / f"generated_{tag}" / f"{row_i:05d}.png"
        if not gen_path.exists():
            print(f"  WARNING: {gen_path} missing, skipping cell (row {row_i}, checkpoint {tag})")
            continue
        gen_img = Image.open(gen_path).convert("RGB").resize((THUMB, THUMB))
        grid.paste(gen_img, (col_i * THUMB, row_i * THUMB))

progression_out = WORK_DIR / "checkpoint_progression.png"
grid.save(progression_out)
print(f"Saved qualitative progression grid: {progression_out}")
print(f"  Columns (left to right): real, {', '.join(f'checkpoint {c}' for c in checkpoints)}")
print(f"  Rows: {N_GRID_SAMPLES} sampled val images, same images in every column")
