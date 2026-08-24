"""
ZSL-21 -- Multi-checkpoint FID / Precision-Recall / embedding-consistency /
conditioning-fidelity evaluation harness for the ControlNet v4 box-conditioned
model.

For each checkpoint listed, this:
  1. Samples N_SAMPLES real images from the held-out val set (ena24), each
     with its own precomputed animal/scene BioCLIP embeddings and a real
     MegaDetector bounding box.
  2. Regenerates each one conditioned on ITS OWN embeddings + box (a
     reconstruction-style generation task -- the fairest apples-to-apples
     comparison against the corresponding real image).
  3. Computes:
       - FID between the generated set and the real set (fidelity/realism,
         via pytorch-fid's InceptionV3 features)
       - Precision / Recall / Density / Coverage (Kynkaanniemi et al. 2019 /
         Naeem et al. 2020, via the `prdc` package) on the same features --
         precision ~ "do generated images look realistic", recall ~ "does
         the generator cover the real distribution's diversity"
       - Embedding consistency: re-extract BioCLIP animal/scene embeddings
         from each generated image and compare (cosine similarity) to the
         original conditioning embeddings used to generate it
       - *** v3 addition *** Conditioning fidelity: re-run MegaDetector on
         each generated image and check whether it actually detects an
         animal-shaped object, and specifically whether that detection
         overlaps (IoU) with the box we conditioned generation on. This is
         the same methodology the original ControlNet paper (Zhang et al.,
         2023) used to verify their spatial conditioning worked -- they
         re-ran edge/pose detection on generated outputs and compared back
         to the input condition. FID/PRDC/embedding-cosine all measure
         overall realism or identity similarity, but none of them directly
         answer "is there actually a recognisable animal where we asked for
         one" -- this metric does.
  4. Writes one summary CSV (checkpoint_comparison.csv) with all metrics
     across every checkpoint, plus a small qualitative grid of real vs
     generated images per checkpoint for the thesis appendix.

*** ASSUMPTION FLAGGED FOR REVIEW (MegaDetector loading) ***
This uses the public `megadetector` pip package's documented loading path:
    from megadetector.detection.run_detector import load_detector
    detector = load_detector('MDV5A')
    result = detector.generate_detections_one_image(pil_img, "gen.jpg", detection_threshold=0.1)
The `megadetector` package's exact API has had some naming/version churn
over time (older code used `run_detector_batch`, a `TFDetector`/`PTDetector`
class, etc.) -- if `load_detector`/`generate_detections_one_image` don't
match what's installed on your pod, paste the ImportError/AttributeError and
I'll adjust MD_DETECT_ANIMAL below. Everything else in this file (FID, PRDC,
BioCLIP consistency) is unchanged from the version you already ran.

*** ASSUMPTION FLAGGED FOR REVIEW (BioCLIP) ***
BioCLIP re-extraction (embedding-consistency) uses the standard public
loading path: open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip').
This MUST match however animal_embeddings.npy / scene_embeddings.npy were
originally produced for the consistency numbers to be meaningful.

Requires (install once per pod):
    pip install pytorch-fid prdc open_clip_torch megadetector --quiet

Usage:
    CKPT_BASE=/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2 \
    CHECKPOINTS="50,100,125,150,best" \
    N_SAMPLES=200 \
    python eval_controlnet_checkpoints.py
"""
import os, csv, json, zipfile, random, shutil
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw

from diffusers import ControlNetModel, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
import warnings
warnings.filterwarnings("ignore")

# ---- Config ----
CKPT_BASE     = Path(os.environ.get(
    "CKPT_BASE", "/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2"))
CHECKPOINTS   = [c.strip() for c in os.environ.get("CHECKPOINTS", "50,100,125,150,best").split(",") if c.strip()]
MASTER_CSV    = Path(os.environ.get("MASTER_CSV", "/home/jovyan/master_dataset_capped.csv"))
DUAL_EMB_DIR  = Path(os.environ.get("DUAL_EMB_DIR", "/data/bryan-kinane/bioclip_embeddings_dual_v2"))
SD_MODEL_ID   = "runwayml/stable-diffusion-v1-5"
IMAGE_SIZE    = 512
SEED          = int(os.environ.get("SEED", 42))
N_SAMPLES     = int(os.environ.get("N_SAMPLES", 200))
STEPS         = int(os.environ.get("STEPS", 50))
HELD_OUT_DATASET = os.environ.get("HELD_OUT_DATASET", "ena24")
MD_ROOT       = Path("/data/bryan-kinane/megadetector")
MD_CONF       = 0.5
MD_GEN_CONF_THRESHOLD = float(os.environ.get("MD_GEN_CONF_THRESHOLD", 0.2))  # permissive floor for detecting *anything* animal-shaped in generated images
MD_IOU_LOCALIZED_THRESHOLD = float(os.environ.get("MD_IOU_LOCALIZED_THRESHOLD", 0.1))  # min overlap with conditioning box to count as "correctly localized"
N_QUALITATIVE = int(os.environ.get("N_QUALITATIVE", 6))  # example real/gen pairs saved per checkpoint
WORK_DIR      = Path(os.environ.get("WORK_DIR", "/data/bryan-kinane/outputs/controlnet_checkpoint_eval"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

BIOCLIP_DIM, SD_CONTEXT_DIM = 512, 768
PROJ_HIDDEN_DIM = 1536
ANIMAL_SEQ_LEN = SCENE_SEQ_LEN = 64

MD_FILES = {
    "ena24":               "ena24_mdv5a.0.0_results.json.zip",
    "caltech":             "caltech-camera-traps_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.300.json.zip",
    "snapshot_camdeboo":   "snapshot-safari_CDB_mdv5a.0.0_results.json.zip",
    "snapshot_enonkishu":  "snapshot-safari_ENO_mdv5a.0.0_results.json.zip",
    "snapshot_karoo":      "snapshot-safari_KAR_mdv5a.0.0_results.json.zip",
    "snapshot_kgalagadi":  "snapshot-safari_KGA_mdv5a.0.0_results.json.zip",
    "snapshot_kruger":     "snapshot-safari_KRU_mdv5a.0.0_results.json.zip",
    "snapshot_mountain_zebra": "snapshot-safari_MTZ_mdv5a.0.0_results.json.zip",
    "nz_trailcams":        "nz-trailcams_mdv5a.0.0_results.filtered_rde_0.150_0.850_40_0.200.zip",
    "wellington":          "wellington-camera-traps_images_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.200.json.zip",
    "idaho":               "idaho-camera-traps_mdv5a.0.0_results.filtered_rde_0.150_0.850_30_0.200.json.zip",
    "snapshot_safari_2024":"snapshot_safari_2024_lila_mdv5a-rde_0.100_0.850_15_0.200.json.zip",
    "desert_lion":         "desert-lion-camera-traps-2025-09-22-v5a.0.1_detections.zip",
    "nkhotakota":          "nkhotakota-camera-traps-2025-05-21-redwood-v1000.0.0-redwood_detections.filtered.zip",
    "ammonitor":           "ammonitor-camera-traps-2026-06-12-v5a.0.1_detections.filtered.zip",
    "biome_health_mara":   "biome-health-mara-2025-11-11-v1000.0.0-redwood_detections.filtered.zip",
}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bbox_pixels(bbox, w, h):
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, int(x * w))); y1 = max(0, min(h - 1, int(y * h)))
    x2 = max(x1 + 1, min(w, int((x + bw) * w))); y2 = max(y1 + 1, min(h, int((y + bh) * h)))
    return x1, y1, x2, y2


def render_box_conditioning(bbox, image_size):
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    x1, y1, x2, y2 = bbox_pixels(bbox, image_size, image_size)
    ImageDraw.Draw(canvas).rectangle([x1, y1, x2, y2], fill=(255, 255, 255))
    return canvas


def bbox_iou_xywh(box_a, box_b):
    """IoU between two [x, y, w, h] boxes in normalized 0-1 coordinates
    (same format used throughout this project's MegaDetector parsing)."""
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class DualBioCLIPProjection(nn.Module):
    def __init__(self, bioclip_dim=BIOCLIP_DIM, sd_context_dim=SD_CONTEXT_DIM,
                 hidden_dim=PROJ_HIDDEN_DIM, animal_seq=ANIMAL_SEQ_LEN, scene_seq=SCENE_SEQ_LEN):
        super().__init__()
        self.animal_seq = animal_seq
        self.scene_seq = scene_seq
        self.animal_proj = nn.Sequential(
            nn.Linear(bioclip_dim, sd_context_dim), nn.LayerNorm(sd_context_dim), nn.GELU(),
            nn.Linear(sd_context_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, sd_context_dim * animal_seq))
        self.scene_proj = nn.Sequential(
            nn.Linear(bioclip_dim, sd_context_dim), nn.LayerNorm(sd_context_dim), nn.GELU(),
            nn.Linear(sd_context_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, sd_context_dim * scene_seq))

    def forward(self, animal_emb, scene_emb):
        bsz = animal_emb.shape[0]
        a = self.animal_proj(animal_emb).view(bsz, self.animal_seq, -1)
        s = self.scene_proj(scene_emb).view(bsz, self.scene_seq, -1)
        return torch.cat([a, s], dim=1)


# ---- Load val (held-out dataset) records with confident MD bboxes ----
print("Loading dual embeddings + val records...")
animal_embs_cache = np.load(DUAL_EMB_DIR / "animal_embeddings.npy")
scene_embs_cache = np.load(DUAL_EMB_DIR / "scene_embeddings.npy")
with open(DUAL_EMB_DIR / "image_paths.txt") as f:
    dual_paths = [line.strip() for line in f.readlines()]
path_to_idx = {p: i for i, p in enumerate(dual_paths)}

val_records = []
with open(MASTER_CSV, newline="") as f:
    for row in csv.DictReader(f):
        if row.get("filter_source") != "annotation":
            continue
        if row.get("dataset", "") != HELD_OUT_DATASET:
            continue
        path = row["image_path"]
        if path in path_to_idx and Path(path).exists():
            val_records.append(row)

print(f"Loading MegaDetector bboxes for {HELD_OUT_DATASET}...")
zp = MD_ROOT / MD_FILES[HELD_OUT_DATASET]
md_lookup = {}
with zipfile.ZipFile(zp) as z:
    with z.open([n for n in z.namelist() if n.endswith('.json')][0]) as f:
        data = json.load(f)
for img in data.get('images', []):
    fname = Path(img.get('file', '')).name
    best_conf, best_bbox = 0.0, None
    for det in (img.get('detections') or []):
        if str(det.get('category')) != '1':
            continue
        c = det.get('conf', 0.0)
        if c >= MD_CONF and c > best_conf:
            best_conf, best_bbox = c, det.get('bbox')
    if best_bbox:
        md_lookup[fname] = best_bbox

eligible = [r for r in val_records if Path(r["image_path"]).name in md_lookup]
print(f"Val records with confident bbox: {len(eligible):,} / {len(val_records):,}")
random.shuffle(eligible)
sample_records = eligible[:N_SAMPLES]
print(f"Using {len(sample_records)} sampled val images for evaluation.")

# Save real images once (shared across all checkpoints) at consistent size
real_dir = WORK_DIR / "real"
if real_dir.exists():
    shutil.rmtree(real_dir)
real_dir.mkdir(parents=True)
resize_tf = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
for i, r in enumerate(sample_records):
    img = Image.open(r["image_path"]).convert("RGB")
    resize_tf(img).save(real_dir / f"{i:05d}.png")
print(f"Saved {len(sample_records)} real reference images to {real_dir}")

cond_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


@torch.no_grad()
def generate(controlnet, unet, vae, projector, noise_scheduler, animal_emb, scene_emb, bbox, noise, steps=STEPS):
    encoder_hidden_states = projector(animal_emb.unsqueeze(0).to(device), scene_emb.unsqueeze(0).to(device))
    cond_img = render_box_conditioning(bbox, IMAGE_SIZE)
    cond_tensor = cond_tf(cond_img).unsqueeze(0).to(device)
    latents = noise.clone()
    noise_scheduler.set_timesteps(steps)
    latents = latents * noise_scheduler.init_noise_sigma
    for t in noise_scheduler.timesteps:
        down, mid = controlnet(latents, t, encoder_hidden_states=encoder_hidden_states,
                                controlnet_cond=cond_tensor, return_dict=False)
        noise_pred = unet(latents, t, encoder_hidden_states=encoder_hidden_states,
                           down_block_additional_residuals=down,
                           mid_block_additional_residual=mid).sample
        latents = noise_scheduler.step(noise_pred, t, latents).prev_sample
    image = vae.decode(latents / vae.config.scaling_factor).sample
    image = (image.clamp(-1, 1) + 1) / 2
    return transforms.ToPILImage()(image[0].cpu())


def checkpoint_dir_for(tag):
    return CKPT_BASE / ("checkpoint_best" if tag == "best" else f"checkpoint_epoch_{tag}")


# ---- BioCLIP re-extraction for embedding-consistency ----
print("Loading BioCLIP for embedding-consistency re-extraction...")
import open_clip
bioclip_model, _, bioclip_preprocess = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
bioclip_model = bioclip_model.to(device).eval()


@torch.no_grad()
def extract_bioclip_embedding(pil_img):
    x = bioclip_preprocess(pil_img).unsqueeze(0).to(device)
    feat = bioclip_model.encode_image(x)
    return feat[0].cpu().numpy()


# ---- MegaDetector for conditioning-fidelity check (v3 addition, see docstring) ----
print("Loading MegaDetector for conditioning-fidelity check...")
from megadetector.detection.run_detector import load_detector
md_detector = load_detector('MDV5A')


def md_detect_animal(pil_img):
    """Runs MegaDetector on a generated image, returns (best_conf, best_bbox)
    for the highest-confidence animal (category '1') detection, or (0.0, None)
    if nothing was detected. bbox is normalized [x, y, w, h], same format as
    the rest of this project's MegaDetector parsing."""
    result = md_detector.generate_detections_one_image(pil_img, "generated.jpg", detection_threshold=0.05)
    best_conf, best_bbox = 0.0, None
    for det in (result.get('detections') or []):
        if str(det.get('category')) != '1':
            continue
        c = det.get('conf', 0.0)
        if c > best_conf:
            best_conf, best_bbox = c, det.get('bbox')
    return best_conf, best_bbox


# Shared VAE/UNet/scheduler across all checkpoints (only ControlNet + projector differ)
print("Loading shared SD1.5 VAE/UNet/scheduler...")
vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae").to(device).eval()
unet = UNet2DConditionModel.from_pretrained(SD_MODEL_ID, subfolder="unet").to(device).eval()
noise_scheduler = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

results = []

for tag in CHECKPOINTS:
    ckpt_dir = checkpoint_dir_for(tag)
    if not ckpt_dir.exists():
        print(f"  SKIPPING checkpoint '{tag}': {ckpt_dir} not found")
        continue
    print(f"\n=== Checkpoint {tag} ({ckpt_dir}) ===")

    controlnet = ControlNetModel.from_pretrained(ckpt_dir / "controlnet").to(device).eval()
    projector = DualBioCLIPProjection().to(device)
    projector.load_state_dict(torch.load(ckpt_dir / "projector.pt", map_location=device))
    projector.eval()

    gen_dir = WORK_DIR / f"generated_{tag}"
    if gen_dir.exists():
        shutil.rmtree(gen_dir)
    gen_dir.mkdir(parents=True)

    animal_cos_sims, scene_cos_sims = [], []
    md_confidences = []       # best animal-detection confidence per generated image (0.0 if none detected)
    md_detected_flags = []    # 1 if MD_GEN_CONF_THRESHOLD exceeded, else 0
    md_ious = []              # IoU between MD's detected bbox and the conditioning bbox (only when detected)
    md_localized_flags = []   # 1 if IoU exceeds MD_IOU_LOCALIZED_THRESHOLD, else 0
    qual_dir = WORK_DIR / f"qualitative_{tag}"
    qual_dir.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(sample_records):
        idx_emb = path_to_idx[r["image_path"]]
        animal_emb = torch.tensor(animal_embs_cache[idx_emb], dtype=torch.float32)
        scene_emb = torch.tensor(scene_embs_cache[idx_emb], dtype=torch.float32)
        bbox = md_lookup[Path(r["image_path"]).name]

        gen_rng = torch.Generator(device=device).manual_seed(SEED + i)
        noise = torch.randn((1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8), device=device, generator=gen_rng)
        gen_img = generate(controlnet, unet, vae, projector, noise_scheduler, animal_emb, scene_emb, bbox, noise)
        gen_img.save(gen_dir / f"{i:05d}.png")

        gen_animal_emb = extract_bioclip_embedding(gen_img)
        gen_scene_emb = extract_bioclip_embedding(gen_img)
        a_cos = float(np.dot(gen_animal_emb, animal_emb.numpy()) /
                       (np.linalg.norm(gen_animal_emb) * np.linalg.norm(animal_emb.numpy()) + 1e-8))
        s_cos = float(np.dot(gen_scene_emb, scene_emb.numpy()) /
                       (np.linalg.norm(gen_scene_emb) * np.linalg.norm(scene_emb.numpy()) + 1e-8))
        animal_cos_sims.append(a_cos)
        scene_cos_sims.append(s_cos)

        md_conf, md_bbox = md_detect_animal(gen_img)
        md_confidences.append(md_conf)
        md_detected_flags.append(1 if md_conf >= MD_GEN_CONF_THRESHOLD else 0)
        if md_bbox is not None:
            iou = bbox_iou_xywh(md_bbox, bbox)
            md_ious.append(iou)
            md_localized_flags.append(1 if iou >= MD_IOU_LOCALIZED_THRESHOLD else 0)
        else:
            md_ious.append(0.0)
            md_localized_flags.append(0)

        if i < N_QUALITATIVE:
            real_img = Image.open(r["image_path"]).convert("RGB").resize((256, 256))
            gen_small = gen_img.resize((256, 256))
            pair = Image.new("RGB", (512, 256), "white")
            pair.paste(real_img, (0, 0))
            pair.paste(gen_small, (256, 0))
            pair.save(qual_dir / f"pair_{i:02d}.png")

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(sample_records)} generated...")

    # ---- FID ----
    print("  Computing FID...")
    from pytorch_fid import fid_score
    fid_value = fid_score.calculate_fid_given_paths(
        [str(real_dir), str(gen_dir)], batch_size=32, device=device, dims=2048)

    # ---- Precision / Recall / Density / Coverage ----
    print("  Computing Precision/Recall/Density/Coverage...")
    from prdc import compute_prdc
    from pytorch_fid.inception import InceptionV3
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    inception = InceptionV3([block_idx]).to(device).eval()

    def get_inception_features(folder):
        feats = []
        tf = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])
        with torch.no_grad():
            for p in sorted(Path(folder).glob("*.png")):
                img = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                f = inception(img)[0].reshape(-1).cpu().numpy()
                feats.append(f)
        return np.stack(feats)

    real_feats = get_inception_features(real_dir)
    gen_feats = get_inception_features(gen_dir)
    prdc_metrics = compute_prdc(real_features=real_feats, fake_features=gen_feats, nearest_k=5)

    row = dict(
        checkpoint=tag,
        fid=fid_value,
        precision=prdc_metrics["precision"],
        recall=prdc_metrics["recall"],
        density=prdc_metrics["density"],
        coverage=prdc_metrics["coverage"],
        animal_embedding_cosine_sim=float(np.mean(animal_cos_sims)),
        scene_embedding_cosine_sim=float(np.mean(scene_cos_sims)),
        md_detection_rate=float(np.mean(md_detected_flags)),
        md_mean_confidence=float(np.mean(md_confidences)),
        md_localized_rate=float(np.mean(md_localized_flags)),
        md_mean_iou=float(np.mean(md_ious)),
    )
    results.append(row)
    print(f"  Checkpoint {tag}: FID={fid_value:.3f}  P={row['precision']:.3f}  R={row['recall']:.3f}  "
          f"Density={row['density']:.3f}  Coverage={row['coverage']:.3f}  "
          f"AnimalCos={row['animal_embedding_cosine_sim']:.3f}  SceneCos={row['scene_embedding_cosine_sim']:.3f}  "
          f"MD_detect_rate={row['md_detection_rate']:.3f}  MD_localized_rate={row['md_localized_rate']:.3f}  "
          f"MD_mean_iou={row['md_mean_iou']:.3f}")

    del controlnet, projector
    torch.cuda.empty_cache()

# ---- Write summary CSV ----
out_csv = WORK_DIR / "checkpoint_comparison.csv"
with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print(f"\n{'='*70}\nSummary written to {out_csv}\n{'='*70}")
for row in results:
    print(row)
print(f"\nQualitative real/generated pairs saved under {WORK_DIR}/qualitative_<checkpoint>/")
