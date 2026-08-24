"""
ZSL-21 -- Generate a batch of fresh reconstruction-style samples from one
checkpoint (default: checkpoint_best), for quick qualitative inspection.

Same reconstruction-style approach as eval_controlnet_checkpoints.py (each
sample uses ITS OWN real animal/scene embeddings + real MegaDetector box --
the fairest apples-to-apples comparison against a real photo), but skips all
the FID/PRDC/BioCLIP-consistency/MegaDetector metric computation, so it's
fast and just gives you a pile of real-vs-generated image pairs to look at.

Usage:
    CKPT_DIR=/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2/checkpoint_best \
    N_SAMPLES=20 STEPS=50 SEED=42 \
    python generate_batch_samples.py

Saves (under OUT_DIR, default /home/jovyan/batch_samples/):
    pair_00.png ... pair_NN.png   -- real (left) | generated (right), 512x512 each
    contact_sheet.png             -- all pairs stacked into one grid image
"""
import os, csv, json, zipfile, random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageDraw

from diffusers import ControlNetModel, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
import warnings
warnings.filterwarnings("ignore")

CKPT_DIR     = Path(os.environ.get(
    "CKPT_DIR", "/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2/checkpoint_best"))
MASTER_CSV   = Path("/data/bryan-kinane/curated_dataset_v4/master_dataset.csv")
DUAL_EMB_DIR = Path("/data/bryan-kinane/bioclip_embeddings_dual")
SD_MODEL_ID  = "runwayml/stable-diffusion-v1-5"
IMAGE_SIZE   = 512
SEED         = int(os.environ.get("SEED", 42))
N_SAMPLES    = int(os.environ.get("N_SAMPLES", 20))
STEPS        = int(os.environ.get("STEPS", 50))
HELD_OUT_DATASET = os.environ.get("HELD_OUT_DATASET", "ena24")
MD_ROOT      = Path("/data/bryan-kinane/megadetector")
MD_CONF      = 0.5
OUT_DIR      = Path(os.environ.get("OUT_DIR", "/home/jovyan/batch_samples"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
MIN_BOX = float(os.environ.get("MIN_BOX", 0.0))
if MIN_BOX > 0:
    _n = len(eligible)
    eligible = [r for r in eligible
                if (lambda b: b[2] * b[3])(md_lookup[Path(r["image_path"]).name]) >= MIN_BOX]
    print(f"MIN_BOX {MIN_BOX:.0%} of frame: {len(eligible)} of {_n} records retained")
print(f"Val records with confident bbox: {len(eligible):,} / {len(val_records):,}")
random.shuffle(eligible)
sample_records = eligible[:N_SAMPLES]
print(f"Using {len(sample_records)} sampled val images.")

print(f"Loading generation model from {CKPT_DIR}...")
vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae").to(device).eval()
unet = UNet2DConditionModel.from_pretrained(SD_MODEL_ID, subfolder="unet").to(device).eval()
noise_scheduler = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")
controlnet = ControlNetModel.from_pretrained(CKPT_DIR / "controlnet").to(device).eval()
projector = DualBioCLIPProjection().to(device)
projector.load_state_dict(torch.load(CKPT_DIR / "projector.pt", map_location=device))
projector.eval()

cond_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
resize_tf = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))


@torch.no_grad()
def generate(animal_emb, scene_emb, bbox, noise, steps=STEPS):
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


pairs = []
for i, r in enumerate(sample_records):
    idx_emb = path_to_idx[r["image_path"]]
    animal_emb = torch.tensor(animal_embs_cache[idx_emb], dtype=torch.float32)
    scene_emb = torch.tensor(scene_embs_cache[idx_emb], dtype=torch.float32)
    bbox = md_lookup[Path(r["image_path"]).name]

    gen_rng = torch.Generator(device=device).manual_seed(SEED + i)
    noise = torch.randn((1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8), device=device, generator=gen_rng)
    gen_img = generate(animal_emb, scene_emb, bbox, noise)

    real_img = resize_tf(Image.open(r["image_path"]).convert("RGB"))
    pair = Image.new("RGB", (IMAGE_SIZE * 2, IMAGE_SIZE), "white")
    pair.paste(real_img, (0, 0))
    pair.paste(gen_img, (IMAGE_SIZE, 0))
    pair.save(OUT_DIR / f"pair_{i:02d}.png")
    pairs.append(pair)
    print(f"  [{i+1}/{len(sample_records)}] {r['image_path']} -> pair_{i:02d}.png")

# Contact sheet: stack all pairs into one grid, a few per row
n_cols = 3
n_rows = -(-len(pairs) // n_cols)
thumb_w, thumb_h = 400, 200
sheet = Image.new("RGB", (thumb_w * n_cols, thumb_h * n_rows), "white")
for i, pair in enumerate(pairs):
    thumb = pair.resize((thumb_w, thumb_h))
    row, col = divmod(i, n_cols)
    sheet.paste(thumb, (col * thumb_w, row * thumb_h))
sheet_path = OUT_DIR / "contact_sheet.png"
sheet.save(sheet_path)

print(f"\nSaved {len(pairs)} pairs + contact sheet to {OUT_DIR}")
print(f"Contact sheet: {sheet_path}")
