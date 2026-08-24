"""
ZSL-21 ControlNet v4 — Bounding-Box Conditioning, Wider/Deeper Projector,
Separate Animal/Scene Loss, Early Stopping — CORRECTED SPLIT
Bryan Kinane, UCL

Same as train_controlnet_v4_boxcond.py, but fixes the train/val split per
Ben's feedback: train and val must be DISTINCT DATASETS, not a random
per-image split across everything pooled together. Previously, all 15
datasets (including ena24) were pooled, shuffled, and sliced 60/20/20 --
meaning ENA24 photos could land in train, val, or test purely by chance,
so validation was never a genuine held-out generalization check.

Corrected split:
  - VAL   = the ENTIRE ena24 dataset, held out of training completely.
  - TRAIN = all other 14 datasets, pooled and shuffled as before.
  - TEST  = not produced by this script (TEST_RATIO removed -- it was defined
    but never actually used to build a real test set in the original script
    anyway). Serengeti is the real, final held-out test set, evaluated
    separately via prepare_serengeti_eval.py.

Everything else (six-point feedback: box conditioning, separate animal/scene
loss, wider/deeper projector, early stopping) is UNCHANGED from
train_controlnet_v4_boxcond.py -- only the data-loading/split section differs.

Launch (fresh run -- the old checkpoints were trained on the wrong split,
so this should NOT resume from them):
    torchrun --nproc_per_node=4 --standalone /home/jovyan/train_controlnet_v4_boxcond_v2.py \
        > /data/bryan-kinane/controlnet_v5_log.txt 2>&1 &
    tail -f /data/bryan-kinane/controlnet_v5_log.txt

Tunable via environment variables:
    MAX_EPOCHS       default 150   (ceiling — early stopping will likely cut this short)
    PATIENCE         default 10    (epochs with no improvement in EITHER val loss before stopping)
    MIN_DELTA        default 0.001 (minimum change to count as "improved")
    ANIMAL_SEQ_LEN   default 64
    SCENE_SEQ_LEN    default 64
    LAMBDA_ANIMAL    default 0.1
    LAMBDA_SCENE     default 0.1
"""

import os
import csv
import json
import random
import zipfile
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torchvision import transforms
from PIL import Image, ImageDraw
import open_clip

from diffusers import (
    ControlNetModel, DDPMScheduler,
    AutoencoderKL, UNet2DConditionModel,
)
from diffusers.optimization import get_cosine_schedule_with_warmup
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────

MASTER_CSV      = Path("/data/bryan-kinane/curated_dataset_v4/master_dataset.csv")
DUAL_EMB_DIR    = Path("/data/bryan-kinane/bioclip_embeddings_dual")
OUTPUT_DIR      = Path("/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MD_ROOT         = Path("/data/bryan-kinane/megadetector")
MD_CONF         = 0.5

SD_MODEL_ID     = "runwayml/stable-diffusion-v1-5"
CONTROLNET_ID   = "lllyasviel/sd-controlnet-canny"   # still used as the starting weights —
                                                       # ControlNet is fully trainable, so it
                                                       # has to relearn what its input means,
                                                       # since it's no longer edges at all.

IMAGE_SIZE      = 512
BATCH_SIZE      = 4
GRAD_ACCUM      = 4
MAX_EPOCHS      = int(os.environ.get("MAX_EPOCHS", 150))
PATIENCE        = int(os.environ.get("PATIENCE", 10))
MIN_DELTA       = float(os.environ.get("MIN_DELTA", 0.001))
LR              = float(os.environ.get("LR", 1e-5))
NUM_WORKERS     = 4
SEED            = 42

BIOCLIP_DIM     = 512
SD_CONTEXT_DIM  = 768
PROJ_HIDDEN_DIM = int(os.environ.get("PROJ_HIDDEN_DIM", 1536))   # deeper — extra hidden layer
ANIMAL_SEQ_LEN  = int(os.environ.get("ANIMAL_SEQ_LEN", 64))
SCENE_SEQ_LEN   = int(os.environ.get("SCENE_SEQ_LEN", 64))

LAMBDA_ANIMAL   = float(os.environ.get("LAMBDA_ANIMAL", 0.1))
LAMBDA_SCENE    = float(os.environ.get("LAMBDA_SCENE", 0.1))

VAL_DATASET     = "ena24"   # per Ben: validation = the full ENA24 dataset, held out of training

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

# ── DDP setup ─────────────────────────────────────────────────────────────────

def setup_ddp():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank       = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
        device  = torch.device(f"cuda:{rank}")
        is_main = (rank == 0)
    else:
        rank, world_size = 0, 1
        device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True
    return rank, world_size, device, is_main

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

rank, world_size, device, is_main = setup_ddp()
log = lambda msg: print(msg, flush=True) if is_main else None

log(f"DDP: rank {rank}/{world_size}, device {device}")
log(f"v4 box-conditioned run (CORRECTED SPLIT): max {MAX_EPOCHS} epochs, patience {PATIENCE}, "
    f"min_delta {MIN_DELTA}")
log(f"Projector: animal_seq={ANIMAL_SEQ_LEN} scene_seq={SCENE_SEQ_LEN} "
    f"hidden={PROJ_HIDDEN_DIM} (total tokens={ANIMAL_SEQ_LEN + SCENE_SEQ_LEN})")

random.seed(SEED + rank)
torch.manual_seed(SEED + rank)

# ── Load MegaDetector bboxes, keyed by (dataset, filename) ───────────────────

log("\nLoading MegaDetector bboxes...")
all_md_bboxes = {}
for ds, fname in MD_FILES.items():
    zp = MD_ROOT / fname
    if not zp.exists():
        continue
    try:
        with zipfile.ZipFile(zp) as z:
            with z.open([n for n in z.namelist() if n.endswith('.json')][0]) as f:
                data = json.load(f)
        n_loaded = 0
        for img in data.get('images', []):
            fname_key = Path(img.get('file', '')).name
            best_conf, best_bbox = 0.0, None
            for det in (img.get('detections') or []):
                if str(det.get('category')) != '1':
                    continue
                c = det.get('conf', 0.0)
                if c >= MD_CONF and c > best_conf:
                    best_conf, best_bbox = c, det.get('bbox')
            if best_bbox:
                all_md_bboxes[(ds, fname_key)] = best_bbox
                n_loaded += 1
        log(f"  [{ds}] {n_loaded:,} bboxes")
    except Exception as e:
        log(f"  WARNING {fname}: {e}")
log(f"Loaded {len(all_md_bboxes):,} bboxes total")

def bbox_pixels(bbox, w, h):
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, int(x * w)))
    y1 = max(0, min(h - 1, int(y * h)))
    x2 = max(x1 + 1, min(w, int((x + bw) * w)))
    y2 = max(y1 + 1, min(h, int((y + bh) * h)))
    return x1, y1, x2, y2

def render_box_conditioning(bbox, image_size):
    """
    A plain black canvas with a single white rectangle at the animal's bbox
    location — no real photo content of any kind. If there's no bbox for
    this image, the canvas stays fully black (no location hint at all).
    """
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    if bbox is not None:
        x1, y1, x2, y2 = bbox_pixels(bbox, image_size, image_size)
        ImageDraw.Draw(canvas).rectangle([x1, y1, x2, y2], fill=(255, 255, 255))
    return canvas

def crop_bbox_region(img_pil, bbox):
    w, h = img_pil.size
    x1, y1, x2, y2 = bbox_pixels(bbox, w, h)
    return img_pil.crop((x1, y1, x2, y2))

def mask_bbox_region(img_pil, bbox):
    w, h = img_pil.size
    x1, y1, x2, y2 = bbox_pixels(bbox, w, h)
    out = img_pil.copy()
    ImageDraw.Draw(out).rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
    return out

# ── Dual BioCLIP Projection — wider + deeper ──────────────────────────────────

class DualBioCLIPProjection(nn.Module):
    def __init__(self, bioclip_dim=BIOCLIP_DIM, sd_context_dim=SD_CONTEXT_DIM,
                 hidden_dim=PROJ_HIDDEN_DIM,
                 animal_seq=ANIMAL_SEQ_LEN, scene_seq=SCENE_SEQ_LEN):
        super().__init__()
        self.animal_seq = animal_seq
        self.scene_seq  = scene_seq

        self.animal_proj = nn.Sequential(
            nn.Linear(bioclip_dim, sd_context_dim),
            nn.LayerNorm(sd_context_dim),
            nn.GELU(),
            nn.Linear(sd_context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, sd_context_dim * animal_seq),
        )
        self.scene_proj = nn.Sequential(
            nn.Linear(bioclip_dim, sd_context_dim),
            nn.LayerNorm(sd_context_dim),
            nn.GELU(),
            nn.Linear(sd_context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, sd_context_dim * scene_seq),
        )

    def forward(self, animal_emb, scene_emb):
        bsz = animal_emb.shape[0]
        a = self.animal_proj(animal_emb).view(bsz, self.animal_seq, -1)
        s = self.scene_proj(scene_emb).view(bsz, self.scene_seq, -1)
        return torch.cat([a, s], dim=1)


# ── Load dual embeddings ──────────────────────────────────────────────────────

log(f"\nLoading dual BioCLIP embeddings from {DUAL_EMB_DIR}...")
animal_embs_cache = np.load(DUAL_EMB_DIR / "animal_embeddings.npy")
scene_embs_cache  = np.load(DUAL_EMB_DIR / "scene_embeddings.npy")
with open(DUAL_EMB_DIR / "image_paths.txt") as f:
    dual_paths = [line.strip() for line in f.readlines()]
path_to_idx = {p: i for i, p in enumerate(dual_paths)}
log(f"Animal embeddings: {animal_embs_cache.shape} | Scene: {scene_embs_cache.shape}")

# ── Load and split records — CORRECTED: distinct datasets, not random ───────
# VAL = the entire ena24 dataset (held out of training completely).
# TRAIN = all other 14 datasets, pooled and shuffled.
# No test split here — Serengeti is the real held-out test set, evaluated
# separately via prepare_serengeti_eval.py.

log(f"\nLoading records — VAL={VAL_DATASET} (held out in full), "
    f"TRAIN=all other datasets (SEED={SEED})...")
train_pool, val_records = [], []
with open(MASTER_CSV, newline="") as f:
    for row in csv.DictReader(f):
        if row.get("filter_source") != "annotation":
            continue
        if row.get("display_name", "") in ("unknown", ""):
            continue
        path = row["image_path"]
        if path not in path_to_idx or not Path(path).exists():
            continue
        if row.get("dataset") == VAL_DATASET:
            val_records.append(row)
        else:
            train_pool.append(row)

random.seed(SEED)
random.shuffle(train_pool)
train_records = train_pool
n_total = len(train_records) + len(val_records)
log(f"Total: {n_total:,} | Train (excl. {VAL_DATASET}): {len(train_records):,} | "
    f"Val ({VAL_DATASET}, held out in full): {len(val_records):,}")

if is_main:
    with open(OUTPUT_DIR / "dataset_split.txt", "w") as f:
        f.write("ControlNet v4 — Box-conditioned, wider/deeper projector (CORRECTED SPLIT)\n")
        f.write(f"Seed: {SEED}\n")
        f.write(f"Val dataset (held out in full): {VAL_DATASET}\n")
        f.write(f"Train: {len(train_records)}\nVal: {len(val_records)}\n")
        f.write("No internal test split — Serengeti is the held-out test set, "
                "evaluated separately.\n")

# ── Dataset — box-render conditioning, no Canny, no masking curriculum ───────

class BoxConditionedDataset(Dataset):
    def __init__(self, records, animal_embs, scene_embs, path_to_idx,
                 image_size, md_bboxes):
        self.records     = records
        self.animal_embs = animal_embs
        self.scene_embs  = scene_embs
        self.path_to_idx = path_to_idx
        self.image_size  = image_size
        self.md_bboxes   = md_bboxes

        self.image_tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        self.cond_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec  = self.records[idx]
        path = rec["image_path"]
        ds   = rec.get("dataset")

        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.image_size, self.image_size))

        bbox = self.md_bboxes.get((ds, Path(path).name))

        # ControlNet's ONLY input: a synthetic box render, never the real photo.
        box_render = render_box_conditioning(bbox, self.image_size)

        img_tensor  = self.image_tf(img)
        cond_tensor = self.cond_tf(box_render)

        emb_idx    = self.path_to_idx[path]
        animal_emb = torch.tensor(self.animal_embs[emb_idx], dtype=torch.float32)
        scene_emb  = torch.tensor(self.scene_embs[emb_idx],  dtype=torch.float32)

        return {
            "pixel_values":              img_tensor,
            "conditioning_pixel_values": cond_tensor,
            "animal_embedding":          animal_emb,
            "scene_embedding":           scene_emb,
            "bbox":                      list(bbox) if bbox is not None else None,
        }


def collate_fn(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "conditioning_pixel_values": torch.stack([b["conditioning_pixel_values"] for b in batch]),
        "animal_embedding": torch.stack([b["animal_embedding"] for b in batch]),
        "scene_embedding": torch.stack([b["scene_embedding"] for b in batch]),
        "bbox": [b["bbox"] for b in batch],
    }


train_dataset = BoxConditionedDataset(
    train_records, animal_embs_cache, scene_embs_cache, path_to_idx, IMAGE_SIZE, all_md_bboxes)
val_dataset = BoxConditionedDataset(
    val_records, animal_embs_cache, scene_embs_cache, path_to_idx, IMAGE_SIZE, all_md_bboxes)

train_sampler = DistributedSampler(
    train_dataset, num_replicas=world_size, rank=rank,
    shuffle=True, seed=SEED) if world_size > 1 else None

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=(train_sampler is None), sampler=train_sampler,
    num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    collate_fn=collate_fn)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True, drop_last=False, collate_fn=collate_fn)

log(f"Train: {len(train_dataset):,} | Val: {len(val_dataset):,}")
log(f"Effective batch: {BATCH_SIZE * world_size * GRAD_ACCUM}")

# ── BioCLIP for the consistency loss ──────────────────────────────────────────

log("\nLoading BioCLIP for embedding consistency loss...")
bioclip_model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
bioclip_model = bioclip_model.to(device)
bioclip_model.eval()
bioclip_model.requires_grad_(False)

bioclip_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                         std=(0.26862954, 0.26130258, 0.27577711)),
])

def extract_generated_embeddings(decoded_imgs, bboxes):
    batch_animal, batch_scene = [], []
    for i in range(decoded_imgs.shape[0]):
        img_pil = transforms.ToPILImage()(decoded_imgs[i].cpu())
        bbox = bboxes[i]
        if bbox is not None:
            animal_crop = crop_bbox_region(img_pil, bbox)
            scene_crop  = mask_bbox_region(img_pil, bbox)
        else:
            animal_crop = img_pil
            scene_crop  = img_pil
        batch_animal.append(bioclip_tf(animal_crop))
        batch_scene.append(bioclip_tf(scene_crop))

    animal_batch = torch.stack(batch_animal).to(device)
    scene_batch  = torch.stack(batch_scene).to(device)

    with torch.no_grad():
        a_feats = bioclip_model.encode_image(animal_batch)
        s_feats = bioclip_model.encode_image(scene_batch)
        a_feats = a_feats / a_feats.norm(dim=-1, keepdim=True)
        s_feats = s_feats / s_feats.norm(dim=-1, keepdim=True)

    return a_feats.float(), s_feats.float()


def compute_losses(pixel_values, cond_values, animal_embs, scene_embs, bboxes,
                    compute_consistency):
    """Shared forward pass + loss computation for train and val."""
    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor

    noise     = torch.randn_like(latents)
    timesteps = torch.randint(
        0, noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],), device=device).long()
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    encoder_hidden_states = projector(animal_embs, scene_embs)

    down, mid = controlnet(
        noisy_latents, timesteps,
        encoder_hidden_states=encoder_hidden_states,
        controlnet_cond=cond_values,
        return_dict=False)

    noise_pred = unet(
        noisy_latents, timesteps,
        encoder_hidden_states=encoder_hidden_states,
        down_block_additional_residuals=down,
        mid_block_additional_residual=mid).sample

    l_diffusion = F.mse_loss(noise_pred.float(), noise.float())

    l_animal = torch.tensor(0.0, device=device)
    l_scene  = torch.tensor(0.0, device=device)
    if compute_consistency:
        with torch.no_grad():
            alpha_prod = noise_scheduler.alphas_cumprod[timesteps]
            alpha_prod = alpha_prod.view(-1, 1, 1, 1).to(device)
            pred_x0    = (noisy_latents - (1 - alpha_prod).sqrt() * noise_pred) / alpha_prod.sqrt()
            pred_x0    = pred_x0.clamp(-1, 1)
            decoded    = vae.decode(pred_x0 / vae.config.scaling_factor).sample
            decoded    = (decoded.clamp(-1, 1) + 1) / 2

        gen_animal_embs, gen_scene_embs = extract_generated_embeddings(decoded, bboxes)
        l_scene  = (1 - F.cosine_similarity(scene_embs,  gen_scene_embs)).mean()
        l_animal = (1 - F.cosine_similarity(animal_embs, gen_animal_embs)).mean()

    return l_diffusion, l_animal, l_scene


# ── Load SD models — fresh, ControlNet from base canny weights ──────────────

log(f"\nLoading SD v1.5 + base ControlNet ({CONTROLNET_ID}) — training from scratch...")

vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae").to(device)
vae.requires_grad_(False)

unet = UNet2DConditionModel.from_pretrained(SD_MODEL_ID, subfolder="unet").to(device)
unet.requires_grad_(False)

controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID).to(device)
controlnet.requires_grad_(True)

noise_scheduler = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

projector = DualBioCLIPProjection().to(device)
projector.requires_grad_(True)

if world_size > 1:
    controlnet = DDP(controlnet, device_ids=[rank], find_unused_parameters=True)
    projector  = DDP(projector,  device_ids=[rank], find_unused_parameters=False)
    raw_cn, raw_proj = controlnet.module, projector.module
else:
    raw_cn, raw_proj = controlnet, projector

n_cn   = sum(p.numel() for p in raw_cn.parameters())
n_proj = sum(p.numel() for p in raw_proj.parameters())
log(f"ControlNet: {n_cn/1e6:.1f}M | Dual projector: {n_proj/1e6:.2f}M "
    f"(animal_seq={ANIMAL_SEQ_LEN}, scene_seq={SCENE_SEQ_LEN}, hidden={PROJ_HIDDEN_DIM})")

# ── Optimiser ─────────────────────────────────────────────────────────────────

trainable    = list(raw_cn.parameters()) + list(raw_proj.parameters())
optimizer    = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-2)
total_steps  = (len(train_loader) // GRAD_ACCUM) * MAX_EPOCHS
lr_scheduler = get_cosine_schedule_with_warmup(
    optimizer=optimizer, num_warmup_steps=200, num_training_steps=total_steps)

# ── Training loop with early stopping ─────────────────────────────────────────

log(f"\nStarting ControlNet v4 (box-conditioned, corrected split) training")
log(f"Loss = L_diffusion + {LAMBDA_ANIMAL} * L_animal + {LAMBDA_SCENE} * L_scene")
log(f"Max epochs: {MAX_EPOCHS} | Patience: {PATIENCE} | Min delta: {MIN_DELTA}")
log(f"{world_size} GPU(s) | Effective batch: {BATCH_SIZE * world_size * GRAD_ACCUM}\n")

history = []   # list of dicts per epoch, for loss_history.txt
best_animal_loss = float("inf")
best_scene_loss  = float("inf")
epochs_no_improve = 0

for epoch in range(MAX_EPOCHS):
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)

    controlnet.train(); projector.train()
    sums = {"diff": 0.0, "animal": 0.0, "scene": 0.0, "total": 0.0}
    optimizer.zero_grad()

    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS} [train]",
                     disable=not is_main)

    for step, batch in enumerate(progress):
        pixel_values = batch["pixel_values"].to(device)
        cond_values  = batch["conditioning_pixel_values"].to(device)
        animal_embs  = batch["animal_embedding"].to(device)
        scene_embs   = batch["scene_embedding"].to(device)
        bboxes       = batch["bbox"]

        compute_consistency = (step % 4 == 0) and (LAMBDA_ANIMAL > 0 or LAMBDA_SCENE > 0)
        l_diffusion, l_animal, l_scene = compute_losses(
            pixel_values, cond_values, animal_embs, scene_embs, bboxes, compute_consistency)

        combined = l_diffusion + LAMBDA_ANIMAL * l_animal + LAMBDA_SCENE * l_scene
        loss = combined / GRAD_ACCUM
        loss.backward()

        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        sums["diff"]   += l_diffusion.item()
        sums["animal"] += l_animal.item()
        sums["scene"]  += l_scene.item()
        sums["total"]  += combined.item()
        if is_main:
            progress.set_postfix(
                l_diff=f"{l_diffusion.item():.4f}",
                l_animal=f"{l_animal.item():.4f}",
                l_scene=f"{l_scene.item():.4f}",
                lr=f"{lr_scheduler.get_last_lr()[0]:.2e}")

    n = len(train_loader)
    train_diff, train_animal, train_scene, train_total = (
        sums["diff"]/n, sums["animal"]/n, sums["scene"]/n, sums["total"]/n)

    # ── Validation — now also computes animal/scene consistency loss ────────
    controlnet.eval(); projector.eval()
    vsums = {"diff": 0.0, "animal": 0.0, "scene": 0.0}
    with torch.no_grad():
        for vstep, batch in enumerate(tqdm(val_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS} [val]",
                                            disable=not is_main)):
            pixel_values = batch["pixel_values"].to(device)
            cond_values  = batch["conditioning_pixel_values"].to(device)
            animal_embs  = batch["animal_embedding"].to(device)
            scene_embs   = batch["scene_embedding"].to(device)
            bboxes       = batch["bbox"]

            compute_consistency = (vstep % 4 == 0)
            l_diffusion, l_animal, l_scene = compute_losses(
                pixel_values, cond_values, animal_embs, scene_embs, bboxes, compute_consistency)

            vsums["diff"]   += l_diffusion.item()
            vsums["animal"] += l_animal.item()
            vsums["scene"]  += l_scene.item()

    nv = len(val_loader)
    val_diff, val_animal, val_scene = vsums["diff"]/nv, vsums["animal"]/nv, vsums["scene"]/nv

    history.append({
        "epoch": epoch + 1,
        "train_diffusion": train_diff, "train_animal": train_animal,
        "train_scene": train_scene, "train_total": train_total,
        "val_diffusion": val_diff, "val_animal": val_animal, "val_scene": val_scene,
    })

    if is_main:
        log(f"Epoch {epoch+1} — train: diff={train_diff:.4f} animal={train_animal:.4f} "
            f"scene={train_scene:.4f} | val: diff={val_diff:.4f} animal={val_animal:.4f} "
            f"scene={val_scene:.4f}")

        with open(OUTPUT_DIR / "loss_history.txt", "w") as f:
            f.write("epoch\ttrain_diffusion\ttrain_animal\ttrain_scene\ttrain_total\t"
                    "val_diffusion\tval_animal\tval_scene\n")
            for h in history:
                f.write(f"{h['epoch']}\t{h['train_diffusion']:.6f}\t{h['train_animal']:.6f}\t"
                        f"{h['train_scene']:.6f}\t{h['train_total']:.6f}\t{h['val_diffusion']:.6f}\t"
                        f"{h['val_animal']:.6f}\t{h['val_scene']:.6f}\n")

        # Periodic checkpoint, same cadence as before
        if (epoch + 1) % 5 == 0:
            ckpt = OUTPUT_DIR / f"checkpoint_epoch_{epoch+1}"
            ckpt.mkdir(parents=True, exist_ok=True)
            raw_cn.save_pretrained(ckpt / "controlnet")
            torch.save(raw_proj.state_dict(), ckpt / "projector.pt")
            log(f"Saved periodic checkpoint to {ckpt}")

        # ── Early stopping — watches val_animal AND val_scene independently ──
        improved = False
        if val_animal < best_animal_loss - MIN_DELTA:
            best_animal_loss = val_animal
            improved = True
        if val_scene < best_scene_loss - MIN_DELTA:
            best_scene_loss = val_scene
            improved = True

        if improved:
            epochs_no_improve = 0
            best_ckpt = OUTPUT_DIR / "checkpoint_best"
            best_ckpt.mkdir(parents=True, exist_ok=True)
            raw_cn.save_pretrained(best_ckpt / "controlnet")
            torch.save(raw_proj.state_dict(), best_ckpt / "projector.pt")
            with open(best_ckpt / "best_info.txt", "w") as f:
                f.write(f"epoch: {epoch+1}\nval_animal: {val_animal:.6f}\n"
                        f"val_scene: {val_scene:.6f}\nval_diffusion: {val_diff:.6f}\n")
            log(f"New best (val_animal={best_animal_loss:.4f}, "
                f"val_scene={best_scene_loss:.4f}) — saved checkpoint_best")
        else:
            epochs_no_improve += 1
            log(f"No improvement in val_animal or val_scene for "
                f"{epochs_no_improve}/{PATIENCE} epochs")

    # Broadcast early-stop decision to all ranks so DDP doesn't hang
    stop_flag = torch.tensor(
        [1.0 if (is_main and epochs_no_improve >= PATIENCE) else 0.0], device=device)
    if world_size > 1:
        dist.broadcast(stop_flag, src=0)
    if stop_flag.item() > 0:
        log(f"\nEarly stopping triggered at epoch {epoch+1}: neither val_animal nor "
            f"val_scene improved by more than {MIN_DELTA} for {PATIENCE} consecutive epochs.")
        break

if is_main:
    log("\nTraining complete.")
    log(f"Best val_animal: {best_animal_loss:.4f} | Best val_scene: {best_scene_loss:.4f}")
    log(f"Outputs: {OUTPUT_DIR}")
    log(f"Use {OUTPUT_DIR}/checkpoint_best for evaluation/generation.")

cleanup_ddp()
