"""
ZSL-21 - Multi-pair embedding interpolation, v2.

Fix vs. v1: v1 fixed the SCENE embedding to species A's habitat for the
entire row and only interpolated the ANIMAL embedding. v2 interpolates the
SCENE embedding alongside the animal embedding, using the same
slerp_with_magnitude, so habitat transitions in lockstep with identity.
Each species' scene candidate is still filtered for daytime (RGB-channel
std > 8.0) independently for A and B.

EMB_MODE=mean|medoid resolves the mean-vs-medoid question from thesis 2.5.2:
"mean" averages MIN_RECORDS_FOR_CENTROID sampled embeddings; "medoid" picks
the one real sampled embedding with smallest summed cosine distance to all
the others in the sample.

BBOX placement: previously a single FIXED_BBOX was reused for every row,
always the same position. Now each row gets its own randomly placed and
sized box by default (random_bbox()) unless BBOX_OVERRIDE is explicitly set,
so results aren't all being generated at the one placement the model has
seen most during training.

Usage:
    CKPT_DIR=/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2/checkpoint_epoch_125 \
    PAIRS="giraffe,kirk's dik-dik;cheetah,tortoises;black rhinoceros,meerkat;capybara,jaguarundi" \
    N_STEPS=6 EMB_MODE=mean \
    python /home/jovyan/species_interpolation_multi_v2.py

Saves: /home/jovyan/species_interpolation_multi_v2_{EMB_MODE}.png
"""

import os, csv, random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

from diffusers import ControlNetModel, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
import warnings
warnings.filterwarnings("ignore")

CKPT_DIR      = Path(os.environ.get(
    "CKPT_DIR", "/data/bryan-kinane/outputs/controlnet_bioclip_v4_boxcond_v2/checkpoint_epoch_80"))
PAIRS_RAW     = os.environ.get(
    "PAIRS", "gray fox,island fox;bat-eared fox,aardwolf;crab-eating fox,cape fox;fallow deer,red brocket deer")
N_STEPS       = int(os.environ.get("N_STEPS", 6))
BBOX_OVERRIDE = os.environ.get("BBOX_OVERRIDE", "")   # if set, forces this exact bbox for every
                                                       # row; if empty (default), each row gets its
                                                       # own random placement instead of always the
                                                       # same fixed spot
MASTER_CSV    = Path("/data/bryan-kinane/curated_dataset_v4/master_dataset.csv")
DUAL_EMB_DIR  = Path("/data/bryan-kinane/bioclip_embeddings_dual")
SD_MODEL_ID   = "runwayml/stable-diffusion-v1-5"
IMAGE_SIZE    = 512
SEED          = int(os.environ.get("SEED", 42))
MIN_RECORDS_FOR_CENTROID = 20
DAYTIME_STD_THRESHOLD    = 8.0
EMB_MODE      = os.environ.get("EMB_MODE", "mean")   # "mean" or "medoid"

BIOCLIP_DIM, SD_CONTEXT_DIM = 512, 768
PROJ_HIDDEN_DIM = 1536
ANIMAL_SEQ_LEN = SCENE_SEQ_LEN = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); torch.manual_seed(SEED)

PAIRS = [tuple(p.split(",")) for p in PAIRS_RAW.split(";")]

def random_bbox():
    bw = random.uniform(0.22, 0.48)
    bh = random.uniform(0.22, 0.48)
    x = random.uniform(0.0, 1.0 - bw)
    y = random.uniform(0.0, 1.0 - bh)
    return (x, y, bw, bh)

print(f"Device: {device}  |  Pairs: {PAIRS}  |  N_STEPS: {N_STEPS}  |  EMB_MODE: {EMB_MODE}  |  "
      f"BBOX: {'fixed ' + BBOX_OVERRIDE if BBOX_OVERRIDE else 'random per row'}")

def bbox_pixels(bbox, w, h):
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, int(x * w)))
    y1 = max(0, min(h - 1, int(y * h)))
    x2 = max(x1 + 1, min(w, int((x + bw) * w)))
    y2 = max(y1 + 1, min(h, int((y + bh) * h)))
    return x1, y1, x2, y2

def render_box_conditioning(bbox, image_size):
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    if bbox is not None:
        x1, y1, x2, y2 = bbox_pixels(bbox, image_size, image_size)
        ImageDraw.Draw(canvas).rectangle([x1, y1, x2, y2], fill=(255, 255, 255))
    return canvas

def looks_like_daytime(img_pil, threshold=DAYTIME_STD_THRESHOLD):
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    means = arr.reshape(-1, 3).mean(axis=0)
    return means.std() > threshold

def slerp_with_magnitude(a, b, t):
    a_norm, b_norm = a.norm(), b.norm()
    a_dir, b_dir = a / a_norm, b / b_norm
    dot = torch.clamp((a_dir * b_dir).sum(), -1.0, 1.0)
    theta = torch.arccos(dot)
    if theta.abs() < 1e-6:
        dir_t = a_dir
    else:
        rel = (b_dir - a_dir * dot) / (b_dir - a_dir * dot).norm()
        dir_t = a_dir * torch.cos(theta * t) + rel * torch.sin(theta * t)
    mag_t = a_norm * (1 - t) + b_norm * t
    return dir_t * mag_t, torch.rad2deg(theta).item()

print("Loading dual embeddings + records...")
animal_embs_cache = np.load(DUAL_EMB_DIR / "animal_embeddings.npy")
scene_embs_cache  = np.load(DUAL_EMB_DIR / "scene_embeddings.npy")
with open(DUAL_EMB_DIR / "image_paths.txt") as f:
    dual_paths = [line.strip() for line in f.readlines()]
path_to_idx = {p: i for i, p in enumerate(dual_paths)}

records_by_species = {}
with open(MASTER_CSV, newline="") as f:
    for row in csv.DictReader(f):
        if row.get("filter_source") != "annotation":
            continue
        sp = row.get("display_name", "")
        if sp in ("unknown", ""):
            continue
        path = row["image_path"]
        if path in path_to_idx and Path(path).exists():
            records_by_species.setdefault(sp, []).append(row)

all_species = {sp for pair in PAIRS for sp in pair}
for sp in all_species:
    assert sp in records_by_species, f"No records for '{sp}'"

def animal_centroid_for(species, mode=EMB_MODE):
    recs = records_by_species[species]
    sample = random.sample(recs, min(len(recs), MIN_RECORDS_FOR_CENTROID))
    vecs = np.stack([animal_embs_cache[path_to_idx[r["image_path"]]] for r in sample])
    if mode == "mean":
        rep = vecs.mean(axis=0)
    elif mode == "medoid":
        norm = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        dists = 1 - (norm @ norm.T)
        rep = vecs[dists.sum(axis=1).argmin()]
    else:
        raise ValueError(f"Unknown EMB_MODE: {mode}")
    return torch.tensor(rep, dtype=torch.float32)

def daytime_scene_emb_for(species):
    recs = records_by_species[species][:]
    random.shuffle(recs)
    for r in recs:
        try:
            img = Image.open(r["image_path"]).convert("RGB")
        except Exception:
            continue
        if looks_like_daytime(img):
            idx = path_to_idx[r["image_path"]]
            return torch.tensor(scene_embs_cache[idx], dtype=torch.float32)
    print(f"  WARNING: no daytime scene found for '{species}', falling back to random")
    idx = path_to_idx[random.choice(recs)["image_path"]]
    return torch.tensor(scene_embs_cache[idx], dtype=torch.float32)

print("Loading models...")
vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae").to(device)
unet = UNet2DConditionModel.from_pretrained(SD_MODEL_ID, subfolder="unet").to(device)
noise_scheduler = DDPMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")
controlnet = ControlNetModel.from_pretrained(CKPT_DIR / "controlnet").to(device)
vae.eval(); unet.eval(); controlnet.eval()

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

projector = DualBioCLIPProjection().to(device)
projector.load_state_dict(torch.load(CKPT_DIR / "projector.pt", map_location=device))
projector.eval()

cond_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

@torch.no_grad()
def generate(animal_emb, scene_emb, bbox, noise, steps=30):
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

fig, axes = plt.subplots(len(PAIRS), N_STEPS, figsize=(2.6 * N_STEPS, 3.1 * len(PAIRS)))
if len(PAIRS) == 1:
    axes = axes[None, :]

for row, (sp_a, sp_b) in enumerate(PAIRS):
    print(f"\n[{row+1}/{len(PAIRS)}] {sp_a} -> {sp_b}")
    animal_a, animal_b = animal_centroid_for(sp_a), animal_centroid_for(sp_b)
    scene_a, scene_b   = daytime_scene_emb_for(sp_a), daytime_scene_emb_for(sp_b)

    _, animal_angle = slerp_with_magnitude(animal_a, animal_b, torch.tensor(0.5))
    _, scene_angle  = slerp_with_magnitude(scene_a, scene_b, torch.tensor(0.5))
    print(f"  angular separation - animal: {animal_angle:.1f} deg | scene: {scene_angle:.1f} deg")

    row_bbox = tuple(float(x) for x in BBOX_OVERRIDE.split(",")) if BBOX_OVERRIDE else random_bbox()
    print(f"  bbox this row: {tuple(round(v, 2) for v in row_bbox)}")

    noise = torch.randn((1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8), device=device)

    for col, t_val in enumerate(np.linspace(0, 1, N_STEPS)):
        t = torch.tensor(float(t_val))
        emb_animal, _ = slerp_with_magnitude(animal_a, animal_b, t)
        emb_scene, _  = slerp_with_magnitude(scene_a, scene_b, t)
        gen_img = generate(emb_animal, emb_scene, row_bbox, noise)

        ax = axes[row, col]
        ax.imshow(gen_img)
        ax.axis("off")
        if col == 0:
            ax.set_title(f"{sp_a} (t=0)\nD{animal_angle:.0f}deg/{scene_angle:.0f}deg",
                          fontsize=8, pad=8)
        elif col == N_STEPS - 1:
            ax.set_title(f"{sp_b} (t=1)", fontsize=9, pad=8)
        else:
            ax.set_title(f"t={t_val:.2f}", fontsize=9, pad=8)

fig.suptitle(f"Embedding interpolation (v2, EMB_MODE={EMB_MODE}): scene interpolates with species identity\n"
             "(leftmost title per row shows animal/scene angular separation)",
             fontsize=12, fontweight="bold")
fig.subplots_adjust(hspace=0.55, wspace=0.05, top=0.90)
out_path = Path(f"/home/jovyan/species_interpolation_multi_v2_{EMB_MODE}.png")
plt.savefig(out_path, dpi=150, facecolor="white")
print(f"\nSaved: {out_path}")
