"""
ZSL-21 -- the three BioCLIP sense tests of Section 2.3.2, with results.
Bryan Kinane, UCL

THE GAP THIS FILLS
    Section 2.3.2 describes three sense tests and reports no outcome for any of
    them. As written, the reader is shown three well-designed controls and no
    result, which invites the assumption that they failed or were never run.

    All three are recomputable from the cached embeddings. No GPU, no
    generation, a few minutes of numpy.

THE TESTS
    1. INTRA vs INTER SPECIES. Cosine similarity between two images of the same
       species against two images of different species. If BioCLIP encodes
       species at all, intra must exceed inter.

    2. COHESION vs ABUNDANCE. Per-species mean pairwise similarity against the
       number of images that species has. Tests whether rare species embed more
       diffusely, which would matter because interpolating toward a species
       with a poorly defined region produces unreliable conditioning.

    3. WITHIN vs ACROSS DATASET. The control that matters. Same-species pairs
       drawn from the SAME dataset share illumination, background and sensor
       characteristics, so high similarity there is uninterpretable: it could be
       species or it could be camera. Same-species pairs drawn from DIFFERENT
       datasets share only the species. If cross-dataset similarity still
       exceeds the between-species baseline, BioCLIP is encoding biology rather
       than deployment (Beery et al., 2018).

A DISCREPANCY WORTH RESOLVING
    Section 2.3.2 states the tests were run on a subset of ENA24: 8 species, 20
    images each, n = 160. Test 3 compares ACROSS datasets, which cannot be done
    within a single dataset. Either that test used the wider corpus or the
    description is inaccurate. This script computes test 1 both ways -- on an
    ENA24-sized subset and on the full corpus -- so the reported figure can be
    matched to whichever was actually done.

Usage:
    python3 sense_tests.py
    N_PAIRS=200000 python3 sense_tests.py
"""

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT       = Path(os.environ.get("ROOT", "/data/bryan-kinane"))
DUAL_EMB   = Path(os.environ.get("DUAL_EMB_DIR", ROOT / "bioclip_embeddings_dual_v2"))
MASTER_CSV = Path(os.environ.get("MASTER_CSV", ROOT / "curated_dataset_v4/master_dataset.csv"))
FIG        = Path(os.environ.get("FIG", "/home/jovyan/sense_tests.png"))
OUT        = Path(os.environ.get("OUT", ROOT / "outputs/sense_tests.json"))
N_PAIRS    = int(os.environ.get("N_PAIRS", 120000))
SEED       = int(os.environ.get("SEED", 42))
SUBSET_SP  = int(os.environ.get("SUBSET_SPECIES", 8))
SUBSET_IM  = int(os.environ.get("SUBSET_IMAGES", 20))

rng = random.Random(SEED)
np.random.seed(SEED)

print("loading embeddings")
A = np.load(DUAL_EMB / "animal_embeddings.npy").astype(np.float32)
paths = [p.strip() for p in open(DUAL_EMB / "image_paths.txt")]
idx = {p: i for i, p in enumerate(paths)}

# embeddings are already L2-normalised (verified: |v| = 1.0000 +/- 0.0000),
# so cosine similarity is a dot product
norms = np.linalg.norm(A[np.random.choice(len(A), 2000, replace=False)], axis=1)
print(f"  {A.shape[0]:,} x {A.shape[1]}   |v| = {norms.mean():.4f} +/- {norms.std():.4f}")
if abs(norms.mean() - 1.0) > 0.01:
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    print("  (renormalised)")

sp_idx = defaultdict(list)          # species -> [row, ...]
sp_ds_idx = defaultdict(list)       # (species, dataset) -> [row, ...]
ds_of = {}
with open(MASTER_CSV, newline="") as f:
    for r in csv.DictReader(f):
        if r.get("filter_source") != "annotation":
            continue
        s = (r.get("display_name") or "").strip()
        if s in ("unknown", ""):
            continue
        p = r["image_path"]
        if p not in idx:
            continue
        i = idx[p]
        d = r.get("dataset", "")
        sp_idx[s].append(i)
        sp_ds_idx[(s, d)].append(i)
        ds_of[i] = d

species = [s for s in sp_idx if len(sp_idx[s]) >= 2]
print(f"  {len(species):,} species with >= 2 images")

res = {}


def sample_cos(pairs):
    if not pairs:
        return np.array([])
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    return np.einsum("ij,ij->i", A[a], A[b])


# ── TEST 1, full corpus ─────────────────────────────────────────────────────
print("\ntest 1: intra vs inter species")
intra, inter = [], []
for _ in range(N_PAIRS):
    s = rng.choice(species)
    i, j = rng.sample(sp_idx[s], 2)
    intra.append((i, j))
    s1, s2 = rng.sample(species, 2)
    inter.append((rng.choice(sp_idx[s1]), rng.choice(sp_idx[s2])))
ci, ce = sample_cos(intra), sample_cos(inter)
res["test1_full"] = {"intra_mean": float(ci.mean()), "intra_sd": float(ci.std()),
                     "inter_mean": float(ce.mean()), "inter_sd": float(ce.std()),
                     "n": len(ci)}
d = (ci.mean() - ce.mean()) / np.sqrt((ci.var() + ce.var()) / 2)
res["test1_full"]["cohens_d"] = float(d)
print(f"  intra  {ci.mean():.4f} +/- {ci.std():.4f}")
print(f"  inter  {ce.mean():.4f} +/- {ce.std():.4f}")
print(f"  separation  {ci.mean()-ce.mean():+.4f}   Cohen's d = {d:.2f}")

# ── TEST 1, ENA24-sized subset as Section 2.3.2 describes ───────────────────
ena = [s for s in species if len(sp_ds_idx.get((s, "ena24"), [])) >= SUBSET_IM]
if len(ena) >= SUBSET_SP:
    pick = rng.sample(ena, SUBSET_SP)
    sub = {s: rng.sample(sp_ds_idx[(s, "ena24")], SUBSET_IM) for s in pick}
    si, se = [], []
    for s in pick:
        for a in range(SUBSET_IM):
            for b in range(a+1, SUBSET_IM):
                si.append((sub[s][a], sub[s][b]))
    for a in range(len(pick)):
        for b in range(a+1, len(pick)):
            for x in sub[pick[a]]:
                for y in sub[pick[b]]:
                    se.append((x, y))
    csi, cse = sample_cos(si), sample_cos(se)
    res["test1_ena24_subset"] = {
        "species": pick, "images_per_species": SUBSET_IM,
        "intra_mean": float(csi.mean()), "inter_mean": float(cse.mean()),
        "intra_sd": float(csi.std()), "inter_sd": float(cse.std()),
        "n_intra": len(csi), "n_inter": len(cse)}
    print(f"\n  ENA24 subset ({SUBSET_SP} species x {SUBSET_IM} images, "
          f"n = {SUBSET_SP*SUBSET_IM}):")
    print(f"    intra {csi.mean():.4f}   inter {cse.mean():.4f}   "
          f"separation {csi.mean()-cse.mean():+.4f}")
else:
    print(f"\n  (only {len(ena)} ENA24 species have >= {SUBSET_IM} images)")

# ── TEST 2, cohesion vs abundance ───────────────────────────────────────────
print("\ntest 2: cluster cohesion vs image count")
coh, cnt, names = [], [], []
for s in species:
    rows = sp_idx[s]
    if len(rows) < 5:
        continue
    take = rows if len(rows) <= 60 else rng.sample(rows, 60)
    V = A[take]
    G = V @ V.T
    m = (G.sum() - np.trace(G)) / (len(take)*(len(take)-1))
    coh.append(float(m)); cnt.append(len(rows)); names.append(s)
coh, cnt = np.array(coh), np.array(cnt)
r = float(np.corrcoef(np.log10(cnt), coh)[0, 1])
res["test2"] = {"n_species": len(coh), "pearson_r_log_count_vs_cohesion": r,
                "cohesion_mean": float(coh.mean()), "cohesion_sd": float(coh.std())}
print(f"  {len(coh)} species;  mean cohesion {coh.mean():.4f} +/- {coh.std():.4f}")
print(f"  correlation with log10(image count): r = {r:+.3f}")
print(f"  -> {'rarer species embed more diffusely' if r > 0.15 else 'no meaningful relationship: rarity does not degrade embedding cohesion'}")

# ── TEST 3, within vs across dataset ────────────────────────────────────────
print("\ntest 3: same species, within vs across dataset  [the critical control]")
multi = [s for s in species
         if len({d for (sp, d) in sp_ds_idx if sp == s and len(sp_ds_idx[(sp, d)]) >= 2}) >= 2]
print(f"  {len(multi)} species appear in >= 2 datasets with >= 2 images each")

within, across = [], []
for _ in range(N_PAIRS):
    if not multi:
        break
    s = rng.choice(multi)
    ds = [d for (sp, d) in sp_ds_idx if sp == s and len(sp_ds_idx[(sp, d)]) >= 2]
    d1 = rng.choice(ds)
    within.append(tuple(rng.sample(sp_ds_idx[(s, d1)], 2)))
    if len(ds) >= 2:
        a, b = rng.sample(ds, 2)
        across.append((rng.choice(sp_ds_idx[(s, a)]), rng.choice(sp_ds_idx[(s, b)])))
cw, ca = sample_cos(within), sample_cos(across)
res["test3"] = {"n_species_multi_dataset": len(multi),
                "within_dataset_mean": float(cw.mean()), "within_sd": float(cw.std()),
                "across_dataset_mean": float(ca.mean()), "across_sd": float(ca.std()),
                "different_species_mean": float(ce.mean()),
                "n_within": len(cw), "n_across": len(ca)}
print(f"  same species, same dataset      {cw.mean():.4f} +/- {cw.std():.4f}")
print(f"  same species, DIFFERENT dataset {ca.mean():.4f} +/- {ca.std():.4f}")
print(f"  different species (baseline)    {ce.mean():.4f} +/- {ce.std():.4f}")
gap = ca.mean() - ce.mean()
share = gap / max(1e-9, cw.mean() - ce.mean())
res["test3"]["cross_dataset_margin_over_baseline"] = float(gap)
res["test3"]["fraction_of_signal_surviving_dataset_change"] = float(share)
print(f"\n  cross-dataset margin over baseline: {gap:+.4f}")
print(f"  fraction of the species signal surviving a dataset change: {share:.1%}")
print(f"  -> {'species signal survives; BioCLIP encodes biology, not deployment' if gap > 0.02 else 'WARNING: little survives -- similarity may be driven by camera, not species'}")

OUT.write_text(json.dumps(res, indent=2))

# ── figure ──────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

bins = np.linspace(-0.1, 1.0, 90)

# ── single-panel version for the Methods section ────────────────────────────
# Only test 3 needs a figure. Tests 1 and 2 are each a single number and
# belong in the text; a three-panel figure for instrument validation is
# disproportionate in a Methods section.
f1, a1 = plt.subplots(figsize=(7.2, 4.4))
a1.hist(ce, bins=bins, alpha=.50, color="#7a7a7a", density=True,
        label=f"different species  ({ce.mean():.3f})")
a1.hist(ca, bins=bins, alpha=.62, color="#a03020", density=True,
        label=f"same species, across datasets  ({ca.mean():.3f})")
a1.hist(cw, bins=bins, alpha=.48, color="#1f4e79", density=True,
        label=f"same species, same dataset  ({cw.mean():.3f})")
for m, c in ((ce.mean(), "#7a7a7a"), (ca.mean(), "#a03020"), (cw.mean(), "#1f4e79")):
    a1.axvline(m, color=c, ls="--", lw=1.3, alpha=.85)

# annotate the quantity the test exists to produce, in clear space beneath
# the legend rather than across it
y = a1.get_ylim()[1]
a1.set_ylim(0, y*1.28)
yb, ya = y*1.18, y*1.05
# labels sit to the LEFT of the arrows, where the axes are empty; the legend
# occupies the upper right
a1.annotate("", xy=(cw.mean(), yb), xytext=(ce.mean(), yb),
            arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
a1.text(ce.mean()-0.015, yb, f"within dataset  {cw.mean()-ce.mean():.3f}",
        va="center", ha="right", fontsize=8, color="#333333")
a1.annotate("", xy=(ca.mean(), ya), xytext=(ce.mean(), ya),
            arrowprops=dict(arrowstyle="<->", color="#a03020", lw=1.6))
a1.text(ce.mean()-0.015, ya,
        f"across datasets  {gap:.3f}  ({share:.0%})",
        va="center", ha="right", fontsize=8, color="#a03020", fontweight="bold")

a1.set_xlabel("BioCLIP cosine similarity", fontsize=9.5)
a1.set_ylabel("density", fontsize=9.5)
a1.set_xlim(-0.05, 1.0)
a1.legend(fontsize=8, loc="upper right", framealpha=.93)
a1.grid(alpha=.25)
a1.set_title("Does species identity survive a change of deployment?", fontsize=10.5)
f1.tight_layout()
SINGLE = Path(os.environ.get("FIG_SINGLE", "/home/jovyan/sense_test_control.png"))
f1.savefig(SINGLE, dpi=200, bbox_inches="tight")
plt.close(f1)
print(f"single-panel (Methods) -> {SINGLE}")

# ── full three-panel version, kept for the appendix or for inspection ───────
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))

ax[0].hist(ce, bins=bins, alpha=.62, color="#7a7a7a", label=f"different species ({ce.mean():.3f})", density=True)
ax[0].hist(ci, bins=bins, alpha=.62, color="#1f4e79", label=f"same species ({ci.mean():.3f})", density=True)
ax[0].axvline(ce.mean(), color="#7a7a7a", ls="--", lw=1.4)
ax[0].axvline(ci.mean(), color="#1f4e79", ls="--", lw=1.4)
ax[0].set_title(f"(a) Species discrimination\nCohen's d = {d:.2f}", fontsize=10)
ax[0].set_xlabel("cosine similarity", fontsize=9); ax[0].legend(fontsize=7.5)

ax[1].scatter(cnt, coh, s=9, alpha=.4, color="#1f4e79", edgecolors="none")
ax[1].set_xscale("log")
ax[1].set_title(f"(b) Cohesion vs abundance\nr = {r:+.3f}", fontsize=10)
ax[1].set_xlabel("images of that species (log)", fontsize=9)
ax[1].set_ylabel("mean within-species cosine", fontsize=9)
z = np.polyfit(np.log10(cnt), coh, 1)
xs = np.logspace(np.log10(cnt.min()), np.log10(cnt.max()), 50)
ax[1].plot(xs, np.polyval(z, np.log10(xs)), "-", color="#a03020", lw=1.8)

ax[2].hist(ce, bins=bins, alpha=.55, color="#7a7a7a", label=f"different species ({ce.mean():.3f})", density=True)
ax[2].hist(ca, bins=bins, alpha=.62, color="#a03020", label=f"same sp., across datasets ({ca.mean():.3f})", density=True)
ax[2].hist(cw, bins=bins, alpha=.5, color="#1f4e79", label=f"same sp., same dataset ({cw.mean():.3f})", density=True)
ax[2].set_title(f"(c) The control: does species survive\na dataset change?  {share:.0%} of signal retained", fontsize=10)
ax[2].set_xlabel("cosine similarity", fontsize=9); ax[2].legend(fontsize=7)

for a_ in ax:
    a_.grid(alpha=.25)
fig.suptitle("BioCLIP sense tests on the camera trap corpus", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG, dpi=200, bbox_inches="tight")
print(f"\nfigure -> {FIG}\njson   -> {OUT}")
