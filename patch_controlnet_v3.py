"""
ZSL-21 -- Patch train_controlnet_v4_boxcond_v2.py -> v3
Bryan Kinane, UCL

Applies six targeted edits and refuses to write anything unless every one
matches exactly once. A verified patch rather than a rewrite, because the
training script is ~700 lines and only these six places are wrong.

WHAT IS WRONG IN v2
    1. MD_FILES lists only 16 of the 24 datasets. island_conservation,
       orinoquia, swg, missouri, channel_islands, seattleish, unsw_predators
       and wsu_lynx are absent entirely, so no box was ever looked up for them.
    2. The lookup that does run is keyed on Path(f).name. Three datasets use
       Windows backslashes, which POSIX pathlib does not split, so those
       lookups matched nothing even where the file was listed.
    3. Images with no box are kept and conditioned on a fully black canvas
       (render_box_conditioning returns an empty canvas when bbox is None).
       Combined with 1 and 2 this taught the model "no box -> put an animal
       anywhere", degrading the spatial control the whole pipeline rests on.
    4. It reads the pre-correction master CSV and the v1 embedding cache, 27%
       of which has identical animal and scene vectors.

WHAT v3 DOES
    - Sources boxes from md_join (all 24 datasets, relative-path matching).
    - EXCLUDES images without a confident box from both train and val, so no
      blank conditioning canvas is ever produced. This is forced rather than
      chosen: an image with no box has no valid animal crop and no valid
      masked scene, so it cannot supply the dual embeddings the architecture
      requires.
    - Reads master_dataset_corrected.csv and the v2 embedding cache.

Everything else -- architecture, projector dims, losses, LR, schedule, DDP,
early stopping, checkpointing -- is untouched.

Usage:
    python3 /home/jovyan/patch_controlnet_v3.py
    # writes /home/jovyan/train_controlnet_v4_boxcond_v3.py
"""

import re, sys
from pathlib import Path

SRC = Path("/home/jovyan/train_controlnet_v4_boxcond_v2.py")
DST = Path("/home/jovyan/train_controlnet_v4_boxcond_v3.py")
NEW_CSV = '"/home/jovyan/master_dataset_cappapped.csv"'   # re-capped: 9 taxa exceeded 1,000 after label recovery   # re-capped: 9 taxa exceeded 1,000 after label recovery
NEW_EMB = '"/data/bryan-kinane/bioclip_embeddings_dual_v2"'

if not SRC.exists():
    sys.exit(f"Source not found: {SRC}")
src = SRC.read_text()
orig_len = len(src)
applied = []


def sub(label, pattern, repl, flags=0, expect=1):
    global src
    new, n = re.subn(pattern, repl, src, flags=flags)
    if n != expect:
        sys.exit(f"ABORT [{label}] matched {n} times, expected {expect}. "
                 "The source differs from what this patch assumes -- "
                 "do not proceed without checking.")
    src = new
    applied.append(f"{label} ({n})")


# 1 ── corrected corpus
sub("MASTER_CSV -> corrected",
    r'MASTER_CSV\s*=\s*Path\([^)]*\)',
    f'MASTER_CSV      = Path({NEW_CSV})')

# 2 ── v2 embedding cache
sub("DUAL_EMB_DIR -> v2",
    r'DUAL_EMB_DIR\s*=\s*Path\([^)]*\)',
    f'DUAL_EMB_DIR    = Path({NEW_EMB})')

# 2b ── separate output directory. Without this the retrain overwrites
#       checkpoint_epoch_150, which produced the existing synthetic set and is
#       the fallback if the retrain is not finished in time.
sub("OUTPUT_DIR -> v3",
    r'OUTPUT_DIR\s*=\s*Path\("([^"]*)controlnet_bioclip_v4_boxcond_v2"\)',
    r'OUTPUT_DIR      = Path("\1controlnet_bioclip_v4_boxcond_v3")')

# 2b ── separate output directory. Without this the retrain overwrites
#       checkpoint_epoch_150, which produced the existing synthetic set and is
#       the fallback if the retrain is not finished in time.
sub("OUTPUT_DIR -> v3",
    r'OUTPUT_DIR\s*=\s*Path\("([^"]*)controlnet_bioclip_v4_boxcond_v2"\)',
    r'OUTPUT_DIR      = Path("\1controlnet_bioclip_v4_boxcond_v3")')

# 3 ── neutralise the incomplete, basename-keyed MD_FILES dict
sub("MD_FILES -> empty",
    r'MD_FILES = \{.*?\n\}',
    'MD_FILES = {}   # v3: superseded by md_join (see patch note below)',
    flags=re.DOTALL)

# 4 ── build the real index from md_join, immediately after the (now no-op) loop
sub("insert md_join box index",
    r'(log\(f"Loaded \{len\(all_md_bboxes\):,\} bboxes total"\))',
    r'''\1

# ── v3: authoritative box index ───────────────────────────────────────────────
# md_join matches on full relative paths with separators normalised, and covers
# all 24 datasets. v2 keyed on Path(f).name over 16 datasets, which silently
# produced no box for island_conservation, orinoquia, swg, missouri and
# channel_islands. all_md_bboxes is replaced wholesale and is now keyed by
# ABSOLUTE image path.
from md_join import load_master_rows, build_box_index

log("\\nv3: rebuilding box index via md_join (relative-path matching)...")
_rows_by_ds = load_master_rows(MASTER_CSV)
all_md_bboxes, _join_info = build_box_index(_rows_by_ds, verbose=is_main)
_bad = [d for d, i in _join_info.items() if i["rate"] <= 0.99]
assert not _bad, f"Join incomplete for {_bad} -- refusing to train on a partial index."
log(f"v3: {len(all_md_bboxes):,} images with a confident box "
    f"across {len(_join_info)} datasets")''')

# 5 ── exclude images without a box (no blank conditioning canvas, ever)
sub("exclude boxless records",
    r'(        if path not in path_to_idx or not Path\(path\)\.exists\(\):\n            continue\n)',
    r'''\1        if path not in all_md_bboxes:
            # v3: no confident box -> cannot render a conditioning rectangle and
            # cannot produce valid dual embeddings. Excluded rather than fed in
            # with a blank canvas, which is what degraded the v2 run.
            continue
''')

# 6 ── dataset lookup now keyed by absolute path
sub("bbox lookup -> absolute path",
    r'bbox = self\.md_bboxes\.get\(\(ds, Path\(path\)\.name\)\)',
    'bbox = self.md_bboxes.get(path)   # v3: keyed by absolute path')

# ── header note ──────────────────────────────────────────────────────────────
src = src.replace(
    '"""', '''"""
ControlNet v4 box-conditioned -- v3 (PATCHED)

Generated by patch_controlnet_v3.py. Differences from v2:
  * boxes sourced via md_join: all 24 datasets, full relative-path matching
    (v2 used Path(f).name over 16 datasets and silently found none for
     island_conservation, orinoquia, swg, missouri, channel_islands)
  * images without a confident box are EXCLUDED, so no training sample is
    ever conditioned on a blank canvas (v2: ~23%+ of samples were)
  * reads master_dataset_corrected.csv and bioclip_embeddings_dual_v2

Architecture, losses, optimiser, schedule, DDP and checkpointing unchanged.
''', 1)

DST.write_text(src)

print("Patched successfully:")
for a in applied:
    print(f"  - {a}")
print(f"\n  {SRC.name} ({orig_len:,} chars) -> {DST.name} ({len(src):,} chars)")
print(f"\nWritten: {DST}")
print("""
Before launching, confirm in the new file:
  grep -n "md_join\\|all_md_bboxes.get(path)\\|not in all_md_bboxes" """ + str(DST) + """
and check the startup log reports ~107,000 training images with 100% join.
""")
