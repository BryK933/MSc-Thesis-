"""ZSL-21 YOLO Condition 1 prep, v3 -- corrected relative-path MD join.
v2 joined on bare basename; island_conservation/orinoquia/swg use Windows
backslash separators so POSIX pathlib never split them -> 0% match, ~18,600
images silently dropped. Basename joins are also unsafe (orinoquia 20,874 /
swg 18,972 duplicate basenames). Join logic lives in md_join.py, which
generate_synthetic_full.py also imports, so Conditions 1 and 2 provably
share one box index.
Split by dataset: train = all but ENA24, val = ENA24, test = Serengeti.
Negatives are allocated per dataset in proportion to that dataset's share of
the positives, so empty frames mirror the composition of the real training
data rather than being dominated by whichever dataset is alphabetically
first (which would let the detector key on scene style instead of absence)."""
import os, random
from pathlib import Path
from collections import defaultdict
from md_join import load_md, load_master_rows, build_box_index

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR","/data/bryan-kinane/outputs/yolo_condition1_full_v3"))
EMPTY_CONF_CEILING = float(os.environ.get("EMPTY_CONF_CEILING", 0.1))
EMPTY_FRACTION     = float(os.environ.get("EMPTY_FRACTION", 0.15))
VAL_DATASET        = os.environ.get("VAL_DATASET", "ena24")
SERENGETI_TEST_DIR = os.environ.get("SERENGETI_TEST_DIR", "")
random.seed(42); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading curated corpus...", flush=True)
rbd = load_master_rows()
n_rows = sum(len(v) for v in rbd.values())
print(f"  {n_rows:,} rows / {len(rbd)} datasets\n", flush=True)
print("Joining MegaDetector boxes (relative-path):", flush=True)
box_by_path, info = build_box_index(rbd, verbose=True)
bad = [d for d,i in info.items() if i["rate"] <= 0.99]
assert not bad, f"Join incomplete for {bad}"
print(f"\nRows with confident box: {len(box_by_path):,}/{n_rows:,} ({len(box_by_path)/n_rows:.2%})", flush=True)

positives = defaultdict(list); pos_by_ds = defaultdict(int); n_no_box = 0
for ds, rows in rbd.items():
    split = "val" if ds == VAL_DATASET else "train"
    for r in rows:
        p = r["image_path"]; bb = box_by_path.get(p)
        if bb is None or not Path(p).exists(): n_no_box += 1; continue
        positives[split].append({"path":p,"dataset":ds,"bbox":bb}); pos_by_ds[ds] += 1
print(f"\nPositives train {len(positives['train']):,} | val {len(positives['val']):,}", flush=True)
print(f"Excluded (no box / missing): {n_no_box:,}", flush=True)

target = {s:int(len(v)*EMPTY_FRACTION/(1-EMPTY_FRACTION)) for s,v in positives.items()}
print("\nEmpty targets: " + " | ".join(f"{s} {n:,}" for s,n in target.items()), flush=True)
pos_paths = {i["path"] for v in positives.values() for i in v}

# Proportional per-dataset quota, then round-robin redistribution of shortfall.
pools = {}
for ds in sorted(rbd):
    root = info[ds]["root"]
    if not root: continue
    _, maxconf = load_md(ds)
    cands = [root + rel for rel,mc in maxconf.items() if mc < EMPTY_CONF_CEILING]
    random.shuffle(cands)
    pools[ds] = cands
    print(f"  [{ds:<24}] empty candidates {len(cands):>9,}", flush=True)

negatives = defaultdict(list)
for split in ("train","val"):
    dss = [d for d in pools if (d == VAL_DATASET) == (split == "val")]
    tot_pos = sum(pos_by_ds[d] for d in dss) or 1
    quota = {d: int(target[split] * pos_by_ds[d] / tot_pos) for d in dss}
    taken = {d: 0 for d in dss}
    for d in dss:
        for full in pools[d]:
            if taken[d] >= quota[d] or len(negatives[split]) >= target[split]: break
            if full in pos_paths or not Path(full).exists(): continue
            negatives[split].append({"path":full,"dataset":d,"bbox":None}); taken[d] += 1
    # redistribute any shortfall round-robin across datasets with candidates left
    idx = {d:0 for d in dss}
    while len(negatives[split]) < target[split] and any(idx[d] < len(pools[d]) for d in dss):
        for d in dss:
            if len(negatives[split]) >= target[split]: break
            while idx[d] < len(pools[d]):
                full = pools[d][idx[d]]; idx[d] += 1
                if full in pos_paths or not Path(full).exists(): continue
                negatives[split].append({"path":full,"dataset":d,"bbox":None}); taken[d] += 1
                break
    print(f"  {split} negatives by dataset: " +
          ", ".join(f"{d}={taken[d]:,}" for d in dss if taken[d]), flush=True)

print("\nWriting YOLO dataset...", flush=True)
per_ds = defaultdict(lambda: defaultdict(int))
for split in ("train","val"):
    items = positives[split] + negatives[split]; random.shuffle(items)
    idir = OUTPUT_DIR/"images"/split; idir.mkdir(parents=True, exist_ok=True)
    ldir = OUTPUT_DIR/"labels"/split; ldir.mkdir(parents=True, exist_ok=True)
    for i,it in enumerate(items):
        src = Path(it["path"])
        di = idir/f"{split}_{i:07d}{src.suffix or '.jpg'}"; dl = ldir/f"{split}_{i:07d}.txt"
        try:
            if di.exists() or di.is_symlink(): di.unlink()
            os.symlink(src.resolve(), di)
        except Exception as e:
            print(f"  WARN symlink {src}: {e}", flush=True); continue
        bb = it["bbox"]
        if bb is not None:
            x,y,w,h = bb
            xc,yc = min(max(x+w/2,0.0),1.0), min(max(y+h/2,0.0),1.0)
            w,h = min(max(w,0.0),1.0), min(max(h,0.0),1.0)
            dl.write_text(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        else: dl.write_text("")
        per_ds[split][it["dataset"]] += 1
    npos = sum(1 for i in items if i["bbox"] is not None)
    print(f"  {split}: {len(items):,} ({npos:,} positive, {len(items)-npos:,} empty)", flush=True)

y = [f"path: {OUTPUT_DIR}","train: images/train","val: images/val"]
if SERENGETI_TEST_DIR: y.append(f"test: {SERENGETI_TEST_DIR}")
y += ["nc: 1","names: ['animal']",""]
(OUTPUT_DIR/"data.yaml").write_text("\n".join(y))

print("\nPer-dataset counts:")
for split in ("train","val"):
    print(f"  {split}:")
    for ds,n in sorted(per_ds[split].items(), key=lambda kv:-kv[1]):
        print(f"    {ds:<26} {n:>8,}")
rec = [d for d in ("island_conservation","orinoquia","swg") if per_ds["train"].get(d,0)>0]
print(f"\nRecovered datasets now in train: {rec}")
print(f"Output: {OUTPUT_DIR}")
