"""Pick the Breakfast smoke subset: 32 videos per class from train.json, 2 per class from val.json.

usage (in the folder holding BreakfastII_15fps_qvga_sync.tar.gz, members.txt = `tar tzf` of it, and the
annotation files code/gpu-67/data/breakfast/annotation/{train,val}.json):
    python3 make_subset.py && tar xzf BreakfastII_15fps_qvga_sync.tar.gz -T subset_members.txt
"""
import collections
import json
import random

members = {line.split()[-1] for line in open("members.txt")}


def path(i):
    person, cam, name = i.split("-", 2)
    return f"./BreakfastII_15fps_qvga_sync/{person}/{cam}/{name}.avi"


picked = []
for split, per_class in (("train", 32), ("val", 2)):
    d = json.load(open(f"{split}.json"))
    by = collections.defaultdict(list)
    for i in sorted(d):
        if path(i) in members:
            by[d[i]["class_name"]].append(i)
    rng = random.Random(0)
    sub = {i: d[i] for c in sorted(by) for i in rng.sample(by[c], per_class)}
    json.dump(sub, open(f"subset_{split}.json", "w"), indent=1)
    picked += sub
    print(split, len(d), "found", sum(len(v) for v in by.values()), "subset", len(sub))
open("subset_members.txt", "w").write("\n".join(path(i) for i in picked) + "\n")
