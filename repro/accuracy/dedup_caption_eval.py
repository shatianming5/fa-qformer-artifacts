# one entry per video for caption eval: the metric reads all references from coco_gt and de-duplicates predictions by
# image_id (captioning.py), so scoring one entry per video gives the same number at 1/20 of the generation cost
import json, sys, os
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for s in ["val", "test"]:
    a = json.load(open(f"{src}/cap_{s}.json"))
    seen, out = set(), {}
    for v in a.values():
        if v["image_id"] not in seen:
            seen.add(v["image_id"]); out[str(len(out))] = v
    json.dump(out, open(f"{dst}/cap_{s}.json", "w"))
    print(s, len(a), "->", len(out))
link = f"{dst}/cap_train.json"
if not os.path.exists(link): os.symlink(os.path.relpath(f"{src}/cap_train.json", dst), link)
