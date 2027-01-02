# Keep the YouCook2 caption segments whose video has frames on disk and whose last sampled frame exists.
# The loader (youcook_caption_datasets.py, fps 10) reads frame<int(t*10)+1>.jpg up to t = end_time (train draws
# below int(end*10+1), eval takes int(end*10)), so a segment needs int(end*10)+1 frames. Writes cap_{train,val,test}.json
# (test = the kept val segments: YouCook2's test split has no captions, the recipe scores val) and counts.json.
# usage: python3 -I youcook2_ann.py <original annotation dir> <frames dir> <out dir>
import json, os, sys
src, frames, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
nf = {v: len(os.listdir(os.path.join(frames, v))) for v in os.listdir(frames)}
counts = {}
for s in ("train", "val"):
    a = json.load(open(f"{src}/cap_{s}.json"))
    keep = {k: x for k, x in a.items() if nf.get(x["video"], 0) >= int(min(x["duration"], x["end_time"]) * 10) + 1}
    short = sorted({x["video"] for x in a.values() if 0 < nf.get(x["video"], 0) < int(min(x["duration"], x["end_time"]) * 10) + 1})
    counts[s] = {"segments": len(a), "kept_segments": len(keep), "videos": len({x["video"] for x in a.values()}),
                 "kept_videos": len({x["video"] for x in keep.values()}), "videos_with_too_few_frames": short}
    json.dump(keep, open(f"{out}/cap_{s}.json", "w"))
    if s == "val": json.dump(keep, open(f"{out}/cap_test.json", "w"))
json.dump(counts, open(f"{out}/counts.json", "w"), indent=1)
print(json.dumps({s: {k: (v if not isinstance(v, list) else len(v)) for k, v in c.items()} for s, c in counts.items()}))
