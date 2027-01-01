# One folder of <youtube id>.<ext> symlinks for the 5,800 ActivityNet-QA videos; source order: the shajiayu1 tars,
# then YimuWang missing_files.zip and its test tars and zips, then our own YouTube downloads. Writes sources.json and missing.json.
# usage: python3 an_link.py <activitynet dir>
import json, os, shutil, sys
A = sys.argv[1]
want = [l.strip() for l in open(f"{A}/official/ids_5800.txt") if l.strip()]
split = {v: s for s in ("train", "val", "test") for v in {x["video_name"] for x in json.load(open(f"{A}/official/{s}_q.json"))}}
srcs = [(f"shajiayu1/Activitynet:{p}", f"{A}/rehost/{p}") for p in ("v1-2_train", "v1-2_val", "v1-3_train_val")]
srcs += [("YimuWang/ActivityNet:missing_files.zip", f"{A}/rehost/missing_files")]
srcs += [(f"YimuWang/ActivityNet:{p}", f"{A}/rehost/{p}") for p in ("v1-2_test", "v1-3_test", "missing_files_v1-2_test", "missing_files_v1-3_test")]
srcs += [("youtube (yt-dlp)", f"{A}/videos")]
have = {}
for name, d in srcs:
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".part") or os.path.getsize(f"{d}/{f}") == 0: continue
        b = f.rsplit(".", 1)[0]; v = b[2:] if b.startswith("v_") and b[2:] in split else b
        if v in split and v not in have: have[v] = (name, f"{d}/{f}")
out = f"{A}/videos_rh"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
for v, (_, p) in have.items():
    l = f"{out}/{v}.{p.rsplit('.', 1)[1]}"
    if not os.path.lexists(l): os.symlink(p, l)
cnt = {}
for v, (n, _) in have.items(): cnt[n] = cnt.get(n, 0) + 1
miss = {s: sorted(v for v in want if split[v] == s and v not in have) for s in ("train", "val", "test")}
json.dump({"per_source": cnt, "source_of": {v: n for v, (n, _) in have.items()}}, open(f"{A}/sources.json", "w"), indent=1)
json.dump(miss, open(f"{A}/missing.json", "w"), indent=1)
print("have", len(have), cnt, "missing", {s: len(m) for s, m in miss.items()})
