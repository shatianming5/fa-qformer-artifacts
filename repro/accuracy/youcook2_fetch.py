# Fetch the YouCook2 train/val videos from two public HF re-hosts (official endpoint, no token or cookie: urllib
# never reads ~/.cache/huggingface/token), first repo wins; check each file's sha256 against the API's lfs.oid.
# HF_BASE may point at a public mirror (e.g. https://hf-mirror.com); hashes still come from the official API json.
# usage: python3 -I yc_fetch.py SPLITS_JSON API_A.json API_B.json OUT_DIR LOG_JSONL ; rerun resumes (skips verified files)
import hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
splits, apiA, apiB, out, logf = sys.argv[1:6]
BASE = os.environ.get("HF_BASE", "https://huggingface.co")
sp = json.load(open(splits)); want = {v: s for s in ("train", "val") for v in sp[s]}
src = {}
for api in (apiB, apiA):  # A last so it overrides B
    d = json.load(open(api)); rid = d["id"]; rev = d["sha"]
    for f in d["siblings"]:
        n = f["rfilename"]
        if n.endswith(".mp4") and f.get("lfs") and os.path.basename(n)[:-4] in want:
            src[os.path.basename(n)[:-4]] = (rid, rev, n, f["lfs"]["sha256"], f["lfs"]["size"])
os.makedirs(out, exist_ok=True)
done = set()
if os.path.exists(logf):
    done = {json.loads(l)["id"] for l in open(logf) if '"ok": true' in l}
log = open(logf, "a")
def get(v):
    rid, rev, n, sha, size = src[v]; dst = f"{out}/{v}.mp4"
    if v in done and os.path.getsize(dst) == size: return
    for a in range(8):
        try:
            h = hashlib.sha256(); tmp = dst + ".part"
            r = urllib.request.urlopen(urllib.request.Request(f"{BASE}/datasets/{rid}/resolve/{rev}/{n}", headers={"User-Agent": "dataset-fetch"}), timeout=120)
            with open(tmp, "wb") as o:
                while b := r.read(1 << 20): h.update(b); o.write(b)
            ok = h.hexdigest() == sha and os.path.getsize(tmp) == size
            if ok: os.replace(tmp, dst)
            log.write(json.dumps({"id": v, "split": want[v], "repo": rid, "revision": rev, "file": n, "size": size, "sha256": h.hexdigest(), "ok": ok}) + "\n"); log.flush()
            if ok: return
        except Exception as e:
            print(v, repr(e), "retry", a, flush=True)
        time.sleep(min(300, 10 * 2 ** a))
with ThreadPoolExecutor(4) as ex: list(ex.map(get, sorted(src)))
miss = {s: sorted(v for v in sp[s] if v not in src) for s in ("train", "val")}
json.dump(miss, open(os.path.join(os.path.dirname(logf), "yc_missing.json"), "w"), indent=1)
print("have", {s: sum(1 for v in sp[s] if v in src) for s in ("train", "val")}, "of", {s: len(sp[s]) for s in ("train", "val")}, "YC_FETCH_DONE", flush=True)
