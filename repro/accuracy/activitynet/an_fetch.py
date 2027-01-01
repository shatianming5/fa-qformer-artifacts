# Stream a split tar.gz (<prefix>_aa, _ab, ...) from a public HF dataset repo (official endpoint, no token),
# check each part's sha256 against the HF API lfs.oid, and keep only the members whose video id is in WANT.
# usage: python3 an_fetch.py REPO REVISION PREFIX WANT_IDS_TXT OUT_DIR LOG_JSONL
import hashlib, json, os, sys, tarfile, time, urllib.request

repo, rev, prefix, want_f, out, log_f = sys.argv[1:7]
want = {l.strip() for l in open(want_f) if l.strip()}
api = json.load(urllib.request.urlopen(urllib.request.Request(
    f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true", headers={"User-Agent": "dataset-fetch"}), timeout=60))
parts = sorted((f for f in api["siblings"] if f["rfilename"][len(prefix):][:1] in ("_", ".") and f["rfilename"].startswith(prefix)), key=lambda f: f["rfilename"])
assert parts, f"no parts for {prefix}"
os.makedirs(out, exist_ok=True)
log = open(log_f, "a")

def vid(name):
    b = os.path.basename(name).rsplit(".", 1)[0]
    return b[2:] if b.startswith("v_") else b

class Stream:
    """File-like over the concatenated parts; resumes a part with a Range request after a network error."""
    def __init__(s):
        s.i, s.off, s.h, s.r = -1, 0, None, None
        s.next_part()
    def next_part(s):
        if s.i >= 0:
            p = parts[s.i]
            got = s.h.hexdigest()
            ok = got == p["lfs"]["sha256"] and s.off == p["size"]
            log.write(json.dumps({"part": p["rfilename"], "size": s.off, "sha256": got, "ok": ok}) + "\n"); log.flush()
            assert ok, f"sha256/size mismatch on {p['rfilename']}"
        s.i += 1
        s.off, s.h, s.r = 0, hashlib.sha256(), None
    def open(s):
        p = parts[s.i]
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{p['rfilename']}"
        h = {"User-Agent": "dataset-fetch"}
        if s.off: h["Range"] = f"bytes={s.off}-"
        s.r = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)
        if s.off: assert s.r.status == 206, "server ignored Range"
    def read(s, n=-1):
        n = 1 << 20 if n is None or n < 0 else n
        while s.i < len(parts):
            for attempt in range(20):
                try:
                    if s.r is None: s.open()
                    b = s.r.read(n)
                    break
                except Exception as e:
                    print(f"{parts[s.i]['rfilename']} @ {s.off}: {e!r}, retry {attempt}", flush=True)
                    s.r = None; time.sleep(min(300, 10 * 2 ** attempt))
            else:
                raise RuntimeError("too many retries")
            if b:
                s.h.update(b); s.off += len(b)
                return b
            s.next_part()
        return b""

kept = 0
st = Stream()
with tarfile.open(fileobj=st, mode="r|gz") as tf:
    for m in tf:
        if not m.isfile() or vid(m.name) not in want:
            continue
        dst = os.path.join(out, os.path.basename(m.name))
        with tf.extractfile(m) as src, open(dst + ".part", "wb") as f:
            sha = hashlib.sha256()
            while True:
                b = src.read(1 << 20)
                if not b: break
                sha.update(b); f.write(b)
        os.replace(dst + ".part", dst)
        kept += 1
        log.write(json.dumps({"member": m.name, "size": m.size, "sha256": sha.hexdigest()}) + "\n"); log.flush()
while st.read():  # tar stops at its end blocks; read the rest so the last part is hashed too
    pass
log.write(json.dumps({"prefix": prefix, "done": True, "kept": kept}) + "\n")
print(prefix, "done, kept", kept)
