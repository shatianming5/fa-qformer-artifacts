# Extract the members of a remote zip (public HF repo, official endpoint, no token) whose video id is in WANT,
# reading only those members via HTTP Range; zipfile checks each member's CRC-32.
# usage: python3 an_zip.py URL WANT_IDS_TXT OUT_DIR LOG_JSONL
import hashlib, io, json, os, sys, time, urllib.request, zipfile

url, want_f, out, log_f = sys.argv[1:5]
want = {l.strip() for l in open(want_f) if l.strip()}

class RF(io.RawIOBase):
    def __init__(s, url):
        s.url, s.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "dataset-fetch"}), timeout=60)
        s.size = int(r.headers["Content-Length"])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o
        return s.pos
    def readinto(s, b):
        n = min(len(b), s.size - s.pos)
        if n <= 0: return 0
        for attempt in range(10):
            try:
                r = urllib.request.urlopen(urllib.request.Request(s.url, headers={
                    "User-Agent": "dataset-fetch", "Range": f"bytes={s.pos}-{s.pos + n - 1}"}), timeout=120)
                d = r.read(); break
            except Exception as e:
                print("retry", attempt, repr(e), flush=True); time.sleep(min(300, 10 * 2 ** attempt))
        else:
            raise RuntimeError("too many retries")
        b[:len(d)] = d; s.pos += len(d); return len(d)

def vid(name):
    b = os.path.basename(name).rsplit(".", 1)[0]
    return b[2:] if b.startswith("v_") else b

os.makedirs(out, exist_ok=True)
log = open(log_f, "a")
z = zipfile.ZipFile(io.BufferedReader(RF(url), buffer_size=16 << 20))
for i in z.infolist():
    if i.is_dir() or vid(i.filename) not in want: continue
    dst = os.path.join(out, os.path.basename(i.filename))
    if os.path.exists(dst): continue
    sha = hashlib.sha256()
    with z.open(i) as src, open(dst + ".part", "wb") as f:
        while True:
            b = src.read(8 << 20)
            if not b: break
            sha.update(b); f.write(b)
    os.replace(dst + ".part", dst)
    log.write(json.dumps({"member": i.filename, "size": i.file_size, "crc32_ok": True, "sha256": sha.hexdigest()}) + "\n"); log.flush()
print("zip done")
