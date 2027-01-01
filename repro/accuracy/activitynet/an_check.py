# frames on disk vs ffprobe duration x 10 for every linked video; lists folders off by more than 2% + 10 frames
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
A = sys.argv[1]
def one(f):
    v = f.rsplit(".", 1)[0]
    try:
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  f"{A}/videos_rh/{f}"], capture_output=True, text=True, timeout=120).stdout.strip())
    except Exception:
        d = -1
    n = len(os.listdir(f"{A}/frames/{v}")) if os.path.isdir(f"{A}/frames/{v}") else 0
    return v, d, n
rows = list(ThreadPoolExecutor(32).map(one, sorted(os.listdir(f"{A}/videos_rh"))))
bad = [r for r in rows if r[2] == 0 or r[1] < 0 or abs(r[2] - 10 * r[1]) > 0.02 * 10 * r[1] + 10]
print(json.dumps({"videos": len(rows), "frames_total": sum(r[2] for r in rows), "bad": bad}, indent=1))
