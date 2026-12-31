"""Sort videos into Table 8's five types by measured motion, shot-cut rate and speech, with the pre-registered rules
of classification_rules.json (thresholds are percentiles of the classified population, written out with the result).

    python repro/analysis/classify_videos.py --videos <dir of <id>.<ext>> [--audio-dir <dir of <id>.<ext>>] \
        --ids code/gpu-67/data/lvu/annotation/val.json --out repro/analysis/results [--workers 32]

--ids: a JSON object (its keys) or list, or a text file of one id per line; default: every file in --videos.
--audio-dir: audio downloaded separately (yt-dlp -f ba), used when the video file has no audio stream.
Writes OUT/video_categories.csv, OUT/classification_thresholds.json, OUT/category_counts.json, OUT/missing_videos.txt.
Dependencies: av (PyAV, bundles ffmpeg), webrtcvad-wheels, numpy, matplotlib (HSV conversion).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

RULES_PATH = Path(__file__).resolve().parent / "classification_rules.json"
CATEGORIES = ("Action-heavy", "Dialog-heavy", "Scene-transition", "Static-scene")
MIXED = "Mixed-content"
FIELDS = ("video_id", "duration_s", "frames_sampled", "motion", "cut_rate", "speech_ratio", "audio", "rules_fired", "category")


def hsv_hist(rgb, bins):
    from matplotlib.colors import rgb_to_hsv

    hsv = rgb_to_hsv(rgb / 255.0).reshape(-1, 3)
    idx = [np.minimum((hsv[:, c] * b).astype(int), b - 1) for c, b in enumerate(bins)]
    h = np.bincount(np.ravel_multi_index(idx, bins), minlength=int(np.prod(bins))).astype(float)
    return h / h.sum()


def speech_ratio(pcm, rate, f):
    import webrtcvad

    vad = webrtcvad.Vad(f["vad_aggressiveness"])
    step = rate * f["vad_frame_ms"] // 1000 * 2  # bytes of s16 mono
    chunks = [pcm[i:i + step] for i in range(0, len(pcm) - step + 1, step)]
    return sum(vad.is_speech(c, rate) for c in chunks) / len(chunks) if chunks else float("nan")


def features(video, audio_file, f):
    """{duration_s, frames_sampled, motion, cut_rate, speech_ratio, audio} of one video."""
    import av

    rate = 16000
    width, height = f["frame_size"]
    frames, next_t, last_t = [], 0.0, 0.0
    pcm = bytearray()
    with av.open(str(video)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        streams = [vs] + ([c.streams.audio[0]] if c.streams.audio and audio_file is None else [])
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for packet in c.demux(*streams):
            for frame in packet.decode():
                if packet.stream.type == "audio":
                    pcm += b"".join(r.to_ndarray().tobytes() for r in resampler.resample(frame))
                    continue
                if frame.pts is None:
                    continue
                t = float(frame.pts * vs.time_base)
                last_t = max(last_t, t)
                if t + 1e-6 >= next_t:
                    frames.append(frame.reformat(width=width, height=height, format="rgb24").to_ndarray())
                    next_t += 1.0 / f["sample_fps"]
        has_audio = len(streams) > 1
        duration = c.duration / av.time_base if c.duration else last_t
    if audio_file is not None:
        with av.open(str(audio_file)) as c:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            for frame in c.decode(audio=0):
                pcm += b"".join(r.to_ndarray().tobytes() for r in resampler.resample(frame))
        has_audio = True

    rgb = np.stack(frames).astype(np.float32)
    gray = rgb.mean(axis=-1) / 255.0
    hists = np.stack([hsv_hist(x, f["cut_hist_bins"]) for x in rgb])
    cut = 0.5 * np.abs(np.diff(hists, axis=0)).sum(axis=1) > f["cut_threshold"]
    diffs = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
    return {
        "duration_s": duration,
        "frames_sampled": len(frames),
        "motion": float(diffs[~cut].mean()) if (~cut).any() else 0.0,
        "cut_rate": float(cut.sum() / (duration / 60.0)),
        "speech_ratio": speech_ratio(bytes(pcm), rate, f) if has_audio else float("nan"),
        "audio": int(has_audio),
    }


def classify(rows, rules):
    """Adds rules_fired and category to each row; returns the thresholds used."""
    hi, lo = rules["high_percentile"], rules["low_percentile"]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    motion, cuts, speech = col("motion"), col("cut_rate"), col("speech_ratio")
    voiced = speech[~np.isnan(speech)]
    th = {
        f"motion_P{hi}": float(np.percentile(motion, hi)),
        f"motion_P{lo}": float(np.percentile(motion, lo)),
        f"cut_rate_P{hi}": float(np.percentile(cuts, hi)),
        f"cut_rate_P{lo}": float(np.percentile(cuts, lo)),
        f"speech_ratio_P{hi}": float(np.percentile(voiced, hi)) if len(voiced) else None,
        "videos": len(rows),
        "videos_with_audio": int(len(voiced)),
    }
    for r in rows:
        fired = {
            "Action-heavy": r["motion"] >= th[f"motion_P{hi}"],
            "Dialog-heavy": th[f"speech_ratio_P{hi}"] is not None and not np.isnan(r["speech_ratio"])
            and r["speech_ratio"] >= th[f"speech_ratio_P{hi}"],
            "Scene-transition": r["cut_rate"] >= th[f"cut_rate_P{hi}"],
            "Static-scene": r["motion"] <= th[f"motion_P{lo}"] and r["cut_rate"] <= th[f"cut_rate_P{lo}"],
        }
        names = [c for c in CATEGORIES if fired[c]]
        r["rules_fired"] = "+".join(names)
        r["category"] = names[0] if len(names) == 1 else MIXED
    return th


def _job(item):
    vid, video, audio, f = item
    try:
        return {"video_id": vid, **features(video, audio, f)}, None
    except Exception as e:  # a broken download must not stop the other videos
        return None, f"{vid}\t{type(e).__name__}: {e}"


def load_ids(path):
    text = Path(path).read_text()
    if path.endswith(".json"):
        data = json.loads(text)
        return list(data) if isinstance(data, (dict, list)) else []
    return [line.strip() for line in text.splitlines() if line.strip()]


def by_stem(folder):
    return {os.path.splitext(n)[0]: os.path.join(folder, n) for n in os.listdir(folder) if not n.endswith(".part")} if folder else {}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True)
    p.add_argument("--audio-dir")
    p.add_argument("--ids")
    p.add_argument("--out", required=True)
    p.add_argument("--rules", default=str(RULES_PATH))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args(argv)
    rules = json.loads(Path(args.rules).read_text())
    videos, audios = by_stem(args.videos), by_stem(args.audio_dir)
    ids = load_ids(args.ids) if args.ids else sorted(videos)
    missing = [i for i in ids if i not in videos]
    jobs = [(i, videos[i], audios.get(i), rules["features"]) for i in ids if i in videos]

    rows, errors = [], []
    with Pool(args.workers) as pool:
        for row, err in pool.imap(_job, jobs, chunksize=1):
            (rows.append(row) if row else errors.append(err))
    assert rows, "no video could be read"
    th = classify(rows, rules)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "video_categories.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    counts = Counter(r["category"] for r in rows)
    summary = {"rules_version": rules["version"], "counts": {c: counts.get(c, 0) for c in CATEGORIES + (MIXED,)},
               "classified": len(rows), "missing": len(missing), "unreadable": len(errors)}
    Path(args.out, "classification_thresholds.json").write_text(json.dumps({"rules_version": rules["version"], **th}, indent=1) + "\n")
    Path(args.out, "category_counts.json").write_text(json.dumps(summary, indent=1) + "\n")
    Path(args.out, "missing_videos.txt").write_text("".join(f"{i}\tno file\n" for i in missing) + "".join(f"{e}\n" for e in errors))
    print(json.dumps(summary, indent=1))
    if not th["videos_with_audio"]:
        print("WARNING: no video has audio, so no video can be Dialog-heavy; download the audio (--audio-dir)")
    return rows, th


if __name__ == "__main__":
    main()
