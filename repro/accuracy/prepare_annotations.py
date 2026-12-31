"""Annotations for the frames we have: re-downloaded videos are missing or differ in length from the ones the
original annotations were made from, and the loaders index frames by the annotated length.

usage: python prepare_annotations.py <dataset> <frames dir> <out dir>
  dataset: msvd | msrvtt | activitynet | youcook2 | lvu (code/gpu-67/data/<dataset>/annotation)
Drops entries whose video has no frames (and YouCook2 segments that end after the last frame), sets the length to
the frames on disk, and writes <out dir>/<same file names> plus counts.json (kept / dropped per file).
"""
import json, os, shutil, sys

FPS = 10  # code/gpu-67/data/extract_frames.py and every loader


def fix(ds, name, ann, frames):
    """Returns the entry for these frames, or None when they cannot serve it."""
    video = name if ds == 'lvu' else ann['video']
    n = frames(video)
    if not n:
        return None, 'no video'
    ann = dict(ann)
    if ds == 'lvu':
        ann['num_frames'], ann['duration'] = n, min(ann['duration'], n // FPS)
    elif ds == 'youcook2':
        if ann['end_time'] * FPS + 1 >= n:  # the train loader reads up to frame end_time * fps + 1
            return None, 'segment past the end'
        ann['frame_length'] = n
    else:
        ann['frame_length'] = n
    return ann, None


def main(ds, frames_dir, out):
    src = os.path.join(os.path.dirname(__file__), '../../code/gpu-67/data', ds, 'annotation')
    os.makedirs(out, exist_ok=True)
    cache = {}

    def frames(video):
        if video not in cache:
            d = os.path.join(frames_dir, video)
            cache[video] = len(os.listdir(d)) if os.path.isdir(d) else 0
        return cache[video]

    counts = {}
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if not f.endswith('.json') or 'ans2label' in f:
            if os.path.isfile(p):
                shutil.copy(p, out)
            continue
        data = json.load(open(p))
        kept, why = {}, {}
        for k, a in data.items():
            a, reason = fix(ds, k, a, frames)
            if a is None:
                why[reason] = why.get(reason, 0) + 1
            else:
                kept[k] = a
        json.dump(kept, open(os.path.join(out, f), 'w'))
        counts[f] = {'entries': len(data), 'kept': len(kept), **why,
                     'videos': len({k if ds == 'lvu' else a['video'] for k, a in data.items()}),
                     'videos kept': len({k if ds == 'lvu' else a['video'] for k, a in kept.items()})}
        print(f, counts[f])
    json.dump(counts, open(os.path.join(out, 'counts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
