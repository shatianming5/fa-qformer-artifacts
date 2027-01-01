"""Accuracy, peak memory and speed of runs made with repro/accuracy/train.sh or repro/baselines/train_breakfast.sh.

usage: python summarize.py <run dir>... > rows.json
A run dir holds command.txt and train.log. Per run: the metric after each "Evaluating on split" (val per epoch,
then test on the best-val checkpoint when the task has one), the best val epoch, peak GPU memory (the largest
"max mem" the training log prints, MiB), mean training s/iteration (logged iterations after the first of each
epoch), and wall time from command.txt to the last log write.
"""
import json, os, re, statistics, sys

METRIC = [  # what each task prints when it scores a split (lavis/tasks/*.py)
    (re.compile(r'^top1: ([\d.]+) top5: ([\d.]+)'), lambda m: {'top1': float(m[1]), 'top5': float(m[2])}),
    (re.compile(r'Overall Accuracy is: ([\d.]+)'), lambda m: {'acc': float(m[1])}),
    (re.compile(r"^\{'agg_metrics': ([\d.]+), 'acc'"), lambda m: {'acc': float(m[1])}),
    (re.compile(r'^CIDEr: ([\d.]+)'), lambda m: {'CIDEr': float(m[1])}),
    (re.compile(r'^(\{"overall".*\})$'), lambda m: json.loads(m[1])),
]
# this repo logs batch_time; upstream MA-LMM only the per-iteration time (data loading included)
TRAIN = re.compile(r'Train: data epoch: \[(\d+)\]\s+\[\s*(\d+)/(\d+)\].*?(?:batch_time: ([\d.]+)s|  time: ([\d.]+)).*max mem: (\d+)')


def summarize(run):
    lines = open(os.path.join(run, 'train.log'), errors='replace').read().splitlines()
    cmd = open(os.path.join(run, 'command.txt')).read().splitlines()
    evals, split, times, mem, iters = [], None, [], 0, 0
    for line in lines:
        # per epoch; the final test on the best. Upstream logs "Evaluating on val." and nothing before its final test,
        # so the result file name ("<split>_epoch<n>.json") also names the split.
        m = re.search(r'Evaluating on (?:split (\w+)|(\w+) splits|(\w+)\.$)|result file saved to .*/(\w+?)_epoch\w*\.json', line)
        if m:
            split = split or m[1] or m[2] or m[3] or m[4]  # every rank logs it; the first metric line after it is rank 0's
            continue
        t = TRAIN.search(line)
        if t:
            mem, iters = max(mem, int(t[6])), int(t[3])
            if int(t[2]) > 0:
                times.append(float(t[4] or t[5]))
            continue
        for pat, parse in METRIC:
            m = pat.search(line.strip())
            if m and split:
                evals.append((split, parse(m)))
                split = None
                break
    val = [e for s, e in evals if s == 'val']
    key = next(iter(val[0])) if val else None
    best = max(range(len(val)), key=lambda i: val[i][key]) if val else None
    wall = os.path.getmtime(os.path.join(run, 'train.log')) - os.path.getmtime(os.path.join(run, 'command.txt'))
    gpus = cmd[1].split('gpus: ')[-1]
    return {
        'run': run, 'sha': cmd[0].split(': ')[-1], 'host_gpus': cmd[1], 'gpu': cmd[2],
        'val_per_epoch': [v[key] for v in val], 'metric': key,
        'best_epoch': best, 'best_val': val[best] if val else None,
        'test': [e for s, e in evals if s == 'test'],
        'peak_mem_gib': round(mem / 1024, 1), 's_per_iter': round(statistics.mean(times), 2) if times else None,
        'iters_per_epoch': iters, 'wall_h': round(wall / 3600, 2),
        'gpu_h': round(wall / 3600 * len(gpus.split(',')), 1),
    }


if __name__ == '__main__':
    json.dump([summarize(r) for r in sys.argv[1:]], sys.stdout, indent=1)
    print()
