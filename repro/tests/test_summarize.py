"""repro/accuracy/summarize.py on a made-up log: 2 epochs of val, then test on the best checkpoint."""
import os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../accuracy'))
from summarize import summarize

LOG = """\
Train: data epoch: [0]  [ 0/37]  eta: 0:45:25  lr: 0.000000  loss: 2.3992  batch_time: 73.1860s  time: 73.6  data: 0.0  max mem: 35987
Train: data epoch: [0]  [10/37]  eta: 0:09:34  lr: 0.000004  loss: 1.2615  batch_time: 16.0000s  time: 21.2  data: 0.0  max mem: 38425
INFO:root:Evaluating on split val
INFO:root:Evaluating on ['val'] splits.
INFO:root:Evaluating on split val
top1: 43.38 top5: 86.48
Train: data epoch: [1]  [ 0/37]  eta: 0:20:35  lr: 0.000099  loss: 1.1758  batch_time: 33.3809s  time: 33.3  data: 0.0  max mem: 38425
Train: data epoch: [1]  [10/37]  eta: 0:20:35  lr: 0.000099  loss: 1.1758  batch_time: 18.0000s  time: 33.3  data: 0.0  max mem: 38425
INFO:root:Evaluating on split val
top1: 67.32 top5: 99.15
INFO:root:Evaluating on split val
top1: 60.00 top5: 99.00
INFO:root:Evaluating on test splits.
INFO:root:Evaluating on test splits.
CIDEr: 1.234
"""


class SummarizeTests(unittest.TestCase):
    def test_a_made_up_run(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, 'command.txt'), 'w').write(
                'repo sha: abc\nhost: h gpus: 2,3\nNVIDIA GeForce RTX 4090 D, 1\ncmd\n')
            open(os.path.join(d, 'train.log'), 'w').write(LOG)
            r = summarize(d)
        self.assertEqual(r['val_per_epoch'], [43.38, 67.32, 60.0])
        self.assertEqual((r['best_epoch'], r['best_val']), (1, {'top1': 67.32, 'top5': 99.15}))
        self.assertEqual(r['test'], [{'CIDEr': 1.234}])
        self.assertEqual((r['peak_mem_gib'], r['s_per_iter'], r['iters_per_epoch']), (37.5, 17.0, 37))
        self.assertEqual((r['sha'], r['gpu']), ('abc', 'NVIDIA GeForce RTX 4090 D, 1'))


if __name__ == '__main__':
    unittest.main()
