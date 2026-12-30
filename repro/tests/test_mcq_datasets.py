"""CPU test for the LongVideoBench / HourVideo wiring on dummy samples.

Run from the repository root with:
    python3 repro/tests/test_mcq_datasets.py -v
Needs torch, numpy, pillow, pandas and torchvision (no GPU, no dataset download).
"""

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[2] / "code" / "gpu-67"
sys.path.insert(0, str(CODE_DIR / "data"))
import prepare_mcq  # noqa: E402

# import the dataset files without lavis/__init__.py, which needs the full LAVIS stack
for name in ("lavis", "lavis.datasets", "lavis.datasets.datasets"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [str(CODE_DIR / name.replace(".", "/"))]
sys.modules["lavis.datasets.data_utils"] = types.ModuleType("lavis.datasets.data_utils")
sys.modules["lavis.datasets.data_utils"].load_video = None
mcq = importlib.import_module("lavis.datasets.datasets.mcq_video_datasets")

LVB = [
    {"id": "q1", "video_path": "vidA.mp4", "question": "What color is the cup?", "candidates": ["red", "blue", "green", "white"],
     "correct_choice": 1, "duration_group": 15, "question_category": "S2E"},
    {"id": "q2", "video_path": "vidB.mp4", "question": "Who enters first?", "candidates": ["a", "b", "c", "d", "e"],
     "correct_choice": 4, "duration_group": 600, "question_category": "T3O"},
]
MCQ = "A. one\nB. two\nC. three\nD. four\nE. five"
HV = {
    "canary": "HourVideo canary string",
    "uid1": {"video_metadata": {"duration_in_seconds": 1500.0}, "benchmark_dataset": [
        {"qid": "1", "question": "How many cups?", "task": "perception/information_retrieval/factual_recall",
         "correct_answer_label": "C", "mcq_test": MCQ, **{f"answer_{i}": str(i) for i in range(1, 6)}},
        {"qid": "2", "question": "Summarize.", "task": "summarization/key_events_objects",
         "correct_answer_label": "answer_2", "mcq_test": MCQ, **{f"answer_{i}": str(i) for i in range(1, 6)}},
        {"qid": "3", "question": "Which room?", "task": "navigation/room_to_room_image",
         "correct_answer_label": "A", "mcq_test": MCQ, **{f"answer_{i}": f"uid1/3/{c}.png" for i, c in enumerate("ABCDE", 1)}},
    ]},
}


def write_frames(root, videos, n=3):
    for video in videos:
        (root / video).mkdir(parents=True)
        for i in range(1, n + 1):
            Image.new("RGB", (8, 6), (i * 40, 0, 0)).save(root / video / f"frame{i:06d}.jpg")


class PrepareAndLoadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def prepare(self, dataset, official, videos):
        (self.tmp / "official.json").write_text(json.dumps(official))
        write_frames(self.tmp / "frames", videos)
        prepare_mcq.main(dataset, str(self.tmp / "official.json"), str(self.tmp / "frames"), str(self.tmp / "ann"))
        return json.loads((self.tmp / "ann" / "val.json").read_text())

    def dataset(self, num_frames):
        ds = mcq.VideoMCQEvalDataset(vis_processor=lambda v: v, text_processor=lambda t: t.lower(),
                                     vis_root=str(self.tmp / "frames"), ann_paths=[str(self.tmp / "ann" / "val.json")],
                                     num_frames=num_frames, prompt="")
        ds._build_class_labels(str(self.tmp / "ann" / "ans2label.json"))
        return ds

    def test_longvideobench(self):
        ann = self.prepare("longvideobench", LVB, ["vidA", "vidB"])
        self.assertEqual(ann["q1"]["question"], "What color is the cup?\nA. red\nB. blue\nC. green\nD. white\n"
                         "Answer with the option's letter from the given choices directly.\n")
        self.assertEqual((ann["q1"]["answer"], ann["q1"]["num_choices"], ann["q2"]["answer"]), ("B", 4, "E"))
        self.assertEqual(ann["q2"]["groups"], ["duration_group/600", "question_category/T3O"])
        self.assertEqual(ann["q1"]["frame_length"], 3)
        item = self.dataset(num_frames=5)[0]
        self.assertEqual(item["text_input"], ann["q1"]["question"])  # not lowercased by the text processor
        self.assertEqual(tuple(item["image"].shape), (3, 5, 6, 8))  # 3 frames on disk, 5 sampled
        self.assertEqual(item["question_id"], "q1")

    def test_hourvideo(self):
        ann = self.prepare("hourvideo", HV, ["uid1"])
        self.assertEqual(sorted(ann), ["uid1/1", "uid1/2"])
        self.assertEqual(json.loads((self.tmp / "ann" / "skipped_image_option_qids.json").read_text()), ["3"])
        self.assertTrue(ann["uid1/1"]["question"].startswith("Question: How many cups?\nAnswers:\nA. one\n"))
        self.assertEqual((ann["uid1/1"]["answer"], ann["uid1/2"]["answer"]), ("C", "B"))
        self.assertEqual(ann["uid1/2"]["groups"], ["task/summarization/key_events_objects", "eval_protocol/summarization"])
        self.assertEqual(tuple(self.dataset(num_frames=4)[1]["image"].shape), (3, 4, 6, 8))

    def test_missing_frames_fail(self):
        with self.assertRaises(AssertionError):
            self.prepare("longvideobench", LVB, ["vidA"])


class ScoreTests(unittest.TestCase):
    ANN = {
        "a": {"answer": "B", "num_choices": 4, "groups": ["g/1"]},
        "b": {"answer": "C", "num_choices": 5, "groups": ["g/1", "h"]},
        "c": {"answer": "A", "num_choices": 5, "groups": ["h"]},
        "d": {"answer": "D", "num_choices": 5, "groups": ["h"]},
    }

    def test_parse_choice(self):
        self.assertEqual(mcq.parse_choice(" B. blue"), "B")
        self.assertEqual(mcq.parse_choice("The answer is C."), "C")
        self.assertEqual(mcq.parse_choice("Best answer: D"), "D")  # the B of "Best" is removed with the prefix
        self.assertIsNone(mcq.parse_choice("a cup"))

    def test_metrics(self):
        preds = [{"question_id": "a", "answer": ["B"]}, {"question_id": "b", "answer": ["The answer is A"]},
                 {"question_id": "c", "answer": ["A. red"]}, {"question_id": "d", "answer": ["no idea"]}]
        hv = mcq.mcq_metrics(preds, self.ANN, random_fallback=False)
        self.assertEqual((hv["acc"], hv["num"], hv["unparsed"]), (50.0, 4, 1))
        self.assertEqual((hv["acc/g/1"], hv["num/h"]), (50.0, 3))
        lvb = mcq.mcq_metrics(preds, self.ANN, random_fallback=True)
        self.assertEqual(lvb, mcq.mcq_metrics(preds, self.ANN, random_fallback=True))  # seeded fallback
        self.assertEqual(lvb["unparsed"], 1)


if __name__ == "__main__":
    unittest.main()
