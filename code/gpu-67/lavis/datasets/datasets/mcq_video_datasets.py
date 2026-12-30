"""
Multiple-choice video QA: LongVideoBench and HourVideo.

Both benchmarks are eval-only (no train split). Annotations are written by
data/prepare_mcq.py: {question_id: {question_id, video, frame_length, question,
answer, num_choices, groups}}, where `question` is the full official prompt and
`answer` the correct letter.
"""

import random
import re
from collections import defaultdict

from lavis.datasets.datasets.msrvtt_vqa_datasets import MSRVTTVQAEvalDataset

# LongVideoBench's parse_multi_choice_response (lmms-eval tasks/longvideobench/utils.py)
ANSWER_PREFIXES = [
    "The best answer is",
    "The correct answer is",
    "The answer is",
    "The answer",
    "The best option is",
    "The correct option is",
    "Best answer:",
    "Best option:",
]


class VideoMCQEvalDataset(MSRVTTVQAEvalDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        # blip_question would lowercase the prompt and drop '.' and ':' from "A. ..."
        item["text_input"] = self.annotation[self.question_id_list[index]]["question"]
        return item


def parse_choice(response):
    """First capital A-E after removing answer prefixes, as LongVideoBench parses; None if there is none."""
    s = response.strip()
    for prefix in ANSWER_PREFIXES:
        s = s.replace(prefix, "")
    match = re.search(r"[ABCDE]", s)
    return match[0] if match else None


def mcq_metrics(predictions, annotation, random_fallback):
    """Accuracy (%) overall and per group, from VQATask's saved predictions.
    An answer with no letter gets a random choice if random_fallback (LongVideoBench), else counts wrong."""
    # shortcut: seeded so a rescore gives the same number; the official fallback is unseeded
    rng = random.Random(0) if random_fallback else None
    overall, groups, unparsed = [], defaultdict(list), 0
    for prediction in predictions:
        ann = annotation[prediction["question_id"]]
        choice = parse_choice(prediction["answer"][0])
        if choice is None:
            unparsed += 1
            choice = rng.choice("ABCDE"[: ann["num_choices"]]) if rng else None
        correct = choice == ann["answer"]
        overall.append(correct)
        for group in ann["groups"]:
            groups[group].append(correct)
    acc = 100.0 * sum(overall) / len(overall)
    metrics = {"agg_metrics": acc, "acc": acc, "num": len(overall), "unparsed": unparsed}
    for group, values in sorted(groups.items()):
        metrics[f"acc/{group}"] = 100.0 * sum(values) / len(values)
        metrics[f"num/{group}"] = len(values)
    return metrics
