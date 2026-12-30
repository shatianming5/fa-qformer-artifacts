"""Write the LAVIS annotation for LongVideoBench or HourVideo from the official JSON.

    python data/prepare_mcq.py longvideobench <lvb_val.json> <frames_dir> <out_dir>
    python data/prepare_mcq.py hourvideo <dev_v1.0_annotations.json> <frames_dir> <out_dir>

frames_dir holds one folder of frame%06d.jpg per video (data/extract_frames.py).
Writes out_dir/val.json, out_dir/ans2label.json and, for HourVideo, the qids left out.
"""

import json
import os
import re
import sys

LETTERS = "ABCDE"
# LongVideoBench's post_prompt (lmms-eval tasks/longvideobench); HourVideo's own instruction file is gated, so it reuses it
INSTRUCTION = "Answer with the option's letter from the given choices directly.\n"


def longvideobench(entries):
    for e in entries:
        options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["candidates"]))
        yield {
            "question_id": e["id"],
            "video": os.path.splitext(e["video_path"])[0],
            # lmms-eval longvideobench_doc_to_text without subtitles (longvideobench_val_v)
            "question": f"{e['question']}\n{options}\n{INSTRUCTION}",
            "answer": LETTERS[e["correct_choice"]],
            "num_choices": len(e["candidates"]),
            "groups": [f"duration_group/{e['duration_group']}", f"question_category/{e['question_category']}"],
        }


def hourvideo_label(label):
    """correct_answer_label as a letter: 'A', 'A. ...' or 'answer_1'."""
    label = str(label).strip()
    m = re.fullmatch(r"answer_([1-5])", label)
    letter = LETTERS[int(m[1]) - 1] if m else label[:1]
    assert letter and letter in LETTERS, f"unexpected correct_answer_label {label!r}"
    return letter


def hourvideo(videos, skipped):
    for uid, video in videos.items():
        if not isinstance(video, dict):
            continue  # the dev annotations carry a canary string
        for q in video["benchmark_dataset"]:
            # navigation and spatial-layout answers are images; the model takes text options only
            if any(str(q.get(f"answer_{i}", "")).lower().endswith((".png", ".jpg", ".jpeg")) for i in range(1, 6)):
                skipped.append(q["qid"])
                continue
            yield {
                "question_id": f"{uid}/{q['qid']}",
                "video": uid,
                # hv_utils.get_mcqs_hv_eval_protocol: 'Question: ...\nAnswers:\n' + mcq_test
                "question": f"Question: {q['question']}\nAnswers:\n{q['mcq_test']}\n{INSTRUCTION}",
                "answer": hourvideo_label(q["correct_answer_label"]),
                "num_choices": 5,
                # summarization/* is scored as one group, as hv_utils.get_mcqs_hv_eval_protocol does
                "groups": [f"task/{q['task']}", "eval_protocol/" + ("summarization" if q["task"].startswith("summarization/") else q["task"])],
            }


def main(dataset, ann_path, frames_dir, out_dir):
    official = json.load(open(ann_path))
    skipped = []
    rows = longvideobench(official) if dataset == "longvideobench" else hourvideo(official, skipped)
    annotation = {}
    for row in rows:
        frame_dir = os.path.join(frames_dir, row["video"])
        assert os.path.isdir(frame_dir), f"no frames for {row['video']}: {frame_dir}"
        row["frame_length"] = len(os.listdir(frame_dir))
        assert row["frame_length"] > 0, f"empty frame folder {frame_dir}"
        assert row["question_id"] not in annotation, f"duplicate question_id {row['question_id']}"
        annotation[row["question_id"]] = row
    os.makedirs(out_dir, exist_ok=True)
    json.dump(annotation, open(os.path.join(out_dir, "val.json"), "w"))
    json.dump({c: i for i, c in enumerate(LETTERS)}, open(os.path.join(out_dir, "ans2label.json"), "w"))
    if dataset == "hourvideo":
        json.dump(skipped, open(os.path.join(out_dir, "skipped_image_option_qids.json"), "w"))
    print(f"{dataset}: {len(annotation)} questions, {len({r['video'] for r in annotation.values()})} videos, {len(skipped)} image-option questions left out")


if __name__ == "__main__":
    assert len(sys.argv) == 5 and sys.argv[1] in ("longvideobench", "hourvideo"), __doc__
    main(*sys.argv[1:])
