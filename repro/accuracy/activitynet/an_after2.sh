#!/bin/bash
# after the first extraction and the test fetches: relink with the test sources, redo frames whose source changed,
# extract the rest, then compare each frame folder with ffprobe duration x 10
cd /data/gaoy31/faq_acc; A=activitynet
until grep -q AN_FRAMES_DONE $A/logs/after.log && ! pgrep -f "an_fetch.py|an_zip.py" > /dev/null; do sleep 120; done
for p in v1-2_test v1-3_test; do grep -q '"done"' $A/logs/fetch_$p.jsonl || { echo "fetch $p not done"; exit 1; }; done
cp $A/sources.json $A/sources_first.json
python3 -I an_link.py $PWD/$A
python3 -I - <<'PY'
import json, shutil
a = json.load(open("activitynet/sources_first.json"))["source_of"]; b = json.load(open("activitynet/sources.json"))["source_of"]
ch = [v for v in b if v in a and a[v] != b[v]]
for v in ch: shutil.rmtree(f"activitynet/frames/{v}", ignore_errors=True)
print("source changed, frames redone:", len(ch))
PY
nice -n 10 bash extract.sh $A/videos_rh $A/frames 32
python3 -I an_check.py $PWD/$A > $A/frame_check.json && echo AN_CHECK_DONE
