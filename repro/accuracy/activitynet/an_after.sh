#!/bin/bash
# wait for the three tar streams, link the videos, extract 10 fps frames (repro/accuracy/extract.sh)
cd /data/gaoy31/faq_acc
until [ $(cat activitynet/logs/fetch_v1-*.jsonl | grep -c '"done"') -ge 3 ]; do
  pgrep -f "an_fetch.py" > /dev/null || { echo "a fetch died before done"; exit 1; }; sleep 120; done
python3 -I an_link.py /data/gaoy31/faq_acc/activitynet
nice -n 10 bash extract.sh activitynet/videos_rh activitynet/frames 32
echo AN_FRAMES_DONE
