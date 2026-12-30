#!/bin/bash
# same ffmpeg settings as code/gpu-67/data/extract_frames.py (10 fps, height 256), one folder per annotation id;
# run in the folder holding subset_{train,val}.json and the extracted BreakfastII_15fps_qvga_sync/
python3 -c "
import json
for s in ('train', 'val'):
    for i in json.load(open(f'subset_{s}.json')):
        p, cam, name = i.split('-', 2)
        print(i, f'BreakfastII_15fps_qvga_sync/{p}/{cam}/{name}.avi')
" | xargs -P 8 -n 2 sh -c 'mkdir -p frames/$0 && ffmpeg -loglevel error -i $1 -vf scale=-1:256 -pix_fmt yuvj422p -q:v 1 -r 10 -y frames/$0/frame%06d.jpg'
