#!/bin/bash
# quick test: t.sh shot scale spp "frames" [noprep]   -> contact sheet
S=/tmp/claude-0/s/856339239703/scratchpad; cd /home/user/Earth-/film; rm -rf $S/t/$1; mkdir -p $S/t
if [ "$5" = noprep ]; then :; else FRAMES="$4" python3 prep.py $1 || exit 1; fi
for f in $4; do echo $f; done > /dev/null
$S/blender/blender -b -P render_list.py -- $1 "$4" $2 $3 $S/t 2>&1 | grep -E 'FRAME|BUILD|rror|line' 
python3 post.py $1 $S/t --prev 2>&1 | grep -vE 'POST' ; python3 sheet.py $S/$1.jpg ${6:-960} ${7:-1} $S/t/$1/*.jpg
