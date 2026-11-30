#!/usr/bin/env bash
# Runs the pre-annotation. Every parameter is optional: what is not passed comes from
# configs/labeling.yaml.
#
#   ./main.sh                                   label every image -> data/<project>/
#   ./main.sh --format yolo_seg                 export type: coco | yolo_seg
#   ./main.sh --limit 3 --redo                  try with a few images
#   ./main.sh preview [image] [--background image|black]   one image -> outputs/
#   ./main.sh upload <project> --dry-run        any other command of main.py also works
#
# Detection parameters (label and preview):
#   --config FILE              another YAML instead of configs/labeling.yaml
#   --images DIR               folder with the images
#   --model-id ID              Hugging Face id or local folder of the SAM3 weights
#   --device auto|cuda|cpu
#   --confidence 0..1          minimum score to accept a detection
#   --mask-threshold 0..1      probability above which a pixel belongs to the mask
#   --grid COLUMNS ROWS        zoomed tiles besides the full image; 1 1 turns them off
#   --overlap 0..1             between tiles, fraction of the side
#   --duplicate-iou 0..1       masks above this IoU are the same piece
#
# Export parameters (label only):
#   --format coco|yolo_seg     export type
#   --data DIR                 folder where data/<project>/ is written
#   --project NAME             folder under data/
#   --upload-as SLUG           existing Roboflow project `upload` sends it to
#   --batch NAME               name of the upload batch in Roboflow
#   --needs-review | --no-needs-review   upload as pre-annotations to approve there
#   --project-type TYPE        project type in Roboflow
#   --group NAME               annotation group of the project
#   --split train|valid|test
#   --limit N                  label only the first N images
#   --simplify FRACTION        higher = polygons with fewer points
#   --copy-images | --no-copy-images
#   --redo                     replace an existing data/<project>/ folder
#
# Only in the YAML: the phrases per class (sam3.prompts) and the advanced merging values.
# Relative paths are taken from the project root, wherever the script is called from.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# Without a command (no arguments, or the first one is a flag) the command is `label`.
if [ "$#" -eq 0 ] || [ "${1#-}" != "$1" ]; then
  set -- label "$@"
fi
exec uv run main.py "$@"
