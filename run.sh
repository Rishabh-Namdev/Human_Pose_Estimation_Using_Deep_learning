#!/usr/bin/env bash
# One-command launcher for macOS / Linux.
#   bash run.sh                          webcam demo (downloads the model on first run)
#   bash run.sh video <file.mp4> [out]   annotate a video, saves to output.mp4 by default
#   bash run.sh images <img1> [img2...]  annotate images, saves to results/
set -e
cd "$(dirname "$0")"
PY=python3
command -v $PY >/dev/null 2>&1 || PY=python

case "${1:-webcam}" in
  webcam|video|images) ;;
  *) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

if [ ! -d .venv ]; then
  echo ">> Creating virtual environment in .venv"
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [ ! -f .venv/.installed ]; then
  echo ">> Installing requirements (first run only)"
  pip install --upgrade pip
  pip install torch torchvision opencv-python numpy
  touch .venv/.installed
fi
python scripts/download_model.py

case "${1:-webcam}" in
  webcam) python scripts/demo.py --video 0 ;;
  video)
    [ -z "$2" ] && { echo "Usage: bash run.sh video <file.mp4> [output.mp4]"; exit 1; }
    python scripts/demo.py --video "$2" --save-video "${3:-output.mp4}" ;;
  images)
    shift
    [ $# -eq 0 ] && { echo "Usage: bash run.sh images <img1> [img2 ...]"; exit 1; }
    python scripts/demo.py --images "$@" --output-dir results ;;
esac
