#!/bin/bash
# Set up the app on macOS / Apple Silicon (MPS). Re-runnable.
#
#   deploy/mac/setup.sh
#
# Needs Homebrew and uv. Model weights come from Git LFS; SAM 3.1 weights are
# gated on Hugging Face (HF_TOKEN in .env, access to facebook/sam3.1).
set -euo pipefail

cd "$(dirname "$0")/../.."
HERE="deploy/mac"

[ "$(uname -s)" = Darwin ] || { echo "macOS only (Linux: deploy/runpod/bootstrap.sh)"; exit 1; }
[ "$(uname -m)" = arm64 ] || echo "warning: not Apple Silicon; torch will run on CPU"

echo "== system packages"
brew install ffmpeg tesseract git-lfs deno
git lfs install
git lfs pull

echo "== python venv"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r "$HERE/requirements-mac.txt"
# ultralytics pulls the GUI opencv-python, whose cv2 would shadow the headless build.
uv pip uninstall --python .venv/bin/python opencv-python || true
uv pip install --python .venv/bin/python --reinstall --no-deps \
  "$(grep -E '^opencv-python-headless==' "$HERE/requirements-mac.txt")"
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python \
  --no-deps --no-build-isolation -r "$HERE/requirements-mac-git.txt"

.venv/bin/python -c "import torch, cv2, numpy, sam3; print('torch', torch.__version__, \
'| mps', torch.backends.mps.is_available(), '| cv2', cv2.__version__, '| numpy', numpy.__version__)"

[ -e .env ] || { cp .env.example .env; echo "created .env: fill in TBA_API_KEY, HF_TOKEN, JEV_TYPESAFE_API_TOKEN"; }
echo "== done. Start with: JEV_URL= web/start_all.sh"
