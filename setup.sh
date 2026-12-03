#!/usr/bin/env bash
# Creates a virtual environment and installs everything needed to run the experiments.
# Usage:  bash setup.sh
# Optional environment variables:
#   VENV_DIR    where to put the environment (default: ~/venvs/texture)
#   PYTHON      which python to use (default: python3.11, else python3)
#   TORCH_INDEX PyTorch wheel index (default: CUDA 12.1, as in the authors' README)
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/venvs/texture}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
if [ -z "${PYTHON:-}" ]; then
  if command -v python3.11 >/dev/null 2>&1; then PYTHON=python3.11; else PYTHON=python3; fi
fi

# torch 2.4 supports Python 3.8-3.12
"$PYTHON" - <<'EOF'
import sys
v = sys.version_info
assert (3, 8) <= (v.major, v.minor) <= (3, 12), f"Python {v.major}.{v.minor} found; torch 2.4 needs 3.8-3.12. Set PYTHON=python3.11"
print(f"Using Python {v.major}.{v.minor}")
EOF

echo "Creating virtual environment in $VENV_DIR"
"$PYTHON" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
# Same versions as the authors (feature-reliance/README.md)
pip install torch==2.4.0 torchvision==0.19.0 --index-url "$TORCH_INDEX"
pip install -r feature-reliance/requirements.txt
# lightning 2.3 imports pkg_resources, which was removed in setuptools 81
pip install "setuptools<81"

python - <<'EOF'
import torch, timm
print("torch", torch.__version__, "| timm", timm.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU found. The experiments will not run on CPU.")
EOF

echo
echo "Done. Activate the environment in every new terminal with:"
echo "  source $VENV_DIR/bin/activate"
